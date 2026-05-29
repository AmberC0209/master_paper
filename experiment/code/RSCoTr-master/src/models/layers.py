import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_
from .utils import BaseModule, inverse_sigmoid, build_activation_layer

class FFN(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 feedforward_channels=1024,
                 num_fcs=2,
                 act_cfg=dict(type='ReLU', inplace=True),
                 ffn_drop=0.,
                 dropout_layer=None,
                 add_residual=True,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.num_fcs = num_fcs
        self.act_cfg = act_cfg
        self.activate = build_activation_layer(act_cfg)
        
        layers = []
        in_channels = embed_dims
        for _ in range(num_fcs - 1):
            layers.append(
                nn.Sequential(
                    nn.Linear(in_channels, feedforward_channels),
                    self.activate,
                    nn.Dropout(ffn_drop)))
            in_channels = feedforward_channels
        layers.append(nn.Linear(in_channels, embed_dims))
        layers.append(nn.Dropout(ffn_drop))
        self.layers = nn.Sequential(*layers)
        self.dropout_layer = dropout_layer
        self.add_residual = add_residual

    def forward(self, x, residual=None):
        out = self.layers(x)
        if not self.add_residual:
            return out
        if residual is None:
            residual = x
        return residual + out

def build_MLP(input_dim, hidden_dim, output_dim, num_layers):
    assert num_layers > 1, \
        f'num_layers should be greater than 1 but got {num_layers}'
    h = [hidden_dim] * (num_layers - 1)
    layers = list()
    for n, k in zip([input_dim] + h[:-1], h):
        layers.extend((nn.Linear(n, k), nn.ReLU()))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)

class MultiScaleDeformableAttention(BaseModule):
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.normalize_before = False

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.batch_first = batch_first
        self.dropout_value = dropout

        self.sampling_offsets = nn.Linear(embed_dims,
                                          num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_(self.sampling_offsets.weight.data, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * 3.141592653589793 / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
                         self.num_heads, 1, 1,
                         2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                **kwargs):
        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query, embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)
        
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = F.softmax(attention_weights, -1).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points)

        # (bs, num_query, num_heads, num_levels, num_points, 2)
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be 2 or 4, but get {reference_points.shape[-1]} instead.'
            )
        
        output = self.multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights)
        
        output = self.output_proj(output)
        if not self.batch_first:
            output = output.permute(1, 0, 2)

        return identity + F.dropout(output, self.dropout_value, training=self.training)

    def multi_scale_deformable_attn_pytorch(self,
                                            value,
                                            value_spatial_shapes,
                                            sampling_locations,
                                            attention_weights):
        """
        Pure PyTorch implementation of multi_scale_deformable_attn
        """
        bs, _, num_heads, embed_dims = value.shape
        _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
        
        value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
        sampling_grids = 2 * sampling_locations - 1
        sampling_value_list = []
        for level, (H_, W_) in enumerate(value_spatial_shapes):
            # bs, H_*W_, num_heads, embed_dims -> bs, H_*W_, num_heads*embed_dims -> bs, num_heads*embed_dims, H_*W_ -> bs*num_heads, embed_dims, H_, W_
            value_l_ = value_list[level].flatten(2).transpose(1, 2).reshape(bs*num_heads, embed_dims, H_, W_)
            
            # bs, num_queries, num_heads, num_points, 2 -> bs, num_heads, num_queries, num_points, 2 -> bs*num_heads, num_queries, num_points, 2
            sampling_grid_l_ = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
            
            # bs*num_heads, embed_dims, num_queries, num_points
            sampling_value_l_ = F.grid_sample(
                value_l_, sampling_grid_l_,
                mode='bilinear', padding_mode='zeros', align_corners=False)
            sampling_value_list.append(sampling_value_l_)
            
        # (bs, num_queries, num_heads, num_levels, num_points) -> (bs, num_heads, num_queries, num_levels, num_points) -> (bs*num_heads, 1, num_queries, num_levels*num_points)
        attention_weights = attention_weights.transpose(1, 2).reshape(bs*num_heads, 1, num_queries, num_levels*num_points)
        
        output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(bs, num_heads*embed_dims, num_queries)
        return output.transpose(1, 2).contiguous()

class TransformerLayerSequence(BaseModule):
    def __init__(self, embed_dims=256, num_heads=8, feedforward_channels=1024, dropout=0.1, num_layers=6, init_cfg=None):
        super().__init__(init_cfg)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(BaseTransformerLayer(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                dropout=dropout
            ))
        self.num_layers = num_layers
        self.embed_dims = embed_dims

    def forward(self, query, key, value, query_pos=None, key_pos=None, attn_masks=None, 
                query_key_padding_mask=None, key_padding_mask=None, **kwargs):
        for layer in self.layers:
            query = layer(query, key, value, query_pos=query_pos, key_pos=key_pos, attn_masks=attn_masks, 
                          query_key_padding_mask=query_key_padding_mask, key_padding_mask=key_padding_mask, **kwargs)
        return query

class BaseTransformerLayer(BaseModule):
    def __init__(self, embed_dims=256, num_heads=8, feedforward_channels=1024, dropout=0.1, operation_order=('self_attn', 'norm', 'ffn', 'norm')):
        super().__init__()
        self.attentions = nn.ModuleList()
        # For Deformable DETR, typically one MultiScaleDeformableAttention
        self.attentions.append(MultiScaleDeformableAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            dropout=dropout
        ))
        self.embed_dims = embed_dims
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dims, feedforward_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_channels, self.embed_dims),
            nn.Dropout(dropout)
        )
        self.norms = nn.ModuleList([nn.LayerNorm(self.embed_dims) for _ in range(len(operation_order))])
        self.operation_order = operation_order
    
    def forward(self, query, key=None, value=None, query_pos=None, key_pos=None, attn_masks=None, 
                query_key_padding_mask=None, key_padding_mask=None, **kwargs):
        norm_index = 0
        for layer in self.operation_order:
            if layer == 'self_attn':
                temp_key = key if key is not None else query
                temp_value = value if value is not None else query
                if query_pos is not None:
                    query_with_pos = query + query_pos
                else:
                    query_with_pos = query
                if key_pos is not None:
                    key_with_pos = temp_key + key_pos
                else:
                    key_with_pos = temp_key
                
                for attn in self.attentions:
                    query = attn(query=query_with_pos, key=key_with_pos, value=temp_value, identity=query, 
                                 key_padding_mask=key_padding_mask, **kwargs)
            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1
            elif layer == 'ffn':
                query = self.ffn(query) + query
        return query

class DnGenerator(nn.Module):
    def __init__(self, num_queries, hidden_dim, num_classes, noise_scale=0.4, max_dn_gt=32):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.noise_scale = noise_scale
        self.max_dn_gt = max_dn_gt

    def forward(self, gt_bboxes, gt_labels, label_enc, img_metas):
        # Simplified DnGenerator placeholder
        # In a full implementation, this adds noise to GT boxes to create denoising queries
        # For now, we return None to simplify, or implement basic logic if critical
        return None, None, None, None

class SinePositionalEncoding(nn.Module):
    def __init__(self, num_feats=128, temperature=10000, normalize=False, scale=2 * 3.141592653589793):
        super().__init__()
        self.num_feats = num_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, mask):
        assert mask is not None
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_feats, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

