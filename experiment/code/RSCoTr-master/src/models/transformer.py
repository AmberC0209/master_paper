import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .utils import BaseModule, inverse_sigmoid
from .layers import MultiScaleDeformableAttention, FFN, build_MLP

class DeformableDetrTransformerEncoderLayer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 feedforward_channels=1024,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.self_attn = MultiScaleDeformableAttention(
            embed_dims, num_heads, num_levels, num_points, dropout=dropout, batch_first=True)
        self.ffn = FFN(embed_dims, feedforward_channels, num_fcs=2, ffn_drop=dropout)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, query_pos, reference_points, spatial_shapes, level_start_index, **kwargs):
        # self attention
        query_input = query + query_pos if query_pos is not None else query
        
        # In encoder, query = key = value
        query2 = self.self_attn(
            query=query_input,
            key=None,
            value=query,
            identity=None,
            query_pos=query_pos,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            **kwargs)
        
        query = self.norm1(query + self.dropout(query2))
        
        # ffn
        query2 = self.ffn(query)
        query = self.norm2(query + self.dropout(query2))
        
        return query

class DeformableDetrTransformerEncoder(BaseModule):
    def __init__(self,
                 num_layers,
                 embed_dims,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 feedforward_channels=1024,
                 dropout=0.1,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                DeformableDetrTransformerEncoderLayer(
                    embed_dims, num_heads, num_levels, num_points,
                    feedforward_channels, dropout))

    def forward(self, query, query_pos, reference_points, spatial_shapes, level_start_index, **kwargs):
        for layer in self.layers:
            query = layer(query, query_pos, reference_points, spatial_shapes, level_start_index, **kwargs)
        return query

class DeformableDetrTransformerDecoderLayer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 feedforward_channels=1024,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.self_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout)
        self.cross_attn = MultiScaleDeformableAttention(
            embed_dims, num_heads, num_levels, num_points, dropout=dropout)
        self.ffn = FFN(embed_dims, feedforward_channels, num_fcs=2, ffn_drop=dropout)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, reference_points, value, spatial_shapes, level_start_index, query_pos=None, **kwargs):
        # self attention
        # query: (num_query, bs, embed_dims)
        q = k = query + query_pos if query_pos is not None else query
        
        query2 = self.self_attn(q, k, query)[0]
        query = self.norm1(query + self.dropout(query2))
        
        # cross attention
        # For cross attention, query is target, value is image features
        query_input = query + query_pos if query_pos is not None else query
        
        query2 = self.cross_attn(
            query=query_input,
            key=None,
            value=value,
            identity=None,
            query_pos=query_pos,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            **kwargs)
            
        query = self.norm2(query + self.dropout(query2))
        
        # ffn
        query2 = self.ffn(query)
        query = self.norm3(query + self.dropout(query2))
        
        return query

class DeformableDetrTransformerDecoder(BaseModule):
    def __init__(self,
                 num_layers,
                 embed_dims,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 feedforward_channels=1024,
                 dropout=0.1,
                 return_intermediate=True,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                DeformableDetrTransformerDecoderLayer(
                    embed_dims, num_heads, num_levels, num_points,
                    feedforward_channels, dropout))

    def forward(self, query, reference_points, value, spatial_shapes, level_start_index, query_pos=None, **kwargs):
        intermediate = []
        for layer in self.layers:
            query = layer(query, reference_points, value, spatial_shapes, level_start_index, query_pos=query_pos, **kwargs)
            if self.return_intermediate:
                intermediate.append(query)
        
        if self.return_intermediate:
            return torch.stack(intermediate)
        return query.unsqueeze(0)

class DeformableDetrTransformer(BaseModule):
    def __init__(self,
                 encoder=None,
                 decoder=None,
                 embed_dims=256,
                 num_feature_levels=4,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.num_feature_levels = num_feature_levels
        self.embed_dims = embed_dims
        if isinstance(encoder, dict):
            encoder_cfg = encoder.copy()
            if 'num_levels' not in encoder_cfg:
                encoder_cfg['num_levels'] = num_feature_levels
            self.encoder = DeformableDetrTransformerEncoder(embed_dims=embed_dims, **encoder_cfg)
        else:
            self.encoder = encoder
            
        if isinstance(decoder, dict):
            decoder_cfg = decoder.copy()
            if 'num_levels' not in decoder_cfg:
                decoder_cfg['num_levels'] = num_feature_levels
            self.decoder = DeformableDetrTransformerDecoder(embed_dims=embed_dims, **decoder_cfg)
        else:
            self.decoder = decoder
            
        self.level_embeds = nn.Parameter(torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.init_weights()

    def init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.level_embeds)

    def forward(self, multi_level_feats, multi_level_masks, query_embed, multi_level_pos_embeds, **kwargs):
        feat_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(multi_level_feats, multi_level_masks, multi_level_pos_embeds)):
            bs, c, h, w = feat.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            feat = feat.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embeds[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            feat_flatten.append(feat)
            mask_flatten.append(mask)
        feat_flatten = torch.cat(feat_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack(
            [self.get_valid_ratio(m) for m in multi_level_masks], 1)
        
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=feat.device)
        
        memory = self.encoder(
            query=feat_flatten,
            query_pos=lvl_pos_embed_flatten,
            query_key_padding_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            reference_points=reference_points,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            **kwargs)
            
        query_pos, query = torch.split(query_embed, c, dim=1)
        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
        query = query.unsqueeze(0).expand(bs, -1, -1)
        reference_points_dec = self.reference_points(query_pos)
        reference_points_dec = reference_points_dec.sigmoid()
        init_reference_out = reference_points_dec
        
        # decoder
        query = query.permute(1, 0, 2)
        memory = memory.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)
        
        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=memory,
            query_pos=query_pos,
            key_padding_mask=mask_flatten,
            reference_points=reference_points_dec,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=kwargs.get('reg_branches', None),
            **kwargs)
            
        inter_references_out = inter_references
        return inter_states, init_reference_out, inter_references_out, None, None


class DinoTransformerDecoder(DeformableDetrTransformerDecoder):

    def __init__(self, *args, **kwargs):
        super(DinoTransformerDecoder, self).__init__(*args, **kwargs)
        self._init_layers()

    def _init_layers(self):
        self.ref_point_head = build_MLP(self.embed_dims * 2, self.embed_dims,
                                        self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)

    @staticmethod
    def gen_sineembed_for_position(pos_tensor):
        scale = 2 * math.pi
        dim_t = torch.arange(
            128, dtype=torch.float32, device=pos_tensor.device)
        dim_t = 10000**(2 * (dim_t // 2) / 128)
        x_embed = pos_tensor[:, :, 0] * scale
        y_embed = pos_tensor[:, :, 1] * scale
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()),
                            dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()),
                            dim=3).flatten(2)
        if pos_tensor.size(-1) == 2:
            pos = torch.cat((pos_y, pos_x), dim=2)
        elif pos_tensor.size(-1) == 4:
            w_embed = pos_tensor[:, :, 2] * scale
            pos_w = w_embed[:, :, None] / dim_t
            pos_w = torch.stack(
                (pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()),
                dim=3).flatten(2)

            h_embed = pos_tensor[:, :, 3] * scale
            pos_h = h_embed[:, :, None] / dim_t
            pos_h = torch.stack(
                (pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()),
                dim=3).flatten(2)

            pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
        else:
            raise ValueError('Unknown pos_tensor shape(-1):{}'.format(
                pos_tensor.size(-1)))
        return pos

    def forward(self,
                query,
                *args,
                reference_points=None,
                valid_ratios=None,
                reg_branches=None,
                **kwargs):
        kwargs.pop('query_pos', None)
        kwargs.pop('key', None)
        output = query
        intermediate = []
        intermediate_reference_points = [reference_points]
        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 4:
                reference_points_input = \
                    reference_points[:, :, None] * torch.cat(
                        [valid_ratios, valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = \
                    reference_points[:, :, None] * valid_ratios[:, None]

            query_sine_embed = self.gen_sineembed_for_position(
                reference_points_input[:, :, 0, :])
            query_pos = self.ref_point_head(query_sine_embed)

            query_pos = query_pos.permute(1, 0, 2)
            output = layer(
                output,
                *args,
                query_pos=query_pos,
                reference_points=reference_points_input,
                **kwargs)
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)
                assert reference_points.shape[-1] == 4
                # TODO: should do earlier
                new_reference_points = tmp + inverse_sigmoid(
                    reference_points, eps=1e-3)
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            output = output.permute(1, 0, 2)
            if self.return_intermediate:
                intermediate.append(self.norm(output))
                intermediate_reference_points.append(new_reference_points)
                # NOTE this is for the "Look Forward Twice" module,
                # in the DeformDETR, reference_points was appended.

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)

        return output, reference_points


class DinoTransformer(DeformableDetrTransformer):

    def __init__(self,
                 encoder=None,
                 decoder=None,
                 as_two_stage=False,
                 num_feature_levels=4,
                 two_stage_num_proposals=300,
                 init_cfg=None,
                 **kwargs):
        super(DinoTransformer, self).__init__(encoder=encoder, init_cfg=init_cfg, **kwargs)
        if isinstance(decoder, dict):
            decoder_cfg = decoder.copy()
            if 'embed_dims' not in decoder_cfg:
                decoder_cfg['embed_dims'] = self.embed_dims
            if 'num_levels' not in decoder_cfg:
                decoder_cfg['num_levels'] = self.num_feature_levels
            self.decoder = DinoTransformerDecoder(**decoder_cfg)
        else:
            self.decoder = decoder
        self.as_two_stage = as_two_stage
        self.num_feature_levels = num_feature_levels
        self.two_stage_num_proposals = two_stage_num_proposals
        self.embed_dims = self.decoder.embed_dims
        self.init_layers()

    def init_layers(self):
        """Initialize layers of the DinoTransformer."""
        self.level_embeds = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.enc_output = nn.Linear(self.embed_dims, self.embed_dims)
        self.enc_output_norm = nn.LayerNorm(self.embed_dims)
        self.query_embed = nn.Embedding(self.two_stage_num_proposals,
                                        self.embed_dims)

    def init_weights(self):
        super().init_weights()
        if hasattr(self, 'query_embed'):
            nn.init.normal_(self.query_embed.weight.data)

    def forward(self,
                mlvl_feats,
                mlvl_masks,
                query_embed,
                mlvl_pos_embeds,
                dn_label_query=None,
                dn_bbox_query=None,
                attn_mask=None,
                reg_branches=None,
                cls_branches=None,
                **kwargs):
        assert self.as_two_stage and query_embed is None, \
            'as_two_stage must be True for DINO'

        feat_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (feat, mask, pos_embed) in enumerate(
                zip(mlvl_feats, mlvl_masks, mlvl_pos_embeds)):
            bs, c, h, w = feat.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            feat = feat.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embeds[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            feat_flatten.append(feat)
            mask_flatten.append(mask)
        feat_flatten = torch.cat(feat_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
            
        valid_ratios = torch.stack(
            [self.get_valid_ratio(m) for m in mlvl_masks], 1)
            
        # Encoder
        # memory: (bs, num_query, embed_dims)
        memory = self.encoder(
            query=feat_flatten,
            query_pos=lvl_pos_embed_flatten,
            query_key_padding_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            reference_points=self.get_reference_points(spatial_shapes, valid_ratios, device=feat_flatten.device),
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            **kwargs)
            
        # Two stage
        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, mask_flatten, spatial_shapes)
            
        enc_outputs_class = cls_branches[self.decoder.num_layers](
            output_memory)
        enc_outputs_coord_unact = reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals
            
        topk = self.two_stage_num_proposals
        topk_proposals = torch.topk(enc_outputs_class[..., 0], topk, dim=1)[1]
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_proposals.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords_unact = topk_coords_unact.detach()
        reference_points = topk_coords_unact.sigmoid()
        init_reference_out = reference_points
        
        pos_trans_out = self.pos_trans_norm(
            self.pos_trans(self.get_proposal_pos_embed(topk_coords_unact)))
        query_pos, query = torch.split(pos_trans_out, c, dim=2)
        
        # Decoder
        query = query.permute(1, 0, 2)
        memory = memory.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)
        
        if dn_label_query is not None and dn_bbox_query is not None:
             # Revert permutation for concatenation
             query = query.permute(1, 0, 2)
             query_pos = query_pos.permute(1, 0, 2)
             
             dn_bbox_query_sine = self.decoder.gen_sineembed_for_position(dn_bbox_query)
             dn_pos = self.decoder.ref_point_head(dn_bbox_query_sine)
             
             query = torch.cat([dn_label_query, query], dim=1)
             query_pos = torch.cat([dn_pos, query_pos], dim=1)
             reference_points = torch.cat([dn_bbox_query, reference_points], dim=1)
             
             query = query.permute(1, 0, 2)
             query_pos = query_pos.permute(1, 0, 2)
        
        if attn_mask is not None:
            kwargs['attn_masks'] = attn_mask

        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=memory,
            query_pos=query_pos,
            key_padding_mask=mask_flatten,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=reg_branches,
            **kwargs)
            
        return inter_states, init_reference_out, inter_references, enc_outputs_class, enc_outputs_coord_unact

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def get_reference_points(self, spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H, W) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, H, dtype=torch.float32, device=device),
                torch.linspace(0.5, W - 0.5, W, dtype=torch.float32, device=device))
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points
        
    def gen_encoder_output_proposals(self, memory, mask, spatial_shapes):
        N, S, C = memory.shape
        proposals = []
        _cur = 0
        for lvl, (H, W) in enumerate(spatial_shapes):
            mask_flatten_ = mask[:, _cur:(_cur + H * W)]
            
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, H, dtype=torch.float32, device=memory.device),
                torch.linspace(0.5, W - 0.5, W, dtype=torch.float32, device=memory.device))
            
            # Normalize to [0, 1]
            ref_y = ref_y.reshape(-1)[None] / H
            ref_x = ref_x.reshape(-1)[None] / W
            
            w = torch.ones_like(ref_x) * 0.05 * (2.0**lvl)
            h = torch.ones_like(ref_y) * 0.05 * (2.0**lvl)
            
            ref = torch.stack((ref_x, ref_y, w, h), -1)
            ref = ref.repeat(N, 1, 1)
            proposals.append(ref)
            _cur += H * W
            
        proposals = torch.cat(proposals, 1)
        proposals_valid = ((proposals > 0.01) & (proposals < 0.99)).all(-1, keepdim=True)
        proposals = inverse_sigmoid(proposals, eps=1e-3)
        proposals = proposals.masked_fill(~proposals_valid, 1e5) # Mask invalid?
        
        output_memory = memory
        if hasattr(self, 'enc_output'):
            output_memory = self.enc_output_norm(self.enc_output(output_memory))
            
        return output_memory, proposals

    def pos_trans(self, x):
        return x # Placeholder
    
    def pos_trans_norm(self, x):
        return x # Placeholder
    
    def get_proposal_pos_embed(self, proposals):
        num_pos_feats = 128
        temperature = 10000
        scale = 2 * math.pi

        dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=proposals.device)
        dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)

        # proposals: (bs, num_query, 4)
        y_embed = proposals[:, :, 1]
        x_embed = proposals[:, :, 0]
        h_embed = proposals[:, :, 3]
        w_embed = proposals[:, :, 2]

        y_embed = y_embed * scale
        x_embed = x_embed * scale
        h_embed = h_embed * scale
        w_embed = w_embed * scale

        pos_y = y_embed[:, :, None] / dim_t
        pos_x = x_embed[:, :, None] / dim_t
        pos_h = h_embed[:, :, None] / dim_t
        pos_w = w_embed[:, :, None] / dim_t

        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
        return pos

class Mask2FormerTransformerDecoderLayer(BaseModule):
    def __init__(self, embed_dims, num_heads=8, feedforward_channels=2048, dropout=0.1, init_cfg=None):
        super().__init__(init_cfg)
        self.self_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.ffn = FFN(embed_dims, feedforward_channels, num_fcs=2, ffn_drop=dropout)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, query_pos=None, key_pos=None, attn_masks=None, **kwargs):
        # query: (bs, num_query, c)
        
        # Self attention
        q = k = query + query_pos if query_pos is not None else query
        query2 = self.self_attn(q, k, value=query)[0]
        query = self.norm1(query + self.dropout(query2))
        
        # Cross attention (Masked)
        q = query + query_pos if query_pos is not None else query
        # key/value are from image features (flattened or spatial)
        
        # In Mask2Former, cross attention uses masked attention.
        # attn_masks: (bs, num_query, h, w) -> we need to flatten h,w
        # attn_masks: (bs, num_query, hw) or (bs*num_heads, num_query, hw)
        
        query2 = self.cross_attn(q, key, value=value, attn_mask=attn_masks)[0]
        query = self.norm2(query + self.dropout(query2))
        
        # FFN
        query2 = self.ffn(query)
        query = self.norm3(query + self.dropout(query2))
        
        return query

class Mask2FormerTransformerDecoder(BaseModule):
    def __init__(self, num_layers, embed_dims, num_heads=8, feedforward_channels=2048, dropout=0.1, init_cfg=None):
        super().__init__(init_cfg)
        self.num_layers = num_layers
        self.embed_dims = embed_dims
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                Mask2FormerTransformerDecoderLayer(embed_dims, num_heads, feedforward_channels, dropout)
            )
            
    def forward(self, multi_scale_memory, mask_features, query_embed, query_feat, cls_embed, mask_embed, img_metas):
        bs = mask_features.shape[0]
        num_queries = query_embed.weight.shape[0]
        
        query = query_feat.weight.unsqueeze(0).repeat(bs, 1, 1)
        query_pos = query_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
        
        outputs_classes = []
        outputs_masks = []
        
        attn_masks = None
        
        for i, layer in enumerate(self.layers):
            level_idx = i % len(multi_scale_memory)
            feat = multi_scale_memory[level_idx]
            
            # Prepare attn_masks
            # If attn_masks is None (first layer), we can use None or all zeros.
            # Mask2Former usually starts with learned query and no mask or global mask.
            # Here we assume no mask for first layer.
            
            cur_attn_masks = attn_masks
            if cur_attn_masks is not None:
                # Resize to current feature map size
                h, w = feat.shape[-2:]
                if cur_attn_masks.shape[-2:] != (h, w):
                     cur_attn_masks = F.interpolate(cur_attn_masks, size=(h, w), mode='bilinear', align_corners=False)
                
                # Flatten: (bs, num_query, h*w)
                cur_attn_masks = cur_attn_masks.flatten(2)
                
                # Expand for heads: (bs*num_heads, num_query, src_len)
                num_heads = self.layers[0].cross_attn.num_heads
                cur_attn_masks = cur_attn_masks.repeat_interleave(num_heads, dim=0)
            
            query = layer(query, feat.flatten(2).transpose(1, 2), feat.flatten(2).transpose(1, 2), 
                          query_pos=query_pos, attn_masks=cur_attn_masks)
            
            # Predict
            cls_pred = cls_embed(query)
            mask_embed_out = mask_embed(query)
            
            # mask_features: (bs, c, H, W)
            # mask_embed_out: (bs, q, c)
            mask_pred = torch.einsum("bqc,bchw->bqhw", mask_embed_out, mask_features)
            
            outputs_classes.append(cls_pred)
            outputs_masks.append(mask_pred)
            
            # Update attn_mask for next layer
            # Mask2Former uses mask prediction as attention mask.
            # Values: 0 for keep, -inf for mask out.
            # Threshold > 0.5 (sigmoid) -> keep (0.0). Else mask (-inf).
            
            attn_masks = torch.where(mask_pred.sigmoid() > 0.5, 0.0, -1e9)
            # Detach to avoid backprop through mask generation for attention
            attn_masks = attn_masks.detach()
            
        return outputs_classes, outputs_masks


