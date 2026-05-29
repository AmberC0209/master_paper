import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import BaseModule, get_sine_pos_embed
from .layers import MultiScaleDeformableAttention, FFN
from .transformer import DeformableDetrTransformerEncoder

class MSDeformAttnPixelDecoder(BaseModule):
    def __init__(self,
                 in_channels=[256, 512, 1024, 2048],
                 feat_channels=256,
                 out_channels=256,
                 num_outs=3,
                 norm_cfg=dict(type='GN', num_groups=32),
                 act_cfg=dict(type='ReLU'),
                 encoder=None,
                 positional_encoding=dict(num_feats=128, normalize=True),
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.num_outs = num_outs
        self.feat_channels = feat_channels
        self.out_channels = out_channels
        
        self.num_inputs = len(in_channels)
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()
        
        for i in range(self.num_inputs):
            l_conv = nn.Conv2d(in_channels[i], feat_channels, kernel_size=1)
            o_conv = nn.Conv2d(feat_channels, out_channels, kernel_size=3, padding=1)
            self.lateral_convs.append(l_conv)
            self.output_convs.append(o_conv)
            
        # Encoder
        if encoder is not None:
             self.encoder = DeformableDetrTransformerEncoder(**encoder)
        else:
             self.encoder = None
             
        self.pe_num_feats = positional_encoding['num_feats']
        self.pe_normalize = positional_encoding['normalize']
        
        # Mask2Former Pixel Decoder typically has a level embedding
        self.level_embeds = nn.Parameter(torch.Tensor(self.num_inputs, feat_channels))
        nn.init.normal_(self.level_embeds)
        
    def forward(self, feats):
        # 1. Lateral convs
        inputs = []
        for i, l_conv in enumerate(self.lateral_convs):
            inputs.append(l_conv(feats[i]))
            
        # 2. Encoder
        # Only apply encoder on the last 3 levels usually (stride 8, 16, 32)
        # Or all levels?
        # MMLab default: last 3 levels.
        # Let's assume we use all levels passed to forward for encoder if they match.
        
        # For Mask2Former, usually low-res features go through encoder.
        # We'll flatten features and pass to encoder.
        
        encoder_inputs = inputs[-3:] # stride 8, 16, 32
        
        # DEBUG: Print shapes for debugging
        # print(f"[DEBUG] encoder_inputs shapes: {[x.shape for x in encoder_inputs]}")
        
        # Prepare for encoder
        feat_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        
        for i, feat in enumerate(encoder_inputs):
            bs, c, h, w = feat.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            
            # Position embedding
            mask = torch.zeros((bs, h, w), dtype=torch.bool, device=feat.device)
            pos_embed = get_sine_pos_embed(mask, num_feats=self.pe_num_feats, normalize=self.pe_normalize)
            
            feat = feat.flatten(2).transpose(1, 2)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            
            # Add level embedding
            # Note: inputs are [stride 8, 16, 32], which are indices 1, 2, 3 in original 4-level
            # if input is [stride 4, 8, 16, 32].
            # We need to map to correct level embed.
            # Assuming inputs[-3:] corresponds to last 3 levels.
            idx = self.num_inputs - 3 + i
            lvl_pos_embed = pos_embed + self.level_embeds[idx].view(1, 1, -1)
            
            feat_flatten.append(feat)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            mask_flatten.append(mask.flatten(1))
            
        feat_flatten = torch.cat(feat_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=feat.device)
        
        level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.prod(1).cumsum(0)[:-1]))
        
        # Reference points
        valid_ratios = torch.stack([self.get_valid_ratio(m.view(bs, *s)) for m, s in zip(mask_flatten.split([s[0]*s[1] for s in spatial_shapes], dim=1), spatial_shapes)], 1)
        
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=feat.device)
        
        memory = self.encoder(
            query=feat_flatten,
            query_pos=lvl_pos_embed_flatten,
            query_key_padding_mask=mask_flatten,
            spatial_shapes=spatial_shapes,
            reference_points=reference_points,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios
        )
        
        # Reshape back
        encoder_outputs = []
        curr = 0
        for i, (h, w) in enumerate(spatial_shapes):
            length = h * w
            output = memory[:, curr:curr+length, :].transpose(1, 2).reshape(bs, self.feat_channels, h, w)
            encoder_outputs.append(output)
            curr += length
            
        # 3. Output convs and upsampling
        # Mask2Former pixel decoder structure:
        # High-res features (not in encoder) are fused with upsampled encoder outputs.
        
        # In this simplified version, we just return the encoder outputs and the first input (stride 4) if available.
        # Actually, we need to match the logic of Mask2Former.
        # It usually returns features at stride 4, 8, 16, 32.
        
        # Let's return the processed features.
        # inputs[0] is stride 4 (if 4 levels).
        # encoder_outputs are stride 8, 16, 32.
        
        outs = [inputs[0]] + encoder_outputs
        
        # Apply output convs
        final_outs = []
        for i, out in enumerate(outs):
            final_outs.append(self.output_convs[i](out))
            
        return final_outs[0], final_outs[1:]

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
                torch.linspace(0.5, W - 0.5, W, dtype=torch.float32, device=device)
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points
