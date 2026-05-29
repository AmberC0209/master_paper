import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss
from ..utils import BaseModule, MaskHungarianAssigner
from .base import BaseDecodeHead
from ..pixel_decoder import MSDeformAttnPixelDecoder
from ..transformer import Mask2FormerTransformerDecoder

class Mask2FormerHead(BaseDecodeHead):
    def __init__(self, num_classes, in_channels, feat_channels, out_channels,
                 num_queries=100,
                 pixel_decoder=None,
                 transformer_decoder=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super().__init__(
            in_channels=in_channels,
            channels=feat_channels,
            num_classes=num_classes,
            init_cfg=init_cfg)
            
        self.num_queries = num_queries
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
        # Pixel Decoder
        if pixel_decoder is not None:
            self.pixel_decoder = MSDeformAttnPixelDecoder(**pixel_decoder)
        else:
            self.pixel_decoder = None
            
        # Transformer Decoder
        if transformer_decoder is not None:
            self.transformer_decoder = Mask2FormerTransformerDecoder(**transformer_decoder)
        else:
            self.transformer_decoder = None
            
        self.decoder_embed_dims = self.transformer_decoder.embed_dims
        
        self.query_embed = nn.Embedding(self.num_queries, self.decoder_embed_dims)
        self.query_feat = nn.Embedding(self.num_queries, self.decoder_embed_dims)
        
        # Classification head
        self.cls_embed = nn.Linear(self.decoder_embed_dims, num_classes + 1)
        
        # Mask embed head
        self.mask_embed = nn.Sequential(
            nn.Linear(self.decoder_embed_dims, self.decoder_embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.decoder_embed_dims, self.decoder_embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.decoder_embed_dims, out_channels)
        )
        
        if train_cfg:
            self.assigner = MaskHungarianAssigner(**train_cfg['assigner'])
            self.sampler = train_cfg['sampler']
            
    def init_weights(self):
        super().init_weights()
        if self.pixel_decoder:
            self.pixel_decoder.init_weights()
        if self.transformer_decoder:
            self.transformer_decoder.init_weights()
            
    def forward(self, feats, img_metas):
        # Pixel Decoder
        mask_features, multi_scale_memorys = self.pixel_decoder(feats)
        
        # Transformer Decoder
        all_cls_scores, all_mask_preds = self.transformer_decoder(
            multi_scale_memorys, 
            mask_features, 
            self.query_embed, 
            self.query_feat, 
            self.cls_embed, 
            self.mask_embed, 
            img_metas)
            
        return all_cls_scores, all_mask_preds
        
    def loss(self, outputs_classes, outputs_masks, gt_masks, gt_labels, img_metas):
        # outputs_classes: list of [bs, num_queries, num_classes+1]
        # outputs_masks: list of [bs, num_queries, h, w]
        
        loss_dict = {}
        
        # Last layer loss
        cls_pred = outputs_classes[-1]
        mask_pred = outputs_masks[-1]
        loss_dict.update(self.loss_single(cls_pred, mask_pred, gt_masks, gt_labels, img_metas, suffix=''))
        
        # Aux loss
        for i in range(len(outputs_classes) - 1):
            cls_pred = outputs_classes[i]
            mask_pred = outputs_masks[i]
            loss_dict.update(self.loss_single(cls_pred, mask_pred, gt_masks, gt_labels, img_metas, suffix=f'_aux{i}'))
            
        return loss_dict
        
    def loss_single(self, cls_pred, mask_pred, gt_masks, gt_labels, img_metas, suffix=''):
        bs = cls_pred.shape[0]
        
        all_cls_preds = []
        all_mask_preds = []
        all_gt_masks = []
        all_target_classes = []
        
        num_total_pos = 0
        
        for i in range(bs):
            gt_mask = gt_masks[i]
            gt_label = gt_labels[i]
            
            if gt_mask is None:
                # Background
                num_queries = cls_pred.size(1)
                target_classes = torch.full((num_queries,), self.num_classes, dtype=torch.long, device=cls_pred.device)
                
                all_cls_preds.append(cls_pred[i])
                all_target_classes.append(target_classes)
                continue
                
            h, w = mask_pred.shape[-2:]
            if gt_mask.shape[-2:] != (h, w):
                gt_mask_down = F.interpolate(gt_mask.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(1)
            else:
                gt_mask_down = gt_mask
                
            # Check for NaNs in inputs to assigner
            if torch.isnan(cls_pred[i]).any() or torch.isnan(mask_pred[i]).any():
                print(f"NaN detected in predictions for sample {i}")
                
            assign_result = self.assigner.assign(cls_pred[i], mask_pred[i], gt_label, gt_mask_down, img_metas[i])
            
            # Targets
            target_classes = assign_result.labels.clone()
            target_classes[target_classes == -1] = self.num_classes
            
            pos_inds = assign_result.gt_inds > 0
            num_pos = pos_inds.sum().item()
            num_total_pos += num_pos
            
            all_cls_preds.append(cls_pred[i])
            all_target_classes.append(target_classes)
            
            if num_pos > 0:
                pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
                pos_mask_pred = mask_pred[i][pos_inds]
                pos_gt_masks = gt_mask_down[pos_assigned_gt_inds]
                
                all_mask_preds.append(pos_mask_pred)
                all_gt_masks.append(pos_gt_masks)
        
        if len(all_cls_preds) == 0:
             return {
                f'loss_cls{suffix}': cls_pred.sum() * 0,
                f'loss_mask{suffix}': mask_pred.sum() * 0,
                f'loss_dice{suffix}': mask_pred.sum() * 0
            }
            
        all_cls_preds = torch.stack(all_cls_preds) # (bs, n_queries, n_classes+1)
        all_target_classes = torch.stack(all_target_classes) # (bs, n_queries)
        
        # Classification Loss (Focal)
        cls_scores = all_cls_preds.reshape(-1, self.num_classes + 1)[:, :-1] # Exclude bg channel
        targets = all_target_classes.reshape(-1)
        
        target_one_hot = torch.zeros_like(cls_scores)
        valid_inds = targets < self.num_classes
        if valid_inds.any():
            target_one_hot[valid_inds, targets[valid_inds]] = 1.0
            
        alpha = 0.25
        gamma = 2.0
        
        # Use torchvision implementation for stability
        loss_cls = sigmoid_focal_loss(cls_scores, target_one_hot, alpha=alpha, gamma=gamma, reduction='none')
        
        num_total_pos = max(num_total_pos, 1)
        loss_cls = loss_cls.sum() / num_total_pos * 2.0 # weight
        
        # Mask Loss
        if len(all_mask_preds) > 0:
            all_mask_preds = torch.cat(all_mask_preds)
            all_gt_masks = torch.cat(all_gt_masks)
            
            # BCE
            loss_mask = F.binary_cross_entropy_with_logits(all_mask_preds, all_gt_masks.float(), reduction='none')
            loss_mask = loss_mask.mean(dim=(1, 2)).sum() / num_total_pos * 5.0 # weight
            
            # Dice
            mask_pred_sigmoid = all_mask_preds.sigmoid()
            numerator = 2 * (mask_pred_sigmoid * all_gt_masks).sum(dim=(1, 2))
            denominator = mask_pred_sigmoid.sum(dim=(1, 2)) + all_gt_masks.sum(dim=(1, 2))
            loss_dice = 1 - (numerator + 1) / (denominator + 1)
            loss_dice = loss_dice.sum() / num_total_pos * 5.0 # weight
            
        else:
            loss_mask = cls_pred.sum() * 0
            loss_dice = cls_pred.sum() * 0
            
        return {
            f'loss_cls{suffix}': loss_cls,
            f'loss_mask{suffix}': loss_mask,
            f'loss_dice{suffix}': loss_dice
        }
