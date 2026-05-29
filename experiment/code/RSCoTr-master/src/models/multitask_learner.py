import torch
import torch.nn as nn
from .backbones import SwinTransformerBackbone
from .heads.detection import DINOHead
from .heads.segmentation import Mask2FormerHead
from .heads.classification import MlvlClsHead
from .utils import BaseModule

class ChannelMapper(BaseModule):
    def __init__(self, in_channels, out_channels, kernel_size=1, norm_cfg=None, act_cfg=None, num_outs=None, init_cfg=None):
        super().__init__(init_cfg)
        self.convs = nn.ModuleList()
        for i in range(len(in_channels)):
            self.convs.append(
                nn.Conv2d(in_channels[i], out_channels, kernel_size=kernel_size, padding=(kernel_size-1)//2)
            )
        self.num_outs = num_outs if num_outs is not None else len(in_channels)
        
    def forward(self, inputs):
        outs = [self.convs[i](inputs[i]) for i in range(len(inputs))]
        # If we need more outputs (e.g. for FPN), we typically downsample the last one
        if self.num_outs > len(inputs):
            # Simple implementation: max pool
            # Real FPN uses Conv with stride
            # Here assuming equal number or just return what we have
            pass
        return tuple(outs)

class MultiTaskLearner(BaseModule):
    def __init__(self,
                 backbone_cfg=None,
                 neck_cfg=None,
                 det_head_cfg=None,
                 seg_head_cfg=None,
                 cls_head_cfg=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        
        # Backbone
        self.backbone = SwinTransformerBackbone(**(backbone_cfg or {}))
        
        # Neck
        # Default ChannelMapper
        if neck_cfg is None:
            neck_cfg = dict(
                in_channels=[96, 192, 384, 768],
                out_channels=256,
                num_outs=4
            )
        self.neck = ChannelMapper(**neck_cfg)
        
        # Heads
        self.det_head = DINOHead(**det_head_cfg) if det_head_cfg else None
        self.seg_head = Mask2FormerHead(**seg_head_cfg) if seg_head_cfg else None
        self.cls_head = MlvlClsHead(**cls_head_cfg) if cls_head_cfg else None
        
    def forward(self, img, img_metas=None, gt_bboxes=None, gt_labels=None, gt_masks=None, gt_semantic_seg=None, **kwargs):
        if self.training:
            return self.forward_train(img, img_metas, gt_bboxes, gt_labels, gt_masks, gt_semantic_seg, **kwargs)
        else:
            return self.forward_test(img, img_metas, **kwargs)
            
    def forward_train(self, img, img_metas, gt_bboxes, gt_labels, gt_masks, gt_semantic_seg, **kwargs):
        x = self.backbone(img)
        x = self.neck(x)
        
        losses = {}
        
        # Get task_type from kwargs (injected by collate_fn)
        task_type = kwargs.get('task_type', None)
        
        # Detection
        # Run if task is 'det' OR (task is unknown AND data looks valid)
        has_det_data = False
        if self.det_head:
            if task_type == 'det':
                has_det_data = True
            elif task_type is None:
                # Fallback: Check if gt_bboxes is valid and not empty
                if gt_bboxes is not None and len(gt_bboxes) > 0:
                    # Check if any element in the batch has valid bboxes (non-empty tensor)
                    if any(b.numel() > 0 for b in gt_bboxes):
                        has_det_data = True
                
        if has_det_data:
            # Assuming gt_labels contains detection labels
            det_losses = self.det_head.forward_train(x, img_metas, gt_bboxes, gt_labels)
            for k, v in det_losses.items():
                losses[f'det_{k}'] = v
                
        # Segmentation
        has_seg_data = False
        if self.seg_head:
            if task_type == 'seg':
                has_seg_data = True
            elif task_type is None:
                # Fallback
                if gt_masks is not None and len(gt_masks) > 0:
                    if any(m.numel() > 0 for m in gt_masks):
                        has_seg_data = True
                
        if has_seg_data:
            # Use gt_seg_labels if available, else gt_labels
            seg_labels = kwargs.get('gt_seg_labels', gt_labels)
            
            # Check if seg_labels is valid
            if seg_labels is not None and len(seg_labels) > 0:
                 seg_outs = self.seg_head(x, img_metas)
                 seg_losses = self.seg_head.loss(seg_outs[0], seg_outs[1], gt_masks, seg_labels, img_metas)
                 for k, v in seg_losses.items():
                     losses[f'seg_{k}'] = v
                
        # Classification
        has_cls_data = False
        if self.cls_head:
            if task_type == 'cls':
                has_cls_data = True
            elif task_type is None:
                # Fallback
                if 'gt_cls_label' in kwargs:
                    cls_label = kwargs['gt_cls_label']
                    if cls_label is not None and len(cls_label) > 0:
                         # Check for valid labels (not all ignore_index)
                         if (cls_label != -100).any():
                             has_cls_data = True

        if has_cls_data:
            cls_label = kwargs['gt_cls_label']
            cls_score = self.cls_head(x)
            cls_losses = self.cls_head.loss(cls_score, cls_label)
            for k, v in cls_losses.items():
                losses[f'cls_{k}'] = v
                
        return losses
        
    def forward_test(self, img, img_metas, **kwargs):
        x = self.backbone(img)
        x = self.neck(x)
        
        results = {}
        if self.det_head:
            results['det'] = self.det_head.simple_test(x, img_metas)
            
        if self.seg_head:
            results['seg'] = self.seg_head(x, img_metas) # Raw outputs
            
        if self.cls_head:
            results['cls'] = self.cls_head(x)
            
        return results
