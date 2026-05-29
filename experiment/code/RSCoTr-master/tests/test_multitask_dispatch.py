import unittest
import torch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner

class MockHead:
    def __init__(self, name):
        self.name = name
        self.called = False
        
    def forward_train(self, *args, **kwargs):
        self.called = True
        return {'loss': torch.tensor(0.0)}
        
    def loss(self, *args, **kwargs):
        self.called = True
        return {'loss': torch.tensor(0.0)}
        
    def __call__(self, *args, **kwargs):
        # Return dummy for seg/cls
        return (torch.randn(1, 10), None)

import torch.nn as nn

class MockBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.empty(0))
        
    def forward(self, x):
        return (torch.randn(1, 96, 56, 56),)

class MockNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.empty(0))
        
    def forward(self, x):
        return (torch.randn(1, 256, 56, 56),)

class TestMultiTaskDispatch(unittest.TestCase):
    def setUp(self):
        # Use dummy configs as placeholders
        backbone_cfg = dict(embed_dim=96)
        neck_cfg = dict(in_channels=[96], out_channels=16, num_outs=1)
        
        self.model = MultiTaskLearner(
            backbone_cfg=backbone_cfg,
            neck_cfg=neck_cfg,
            det_head_cfg=None, 
            seg_head_cfg=None,
            cls_head_cfg=None
        )
        
        # Mock backbone and neck to avoid shape mismatches
        self.model.backbone = MockBackbone()
        self.model.neck = MockNeck()
        
        # Inject mock heads
        self.model.det_head = MockHead('det')
        self.model.seg_head = MockHead('seg')
        self.model.cls_head = MockHead('cls')
        
    def test_dispatch_by_task_type(self):
        """Test if task_type correctly forces head execution."""
        img = torch.randn(1, 3, 224, 224)
        img_metas = [{}]
        
        # Scenario 1: Task is 'det', but cls data is valid
        # This simulates the case where data might be ambiguous, but task_type is explicit
        gt_bboxes = [torch.tensor([[0,0,10,10]])]
        gt_labels = [torch.tensor([1])]
        gt_cls_label = torch.tensor([1]) # Valid cls label!
        
        self.model.det_head.called = False
        self.model.cls_head.called = False
        
        self.model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, gt_labels=gt_labels, 
            gt_masks=None, gt_semantic_seg=None,
            gt_cls_label=gt_cls_label,
            task_type='det' # Explicitly DET
        )
        
        self.assertTrue(self.model.det_head.called, "Det head should be called for task_type='det'")
        self.assertFalse(self.model.cls_head.called, "Cls head should NOT be called for task_type='det' even with valid cls data")
        
        # Scenario 2: Task is 'cls', but det data is valid (or dummy valid)
        self.model.det_head.called = False
        self.model.cls_head.called = False
        
        self.model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, gt_labels=gt_labels, 
            gt_masks=None, gt_semantic_seg=None,
            gt_cls_label=gt_cls_label,
            task_type='cls' # Explicitly CLS
        )
        
        self.assertFalse(self.model.det_head.called, "Det head should NOT be called for task_type='cls'")
        self.assertTrue(self.model.cls_head.called, "Cls head should be called for task_type='cls'")
        
    def test_fallback_behavior(self):
        """Test fallback when task_type is None."""
        img = torch.randn(1, 3, 224, 224)
        img_metas = [{}]
        
        # Case 1: Valid Det, Empty Cls (ignore index)
        gt_bboxes = [torch.tensor([[0,0,10,10]])]
        gt_labels = [torch.tensor([1])]
        gt_cls_label = torch.tensor([-100])
        
        self.model.det_head.called = False
        self.model.cls_head.called = False
        
        self.model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, gt_labels=gt_labels, 
            gt_masks=None, gt_semantic_seg=None,
            gt_cls_label=gt_cls_label,
            task_type=None
        )
        
        self.assertTrue(self.model.det_head.called)
        self.assertFalse(self.model.cls_head.called)
        
        # Case 2: Empty Det (zeros), Valid Cls
        gt_bboxes = [torch.zeros((0, 4))]
        gt_cls_label = torch.tensor([1])
        
        self.model.det_head.called = False
        self.model.cls_head.called = False
        
        self.model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, gt_labels=gt_labels, 
            gt_masks=None, gt_semantic_seg=None,
            gt_cls_label=gt_cls_label,
            task_type=None
        )
        
        self.assertFalse(self.model.det_head.called)
        self.assertTrue(self.model.cls_head.called)

if __name__ == '__main__':
    unittest.main()
