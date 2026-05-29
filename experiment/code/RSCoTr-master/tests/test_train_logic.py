import unittest
import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.datasets.samplers import TaskAwareBatchSampler
from src.models.multitask_learner import MultiTaskLearner
from tools.train import UnifiedDataset

class MockDataset(Dataset):
    def __init__(self, length, task_type):
        self.length = length
        self.task_type = task_type
        
    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        # Return dummy data matching UnifiedDataset expectation partially
        # But UnifiedDataset wraps this.
        # So this MockDataset simulates the raw dataset (AID, DOTA, etc.)
        if self.task_type == 'cls':
            return torch.randn(3, 224, 224), 0
        elif self.task_type == 'det':
            return torch.randn(3, 224, 224), {'boxes': torch.tensor([[0, 0, 10, 10]]), 'labels': torch.tensor([1])}
        elif self.task_type == 'seg':
            return torch.randn(3, 224, 224), torch.zeros(224, 224)

class TestTrainLogic(unittest.TestCase):
    
    def test_batch_isolation(self):
        """Test if TaskAwareBatchSampler isolates tasks in batches."""
        # Setup datasets
        ds1 = MockDataset(10, 'cls') # 0-9
        ds2 = MockDataset(10, 'det') # 10-19
        ds3 = MockDataset(10, 'seg') # 20-29
        
        # We don't need UnifiedDataset for Sampler test, just ConcatDataset
        # But to be closer to reality:
        u_ds1 = UnifiedDataset(ds1, 'cls')
        u_ds2 = UnifiedDataset(ds2, 'det')
        u_ds3 = UnifiedDataset(ds3, 'seg')
        
        concat_ds = ConcatDataset([u_ds1, u_ds2, u_ds3])
        
        batch_size = 4
        sampler = TaskAwareBatchSampler(concat_ds, batch_size=batch_size, drop_last=False, shuffle=True)
        
        # Iterate and check
        for batch_indices in sampler:
            # Check if all indices in batch belong to the same task
            # Task 1: 0-9
            # Task 2: 10-19
            # Task 3: 20-29
            
            task_ids = []
            for idx in batch_indices:
                if 0 <= idx < 10:
                    task_ids.append(1)
                elif 10 <= idx < 20:
                    task_ids.append(2)
                elif 20 <= idx < 30:
                    task_ids.append(3)
            
            # Assert all elements in task_ids are the same
            self.assertTrue(len(set(task_ids)) == 1, f"Batch contains mixed tasks: {batch_indices}")
            
    def test_empty_annotation_filtering(self):
        """Test if MultiTaskLearner correctly skips heads when data is empty."""
        # This requires instantiating the model, which might be complex.
        # We can mock the logic or use a minimal config.
        
        # Minimal config
        # Swin-T default embed_dim is 96. If we don't override properly or if it has multiple stages.
        # Let's adjust neck to accept what Swin produces.
        # Assuming Swin produces a tuple of features.
        backbone_cfg = dict(embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24]) 
        # Swin output channels: 96, 192, 384, 768
        neck_cfg = dict(in_channels=[96, 192, 384, 768], out_channels=16, num_outs=4)
        
        # Mock heads to track execution
        # Since we can't easily mock internal methods without extensive mocking lib usage,
        # we will check if the logic in forward_train handles empty inputs without crashing 
        # or (better) check coverage.
        # Alternatively, we can subclass MultiTaskLearner and override heads.
        
        class MockHead:
            def __init__(self):
                self.called = False
            def forward_train(self, *args, **kwargs):
                self.called = True
                return {'loss': 0.0}
            def loss(self, *args, **kwargs):
                self.called = True
                return {'loss': 0.0}
            def __call__(self, *args, **kwargs):
                return (None, None) # Mock output for seg/cls
                
        model = MultiTaskLearner(
            backbone_cfg=backbone_cfg,
            neck_cfg=neck_cfg,
            det_head_cfg=None, # We'll inject mock heads
            seg_head_cfg=None,
            cls_head_cfg=None
        )
        
        # Inject mock heads
        model.det_head = MockHead()
        model.seg_head = MockHead()
        model.cls_head = MockHead()
        
        # Test Case 1: All Empty
        # Create dummy inputs
        img = torch.randn(1, 3, 224, 224)
        img_metas = [{}]
        gt_bboxes = [torch.zeros((0, 4))] # Empty
        gt_labels = [torch.zeros((0,))] 
        gt_masks = [torch.zeros((0, 224, 224))] # Empty
        gt_seg_labels = [torch.zeros((0,))]
        gt_cls_label = torch.tensor([-100]) # Ignore index
        
        model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, 
            gt_labels=gt_labels, 
            gt_masks=gt_masks, 
            gt_semantic_seg=None,
            gt_seg_labels=gt_seg_labels,
            gt_cls_label=gt_cls_label
        )
        
        self.assertFalse(model.det_head.called, "Det head called with empty data")
        self.assertFalse(model.seg_head.called, "Seg head called with empty data")
        self.assertFalse(model.cls_head.called, "Cls head called with empty data")
        
        # Test Case 2: Valid Detection
        model.det_head.called = False
        gt_bboxes_valid = [torch.tensor([[0, 0, 10, 10]])]
        model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes_valid, 
            gt_labels=gt_labels, 
            gt_masks=gt_masks, 
            gt_semantic_seg=None,
            gt_cls_label=gt_cls_label
        )
        self.assertTrue(model.det_head.called, "Det head NOT called with valid data")
        self.assertFalse(model.seg_head.called)

        # Test Case 3: Valid Segmentation
        model.det_head.called = False
        model.seg_head.called = False
        gt_masks_valid = [torch.ones((1, 224, 224))]
        gt_seg_labels_valid = [torch.tensor([1])]
        model.forward_train(
            img, img_metas, 
            gt_bboxes=gt_bboxes, 
            gt_labels=gt_labels, 
            gt_masks=gt_masks_valid, 
            gt_semantic_seg=None,
            gt_seg_labels=gt_seg_labels_valid,
            gt_cls_label=gt_cls_label
        )
        self.assertTrue(model.seg_head.called, "Seg head NOT called with valid data")
        
if __name__ == '__main__':
    unittest.main()
