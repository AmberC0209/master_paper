
import sys
import os
import torch

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner

def test_mtl_instantiation():
    print("Testing MultiTaskLearner Instantiation...")
    
    # Configs
    backbone_cfg = dict(
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=False,
        convert_weights=False
    )
    
    neck_cfg = dict(
        in_channels=[96, 192, 384, 768],
        out_channels=256,
        num_outs=4
    )
    
    # DINO Head Config
    det_head_cfg = dict(
        num_classes=80,
        in_channels=256,
        num_query=100,
        transformer=dict(
            type='DinoTransformer',
            embed_dims=256,
            encoder=dict(
                num_layers=6,
                num_heads=8,
                feedforward_channels=1024,
                dropout=0.1,
                num_levels=4,
                num_points=4
            ),
            decoder=dict(
                num_layers=6,
                num_heads=8,
                feedforward_channels=1024,
                dropout=0.1,
                num_levels=4,
                num_points=4,
                return_intermediate=True
            ),
            as_two_stage=True,
            num_feature_levels=4,
            two_stage_num_proposals=100
        ),
        train_cfg=dict(
            assigner=dict(
                type='HungarianAssigner',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                iou_cost=dict(type='IoUCost', weight=2.0)
            ),
            sampler=dict(type='PseudoSampler'), # Placeholder
            dn_cfg=dict(
                    noise_scale=dict(label=0.5, box=1.0),
                    group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=100)
                )
        ),
        test_cfg=dict(max_per_img=100)
    )
    
    # Mask2Former Head Config
    seg_head_cfg = dict(
        num_classes=150,
        in_channels=[256, 256, 256, 256], # Input features from neck
        feat_channels=256,
        out_channels=256,
        num_queries=100,
        pixel_decoder=dict(
            type='MSDeformAttnPixelDecoder',
            in_channels=[256, 256, 256, 256],
            strides=[4, 8, 16, 32],
            feat_channels=256,
            out_channels=256,
            norm_cfg=dict(type='GN', num_groups=32),
            act_cfg=dict(type='ReLU'),
            encoder=dict(
                num_layers=6,
                embed_dims=256,
                num_heads=8,
                num_levels=3,
                num_points=4,
                feedforward_channels=1024,
                dropout=0.0
            ),
            positional_encoding=dict(
                type='SinePositionalEncoding',
                num_feats=128,
                normalize=True)
        ),
        transformer_decoder=dict(
            embed_dims=256,
            num_layers=9,
            num_heads=8,
            feedforward_channels=2048,
            dropout=0.0
        ),
        train_cfg=dict(
            assigner=dict(
                type='MaskHungarianAssigner',
                cls_cost=dict(type='ClassificationCost', weight=2.0),
                mask_cost=dict(type='CrossEntropyLossCost', weight=5.0),
                dice_cost=dict(type='DiceCost', weight=2.0)
            ),
            sampler=dict(type='MaskPseudoSampler')
        )
    )
    
    # Classification Head Config
    cls_head_cfg = dict(
        num_classes=1000,
        in_channels=[256, 256, 256, 256]
    )
    
    model = MultiTaskLearner(
        backbone_cfg=backbone_cfg,
        neck_cfg=neck_cfg,
        det_head_cfg=det_head_cfg,
        seg_head_cfg=seg_head_cfg,
        cls_head_cfg=cls_head_cfg
    )
    
    print("Model instantiated successfully!")
    
    # Test Forward
    print("Testing Forward Pass (Dummy Input)...")
    img = torch.randn(1, 3, 224, 224)
    img_metas = [dict(
        img_shape=(224, 224, 3),
        ori_shape=(224, 224, 3),
        scale_factor=1.0,
        pad_shape=(224, 224, 3),
        batch_input_shape=(224, 224)
    )]
    
    # Forward Test
    try:
        if torch.cuda.is_available():
            model = model.cuda()
            img = img.cuda()
        
        # Test mode
        model.eval()
        with torch.no_grad():
            outputs = model(img, img_metas=img_metas)
            print("Forward Test (Test Mode) Successful")
            print("Output keys:", outputs.keys())
            if 'det' in outputs:
                print(f"Detection Output Type: {type(outputs['det'])}")
                print(f"Detection Output Length: {len(outputs['det'])}")
                if len(outputs['det']) > 0:
                     bboxes, scores = outputs['det'][0]
                     print(f"Sample BBox Shape: {bboxes.shape}")
                     print(f"Sample Score Shape: {scores.shape}")
            
        # Test Training Mode
        print("Testing Forward Train...")
        gt_bboxes = [torch.tensor([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 60.0, 60.0]])]
        gt_labels = [torch.tensor([1, 2])]
        gt_masks = [torch.zeros((128, 128))] # Dummy masks
        
        if torch.cuda.is_available():
            gt_bboxes = [b.cuda() for b in gt_bboxes]
            gt_labels = [l.cuda() for l in gt_labels]
            gt_masks = [m.cuda() for m in gt_masks]
        
        # MTL forward_train signature:
        # forward_train(self, img, img_metas, gt_bboxes=None, gt_labels=None, gt_masks=None, gt_semantic_seg=None, **kwargs)
        
        losses = model(img, img_metas=img_metas, return_loss=True, 
                       gt_bboxes=gt_bboxes, gt_labels=gt_labels, gt_masks=gt_masks)
        print("Forward Train Successful")
        print("Loss keys:", losses.keys())
        
    except Exception as e:
        print(f"Forward Test Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_mtl_instantiation()
