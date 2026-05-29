# RSCoTr_Small.py - For verification
model = dict(
    type='MultiTaskLearner',
    backbone_cfg=dict(
        pretrained=True, 
    ),
    neck_cfg=dict(
        in_channels=[96, 192, 384, 768],
        out_channels=256,
        num_outs=4
    ),
    det_head_cfg=dict(
        num_classes=15, # DOTA has 15 classes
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
            sampler=dict(type='PseudoSampler'),
            dn_cfg=dict(
                noise_scale=dict(label=0.5, box=1.0),
                group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=100)
            )
        ),
        test_cfg=dict(max_per_img=100)
    ),
    seg_head_cfg=dict(
        # LoveDA usually has 7 classes
        num_classes=7,
        in_channels=[256, 256, 256, 256],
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
    ),
    cls_head_cfg=dict(
        num_classes=30, # AID has 30 classes
        in_channels=[256, 256, 256, 256]
    )
)

# Dataset settings
data_root_aid = 'data'
data_root_dota = 'data'
data_root_loveda = 'data'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# Batch sizes
data = dict(
    samples_per_gpu=dict(
        cls=2,
        seg=2,
        det=1
    ),
    workers_per_gpu=0,
    train=dict(
        aid=dict(root=data_root_aid, split='train_100'),
        dota=dict(root=data_root_dota, split='train_100'),
        loveda=dict(root=data_root_loveda, split='train_100')
    ),
    val=dict(
        aid=dict(root=data_root_aid, split='val_100'),
        dota=dict(root=data_root_dota, split='val_100'),
        loveda=dict(root=data_root_loveda, split='val_100')
    ),
    test=dict(
        aid=dict(root=data_root_aid, split='test_100'),
        dota=dict(root=data_root_dota, split='test_100'),
        loveda=dict(root=data_root_loveda, split='test_100')
    )
)

# Optimizer
optimizer = dict(
    type='AdamW', 
    lr=5e-5, 
    backbone_lr=5e-6, 
    weight_decay=1e-4,
    betas=(0.9, 0.999)
)

optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))

# Learning policy
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=10,
    warmup_ratio=0.001,
    step=[40, 50]) 

runner = dict(type='IterBasedRunner', max_iters=60) # Run 60 iters (20 per task roughly)

# Checkpoint config
checkpoint_config = dict(interval=20) 

# Log config
log_config = dict(
    interval=5,
    hooks=[
        dict(type='TextLoggerHook'),
    ])

# Runtime settings
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
