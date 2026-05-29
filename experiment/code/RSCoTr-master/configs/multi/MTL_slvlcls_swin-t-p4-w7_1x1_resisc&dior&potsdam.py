# MTL_slvlcls_swin-t-p4-w7_1x1_resisc&dior&potsdam.py
# Mapped datasets: RESISC -> AID, DIOR -> DOTA, Potsdam -> LoveDA

# Model settings
model = dict(
    type='MultiTaskLearner',
    backbone_cfg=dict(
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
    ),
    neck_cfg=dict(
        in_channels=[96, 192, 384, 768],
        out_channels=256,
        num_outs=4
    ),
    det_head_cfg=dict(
        num_classes=16,  # DOTA: 15 classes + background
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
        num_classes=7,  # LoveDA: 7 classes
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
        num_classes=30,  # AID: 30 classes
        in_channels=[256, 256, 256, 256]
    )
)

# Dataset settings
data_root_aid = 'data/Small AID'
data_root_dota = 'data/DOTA'
data_root_loveda = 'data/LoveDA/Train/Train'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='Resize', img_scale=(224, 224), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
]

test_pipeline = [
    dict(type='Resize', keep_ratio=True),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=0,
    train=dict(
        aid=dict(root=data_root_aid, split='test'),
        # dota=dict(root=data_root_dota, split='train'),
        loveda=dict(root=data_root_loveda, split='Rural')
    ),
    val=dict(
        aid=dict(root=data_root_aid, split='test'),
        # dota=dict(root=data_root_dota, split='val'),
        loveda=dict(root=data_root_loveda, split='Rural')
    )
)

# Optimizer
optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.05)
optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))

# Learning policy
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 11])

runner = dict(type='EpochBasedRunner', max_epochs=5)

# Checkpoint config
checkpoint_config = dict(interval=1)

# Log config
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
    ])

# Runtime settings
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
