# dataset settings
dataset_type = 'CustomDataset'
data_root = 'data/LoveDA'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)

# LoveDA has 7 classes: Background, Building, Road, Water, Barren, Forest, Agricultural
# But mask shows 5 unique values (0-4), so we use 5 classes
classes = ('Background', 'Building', 'Road', 'Water', 'Barren')
palette = [[255, 255, 255], [255, 0, 0], [255, 255, 0], [0, 0, 255], [159, 129, 183]]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='Resize', img_scale=(1024, 1024), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=None,
        img_ratios=[1.0],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

# CustomDataset expects img_dir and ann_dir to point to directories containing
# images and annotations. For LoveDA, images are in {location}/images_png/
# and masks are in {location}/masks_png/. We need to handle this structure.
dataset_kwargs = dict(
    type=dataset_type,
    data_root=data_root,
    img_suffix='.png',
    seg_map_suffix='.png',
    classes=classes,
    palette=palette,
    ignore_index=255)

# Note: CustomDataset will recursively search for images in subdirectories
# For LoveDA structure: Train/Train/{Rural,Urban}/images_png/*.png
#                       Train/Train/{Rural,Urban}/masks_png/*.png
# We specify the base directory and let CustomDataset handle subdirectories
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        img_dir='Train/Train',
        ann_dir='Train/Train',
        pipeline=train_pipeline,
        **dataset_kwargs),
    val=dict(
        img_dir='Val/Val',
        ann_dir='Val/Val',
        pipeline=val_pipeline,
        **dataset_kwargs),
    test=dict(
        img_dir='Test/Test',
        ann_dir='Test/Test',
        pipeline=test_pipeline,
        **dataset_kwargs))

