# RSCoTr Training and Testing Manual

This manual provides detailed instructions for configuring, training, and testing the remote sensing models using the native PyTorch implementation.

## 1. Environment Configuration

### System Requirements
- OS: Linux or macOS (Windows supported but not tested)
- Python: 3.8 or higher
- CUDA: 11.3+ (Recommended for GPU acceleration)

### Dependencies
Install the required packages using pip:

```bash
pip install torch torchvision numpy matplotlib pillow pycocotools
```

**Note**: `pycocotools` is required for calculating mAP metrics in the Object Detection task.

## 2. Data Preparation

The project expects the following directory structure in `data/`. You can use your own data or generate mock data for testing.

### Generating Mock Data
To verify the pipeline works, run:
```bash
python scripts/create_mock_data.py
```
This will populate `data/AID`, `data/DOTA`, and `data/LoveDA` with synthetic images.

### Real Data Structure

#### 1. AID (Scene Classification)
Standard ImageFolder structure:
```
data/AID/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── val/
    ├── class_1/
    ├── class_2/
    └── ...
```

#### 2. DOTA (Object Detection)
COCO-style annotations required:
```
data/DOTA/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── dota_train.json  # COCO format
    └── dota_val.json    # COCO format
```

#### 3. LoveDA (Semantic Segmentation)
```
data/LoveDA/
├── img_dir/
│   ├── train/
│   └── val/
└── ann_dir/
    ├── train/  # Mask images
    └── val/    # Mask images
```

## 3. Training and Testing

The provided scripts perform both training and validation/testing in a single run.

### Task 1: Scene Classification (AID)
- **Script**: `scripts/train_aid.py`
- **Model**: ResNet18 (Pretrained)
- **Metrics**: Cross Entropy Loss, Top-1 Accuracy, Top-5 Accuracy.
- **Output**:
  - Best model weights: `output/checkpoints/aid_resnet18_best.pth`
  - Logs: `output/logs/train_aid.log`

**Command**:
```bash
python scripts/train_aid.py
```

### Task 2: Object Detection (DOTA)
- **Script**: `scripts/train_dota.py`
- **Model**: Faster R-CNN (ResNet50-FPN)
- **Metrics**: Total Loss, mAP (IoU=0.50:0.95), mAP (IoU=0.50).
- **Output**:
  - Best model weights: `output/checkpoints/dota_fasterrcnn_best.pth`
  - Logs: `output/logs/train_dota.log`

**Command**:
```bash
python scripts/train_dota.py
```

### Task 3: Semantic Segmentation (LoveDA)
- **Script**: `scripts/train_loveda.py`
- **Model**: FCN-ResNet50
- **Metrics**: Cross Entropy Loss, mIoU (Mean Intersection over Union).
- **Visualization**: Generates prediction plots (Input vs GT vs Pred) in `output/vis/loveda/`.
- **Output**:
  - Best model weights: `output/checkpoints/loveda_fcn_best.pth`
  - Logs: `output/logs/train_loveda.log`

**Command**:
```bash
python scripts/train_loveda.py
```

## 4. Common Issues & Troubleshooting

**Q: `ModuleNotFoundError: No module named 'pycocotools'`**
A: You are missing the COCO evaluation API. Install it via:
```bash
pip install pycocotools
# On Windows, you might need:
pip install pycocotools-windows
```

**Q: `RuntimeError: CUDA out of memory`**
A: Reduce the `batch_size` in the training script (e.g., change 32 to 16 or 8).

**Q: Top-5 Accuracy is missing or incorrect.**
A: The script automatically adjusts. If your dataset has fewer than 5 classes, Top-5 logic will degrade gracefully (e.g., become Top-K where K=num_classes).

## 5. Result Locations

| Item | Location |
|------|----------|
| **Logs** | `output/logs/` |
| **Checkpoints** | `output/checkpoints/` |
| **Visualizations** | `output/vis/` |

Check these directories after training to find your results.
