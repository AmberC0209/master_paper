# RSCoTr (Native PyTorch Implementation)

This project provides a native PyTorch implementation for three remote sensing tasks:
1. **Object Detection** (DOTA Dataset)
2. **Semantic Segmentation** (LoveDA Dataset)
3. **Scene Classification** (AID Dataset)

The project has been restructured to be lightweight, modular, and free of heavy dependencies (like MMLab).

## Project Structure

```
RSCoTr-master/
├── data/                  # Dataset directory
│   ├── AID/               # Scene Classification
│   ├── DOTA/              # Object Detection
│   └── LoveDA/            # Semantic Segmentation
├── src/                   # Core Source Code
│   ├── datasets/          # Dataset loading logic
│   ├── models/            # Model definitions (inline in scripts currently, but extensible)
│   └── utils/             # Helper functions (logging, visualization)
├── scripts/               # Training and Testing Scripts
│   ├── train_aid.py       # AID Training Pipeline
│   ├── train_dota.py      # DOTA Training Pipeline
│   ├── train_loveda.py    # LoveDA Training Pipeline
│   └── create_mock_data.py # Mock data generator for testing
├── output/                # Outputs
│   ├── logs/              # Training logs
│   ├── checkpoints/       # Model weights (*.pth)
│   └── vis/               # Visualizations (LoveDA predictions)
└── docs/                  # Documentation
    ├── MANUAL.md          # Detailed User Manual
    └── CHANGELOG.md       # Version History
```

## Requirements

- Python 3.8+
- PyTorch >= 1.11.0
- torchvision >= 0.12.0
- numpy
- matplotlib
- pillow
- pycocotools (for DOTA detection evaluation)

Install dependencies:
```bash
pip install torch torchvision numpy matplotlib pillow pycocotools
```

## Quick Start

### 1. Prepare Data
You can either place real data in `data/` or generate mock data for verification:
```bash
python scripts/create_mock_data.py
```

### 2. Run Training
- **Scene Classification (AID)**:
  ```bash
  python scripts/train_aid.py
  ```
- **Object Detection (DOTA)**:
  ```bash
  python scripts/train_dota.py
  ```
- **Semantic Segmentation (LoveDA)**:
  ```bash
  python scripts/train_loveda.py
  ```

## Documentation
For detailed instructions on configuration, training, and testing, please refer to [MANUAL.md](docs/MANUAL.md).
