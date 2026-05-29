# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-01-03

### Refactor
- **Complete Architecture Overhaul**: Transitioned from MMLab-based framework to a lightweight, native PyTorch implementation.
- **Directory Structure**:
  - Moved core logic to `src/`.
  - Moved training scripts to `scripts/`.
  - Centralized outputs to `output/` (logs, checkpoints, visualizations).
- **Cleanup**: Removed unused config files, deprecated tools, and temporary files.

### Added
- **Native PyTorch Implementations**:
  - `src/datasets/`: Dedicated dataset loaders for AID, DOTA, and LoveDA.
  - `src/utils/`: Common utilities for logging and visualization.
- **Scripts**:
  - `scripts/train_aid.py`: Classification pipeline (ResNet18) with Top-1/Top-5 accuracy.
  - `scripts/train_dota.py`: Detection pipeline (Faster R-CNN) with COCO mAP evaluation.
  - `scripts/train_loveda.py`: Segmentation pipeline (FCN-ResNet50) with mIoU and visualization.
  - `scripts/create_mock_data.py`: Tool to generate synthetic data for testing.
- **Documentation**:
  - `README.md`: Updated project overview and quick start.
  - `docs/MANUAL.md`: Comprehensive training and testing guide.

### Removed
- Removed `mmcv`, `mmdet`, `mmseg` dependencies.
- Deleted `configs/` directory containing old MMLab configurations.
- Deleted `tools/` directory containing old inference and utility scripts.
