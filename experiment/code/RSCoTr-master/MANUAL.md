# RSCoTr 操作手册

## 1. 项目结构

本项目包含以下核心目录：

- `src/`: 核心模型代码
  - `models/`: 模型定义 (MultiTaskLearner, DINOHead, Mask2FormerHead 等)
  - `datasets/`: 数据集类定义
- `mtl/`: 训练引擎与数据加载框架 (Legacy)
  - `apis/`: 训练流程控制
  - `data/`: 数据加载器构建
- `tools/`: 执行脚本
  - `train.py`: 训练启动脚本
  - `test.py`: 推理启动脚本
- `data/`: 数据集存放目录 (AID, DOTA, LoveDA)
- `configs/`: 配置文件目录 (用户需自行创建或使用现有配置)

## 2. 训练流程

### 2.1 数据准备

请确保数据存放在 `data/` 目录下，结构如下：

```
data/
  ├── AID/
  │   ├── train/
  │   ├── val/
  │   └── test/
  ├── DOTA/
  │   ├── train/
  │   ├── val/
  │   └── annotations/
  └── LoveDA/
      ├── train/
      ├── val/
      └── test/
```

### 2.2 启动训练

使用 `tools/train.py` 启动训练。

**基本命令：**

```bash
python tools/train.py <CONFIG_FILE> [Arguments]
```

**参数说明：**

- `config`: 配置文件路径 (必选)
- `--work-dir`: 日志和模型保存路径 (默认 `work_dirs/<config_name>`)
- `--gpus`: 使用 GPU 数量 (单机训练)
- `--resume-from`: 从检查点恢复训练

**示例：**

```bash
# 单 GPU 训练
python tools/train.py configs/mtl_r50_1x.py --gpus 1

# 指定保存目录
python tools/train.py configs/mtl_r50_1x.py --work-dir work_dirs/exp1
```

### 2.3 训练监控

训练过程中，日志会实时输出到终端并保存在 `work_dirs/<config_name>/<timestamp>.log`。
日志包含当前 Epoch、Iter、LR 以及各项 Loss (det, seg, cls)。

## 3. 推理流程

### 3.1 启动推理

使用 `tools/test.py` 对单张图像进行推理。

**基本命令：**

```bash
python tools/test.py <CONFIG_FILE> <CHECKPOINT_FILE> <IMAGE_FILE> [Arguments]
```

**参数说明：**

- `config`: 训练时使用的配置文件
- `checkpoint`: 训练好的模型权重文件 (.pth)
- `img`: 输入图像路径
- `--device`: 推理设备 (默认 `cuda:0`, 可选 `cpu`)
- `--out`: 输出结果图像路径 (可选)

**示例：**

```bash
python tools/test.py configs/mtl_r50_1x.py work_dirs/exp1/latest.pth data/DOTA/images/train/P0001.png --out result.png
```

### 3.2 结果解析

推理脚本会在终端输出结果字典，包含：
- `det`: 检测框和得分
- `seg`: 分割掩码
- `cls`: 分类结果

若指定 `--out`，可视化结果将保存至指定路径。

## 4. 依赖说明

- PyTorch
- MMCV (用于 Runner 和 Config)
- Numpy, OpenCV (用于数据处理)
