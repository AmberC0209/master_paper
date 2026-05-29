# RSCoTr 模型架构详解

本文档详细解析 RSCoTr 项目中的多任务学习模型架构。该模型基于 Swin Transformer 主干网络，通过共享的特征提取器和任务特定的 Head，同时实现目标检测（Detection）、实例分割（Segmentation）和场景分类（Classification）三个任务。

## 1. 整体架构 (Overview)

模型类: `MultiTaskLearner` (位于 `src/models/multitask_learner.py`)

整体数据流如下：
```mermaid
graph TD
    Image[Input Image] --> Backbone[Swin Transformer Backbone]
    Backbone --> |Multi-scale Features| Neck[Channel Mapper]
    Neck --> |Unified Channels| DetHead[DINO Detection Head]
    Neck --> |Unified Channels| SegHead[Mask2Former Seg Head]
    Neck --> |Unified Channels| ClsHead[Multi-level Cls Head]
    
    DetHead --> DetResults[BBoxes & Scores]
    SegHead --> SegResults[Masks & Labels]
    ClsHead --> ClsResults[Scene Categories]
```

---

## 2. 核心组件详解

### 2.1 主干网络 (Backbone)
*   **类名**: `SwinTransformerBackbone`
*   **来源**: 基于 `torchvision.models.swin_t`
*   **配置文件**: `configs/multi/MTL_slvlcls_swin-t-p4-w7_1x1_resisc&dior&potsdam.py`
*   **参数**:
    *   `embed_dim`: 96 (基础通道数)
    *   `depths`: [2, 2, 6, 2] (各阶段的层数)
    *   `num_heads`: [3, 6, 12, 24] (注意力头数)
    *   `window_size`: 7 (窗口注意力大小)
    *   `out_indices`: (0, 1, 2, 3) (输出 4 个阶段的特征图)
*   **功能**:
    提取图像的多尺度特征。输出 4 层特征图，分辨率分别为原图的 1/4, 1/8, 1/16, 1/32。
    *   Stage 1: Channel 96
    *   Stage 2: Channel 192
    *   Stage 3: Channel 384
    *   Stage 4: Channel 768

#### 2.1.1 Swin Transformer Block 详解
Swin Transformer 的基本单元是 **Swin Transformer Block**，它通常成对出现，包含两个连续的子模块：

1.  **第一个子模块 (W-MSA)**:
    *   结构: `LN -> W-MSA (Window-based Multi-head Self-Attention) -> Residual -> LN -> MLP -> Residual`
    *   **核心机制**: 将图像划分成不重叠的窗口 (Window Size = 7x7)，只在每个窗口内部计算 Self-Attention。这大大降低了计算复杂度（从 $O(H^2W^2)$ 降到 $O(HW)$）。
    
2.  **第二个子模块 (SW-MSA)**:
    *   结构: `LN -> SW-MSA (Shifted Window-based Multi-head Self-Attention) -> Residual -> LN -> MLP -> Residual`
    *   **核心机制**: 引入**循环移位 (Cyclic Shift)** 操作，将窗口位置移动 (shift_size = window_size // 2)，使得新窗口跨越了原来的窗口边界。
    *   **作用**: 解决了 W-MSA 窗口间无法交互信息的问题，实现了跨窗口的全局信息传递。

这两个子模块是**串行连接 (Sequential)** 的，而不是并行相加。即：
`Input -> [W-MSA Block] -> Intermediate -> [SW-MSA Block] -> Output`

不过，在**每个子模块内部**，都广泛使用了**残差连接 (Residual Connection)**，即输入和输出是相加的 (`x = x + f(x)`)，这保证了梯度的有效传播。

### 2.2 颈部 (Neck)
*   **类名**: `ChannelMapper`
*   **功能**: 特征对齐。将 Backbone 输出的不同通道数的特征图统一映射到相同的通道数，便于后续 Head 处理。
*   **参数**:
    *   `in_channels`: [96, 192, 384, 768] (对应 Backbone 的输出)
    *   `out_channels`: 256 (统一输出通道)
    *   `kernel_size`: 1 (使用 1x1 卷积进行降维/升维)
*   **输出**: 4 层特征图，通道数均为 256。

### 2.3 目标检测 Head (Detection Head)
*   **类名**: `DINOHead`
*   **任务**: DOTA 数据集目标检测
*   **关键参数**:
    *   `num_query`: 100 (预测 100 个目标)
    *   `embed_dims`: 256 (特征维度)
    *   `transformer`: `DinoTransformer`
        *   `encoder`: 6 层, 8 个头, FFN 1024 维
        *   `decoder`: 6 层, 8 个头, FFN 1024 维
*   **Encoder-Decoder 机制详解**:
    DINO (DETR with Improved DeNoising Anchor Boxes) 是一个端到端的 Transformer 检测器。
    
    1.  **Encoder (编码器)**:
        *   **输入**: Neck 输出的 4 层多尺度特征图 (Level 0~3)，通道数均为 256。
        *   **结构**: 6 层 `DeformableDetrTransformerEncoderLayer`。
        *   **核心操作**: `MultiScaleDeformableAttention` (num_levels=4, num_points=4)。
        *   **机制**: 
            *   Encoder 不再是对所有像素做全局 Attention (计算量太大)，而是对每个像素点，只采样参考点周围的 4 个采样点 (Sampling Points) 进行聚合。
            *   这使得 Encoder 能够高效地融合多尺度上下文信息，输出**增强后的图像特征 (Memory)**。
    
    2.  **Decoder (解码器)**:
        *   **输入**: 
            *   `Query`: 100 个可学习的 Content Query + Anchor Box (Positional Query)。
            *   `Value/Key`: Encoder 输出的 Memory。
        *   **结构**: 6 层 `DeformableDetrTransformerDecoderLayer`。
        *   **核心操作**: 
            *   `Self-Attention`: Query 之间交互，抑制重复框 (NMS-free 的关键)。
            *   `Cross-Attention`: 每个 Query 根据预测的 Anchor Box 位置，去 Encoder 特征图中“看”对应的区域。
        *   **DeNoising (DN) 训练策略**: 
            *   DINO 引入了去噪训练 (DN)。除了正常的 100 个 Query 外，还输入了一些加了噪声的真实标签 (GT) 作为 Query。
            *   Decoder 需要学会从噪声中恢复出真实的 GT。这加速了收敛，使模型更快学会“如何微调锚框”。
            *   *注：推理时只使用正常的 100 个 Query。*

#### 2.3.1 Deformable Attention 机制深度解析
为了解决标准 Transformer 计算量过大（与像素数平方相关）且收敛慢的问题，DINO 使用了 `MultiScaleDeformableAttention`。

1.  **DeformableDetrTransformerEncoderLayer**:
    *   **输入**: Query (特征点), Reference Points (参考点位置)。
    *   **结构**: `Self-Attention (Deformable)` -> `FFN`。
    *   **工作流程**:
        对于特征图上的每一个 Query (代表一个位置)：
        1.  **参考点 (Reference Point)**: 确定当前 Query 对应的图像坐标 $(p_x, p_y)$。
        2.  **偏移量预测 (Sampling Offsets)**: 
            *   通过一个全连接层 (`nn.Linear`)，基于 Query 特征预测出 $K$ 个偏移量 $(\Delta x_k, \Delta y_k)$。
            *   $K = \text{num\_heads} \times \text{num\_levels} \times \text{num\_points}$。
            *   在本项目配置中，$K = 8 \times 4 \times 4 = 128$ 个点。
        3.  **采样点 (Sampling Locations)**: 
            *   计算最终采样位置：Sampling Location = Reference Point + Offset。
            *   这意味着每个 Query 不需要看全图，只需要看这 128 个“最重要”的位置。
        4.  **特征采样 (Bilinear Interpolation)**: 
            *   由于采样位置可能是小数，使用双线性插值 (`F.grid_sample`) 从多尺度特征图中提取这 128 个点的特征值 `value`。
        5.  **加权聚合 (Aggregation)**: 
            *   同时预测出这 128 个点的注意力权重 `attention_weights`。
            *   将采样的特征值与权重进行加权求和，得到最终的输出特征。
            *   公式: $\text{Output} = \sum_{l=1}^{L} \sum_{k=1}^{K} A_{lk} \cdot W_l \cdot x(p + \Delta p_{lk})$

2.  **优势**:
    *   **稀疏性**: 计算复杂度从 $O(H \times W)$ 降低到 $O(K)$，与图像尺寸无关，只与采样点数有关。
    *   **多尺度融合**: 能够同时从 Level 0 (高分辨率，细节) 到 Level 3 (低分辨率，语义) 采样特征，自然实现了类似 FPN 的多尺度融合。
    *   **自适应**: 偏移量是学习出来的，模型会自动寻找对当前物体最有用的特征区域（比如物体的边界），形状是可变形的。

*   **损失函数 (Losses)**:

    1.  **Focal Loss**: 用于分类 (`loss_cls`)，权重 2.0。
    2.  **L1 Loss**: 用于回归边界框坐标 (`loss_bbox`)，权重 5.0。
    3.  **GIoU Loss**: 用于回归边界框 (`loss_iou`)，权重 2.0。

### 2.4 实例分割 Head (Segmentation Head)
*   **类名**: `Mask2FormerHead`
*   **任务**: LoveDA 数据集语义/实例分割
*   **关键参数**:
    *   `num_queries`: 100
    *   `pixel_decoder`: `MSDeformAttnPixelDecoder` (6 层 Encoder, 256 维)
    *   `transformer_decoder`: `Mask2FormerTransformerDecoder` (9 层, 8 头, 2048 FFN)
*   **Encoder-Decoder 机制详解**:
    Mask2Former 采用了 Meta-Architecture，包含 Pixel Decoder 和 Transformer Decoder。
    
    1.  **Pixel Decoder (充当 Encoder 角色)**:
        *   **类名**: `MSDeformAttnPixelDecoder`。
        *   **输入**: Neck 输出的 4 层多尺度特征 ([256, 256, 256, 256])。
        *   **结构**: 
            *   先通过 1x1 卷积处理输入。
            *   然后经过 6 层 `DeformableDetrTransformerEncoder` (只在后 3 层低分辨率特征上进行，Stride 8, 16, 32)。
            *   最后上采样并融合，输出高分辨率的特征图 (Stride 4)。
        *   **作用**: 生成**Per-pixel Embeddings (像素嵌入)**，即一张包含丰富语义信息的特征图 (Batch, 256, H/4, W/4)。
    
    2.  **Transformer Decoder (解码器)**:
        *   **类名**: `Mask2FormerTransformerDecoder`。
        *   **配置**: 9 层深 (比检测头更深)，8 个 Attention Head。
        *   **核心操作**: `Masked Attention`。
            *   标准的 Cross-Attention 会看整张图。
            *   Masked Attention 会根据上一层预测的 Mask，将背景区域的注意力权重设为 $-\infty$ (Mask out)。
            *   这意味着 Query **只关注前景区域**。这对于分割小物体或重叠物体非常有效。
        *   **输出**: 100 个 Query Embeddings。
    
    3.  **最终输出生成**:
        *   将 Decoder 输出的 Query Embeddings (100, 256) 与 Pixel Decoder 输出的 Pixel Embeddings (256, H/4, W/4) 进行**点积 (Dot Product)**。
        *   结果即为 100 个预测 Mask (100, H/4, W/4)。

*   **损失函数 (Losses)**:
    1.  **CrossEntropyLoss**: 权重 5.0。
    2.  **Dice Loss**: 权重 2.0。
    3.  **Classification Cost**: 权重 2.0。

### 2.5 场景分类 Head (Classification Head)
*   **类名**: `MlvlClsHead`
*   **任务**: AID 数据集场景分类
*   **关键参数**:
    *   `num_classes`: 30
    *   `in_channels`: [256, 256, 256, 256] (来自 Neck 的 4 层特征)
*   **机制说明**:
    场景分类任务通常只需要图像级别的全局语义信息，因此它**不需要**复杂的 Encoder-Decoder 结构。
    
    *   **Head 结构流程**:
        1.  **输入**: 4 层特征图，形状分别为 (B, 256, H/4, W/4), (B, 256, H/8, W/8)...
        2.  **Global Average Pooling (GAP)**: 对每一层特征图进行空间维度的平均池化。
            *   输入: (B, 256, H_i, W_i) -> 输出: (B, 256)。
        3.  **Concatenation**: 将 4 层的池化特征拼接。
            *   输出形状: (B, 256 * 4) = (B, 1024)。
        4.  **Linear Classifier**: 全连接层。
            *   权重矩阵: (30, 1024)。
            *   输出: (B, 30) -> 30 个类别的 Logits。
    
    *   **设计理念**: 利用多尺度特征（浅层纹理 + 深层语义）对场景进行综合判断。

*   **损失函数**:
    *   **CrossEntropyLoss** (交叉熵损失)。

---

## 3. 训练与推理流程

### 3.1 训练流程 (Forward Train)
1.  **输入**: 图像 batch + 标注信息 (gt_bboxes, gt_labels, gt_masks, gt_cls_label)。
2.  **特征提取**: Backbone -> Neck 得到多尺度特征 `x`。
3.  **各任务计算 Loss**:
    *   `det_head.forward_train(x, ...)` -> 计算检测 Loss。
    *   `seg_head.forward_train(x, ...)` -> 计算分割 Loss。
    *   `cls_head.forward_train(x, ...)` -> 计算分类 Loss。
4.  **反向传播**: 将所有 Loss 相加 (`loss = loss_det + loss_seg + loss_cls`) 进行反向传播更新权重。

### 3.2 推理流程 (Forward Test)
1.  **输入**: 图像。
2.  **特征提取**: Backbone -> Neck。
3.  **各任务预测**:
    *   `det_head.simple_test(x)` -> 输出边界框和类别。
    *   `seg_head.simple_test(x)` -> 输出 Mask。
    *   `cls_head.simple_test(x)` -> 输出场景类别。
4.  **后处理**: 对预测结果进行阈值过滤、NMS (如果需要) 等操作，生成最终可视化结果。
