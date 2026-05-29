# draw.io 绘图规范

适用于：架构图/流程图（B 节）和模块级模型架构图（B2 节）。配色与字体见 `references/视觉设计规范.md`。

---

## B. 架构图/流程图

适用场景：系统流程图、数据处理管线、技术路线图、模块关系图。

### 执行流程

1. 根据描述生成 draw.io XML，保存到 `figures/figN_描述.drawio`
2. 确保 draw.io CLI 可用：
   ```bash
   if ! command -v drawio &>/dev/null; then
     brew install --cask drawio
   fi
   ```
3. 用 draw.io CLI 导出 PNG（**必须成功**）：
   ```bash
   /Applications/draw.io.app/Contents/MacOS/draw.io --export --format png --scale 2 --border 10 --output figures/figN_描述.png figures/figN_描述.drawio
   ```
   如仍失败，尝试备用路径：`drawio`、`/opt/homebrew/bin/drawio`
4. 验证 PNG 文件存在且大小 > 0，如失败则诊断并重试（最多 3 次）
5. **始终保留 `.drawio` 源文件**，不得删除

### 通用设计规范

**模块样式（4 层级）：**

| 模块类型 | 填充色 | 边框色 | 字体色 | 用途 |
|---------|--------|--------|--------|------|
| 输入/数据源 | `#E8F4FD`（浅蓝） | `#4C72B0` | `#333333` | 数据集、输入数据 |
| 处理/模型 | `#FFF2E0`（浅橙） | `#DD8452` | `#333333` | 算法模块、处理步骤 |
| 输出/结果 | `#4C72B0`（钢蓝） | `#2C5F8A` | `#FFFFFF` | 最终输出，白色加粗字体 |
| 辅助/注释 | `#F5F5F5`（浅灰） | `#999999` | `#666666` | 分组框、注释说明 |

**连接线与布局：**

| 参数 | 值 |
|------|-----|
| 连接线样式 | 正交折线（`edgeStyle=orthogonalEdgeStyle`）|
| 箭头 | 实心三角（`endArrow=block;endFill=1`） |
| 线宽 | 1.5px（`strokeWidth=1.5`） |
| 线色 | `#666666`（中灰） |
| 字体 | `Microsoft YaHei`（中文）/ `Arial`（英文），11pt |
| 圆角 | 所有矩形 `rounded=1`（8px 圆角） |
| 模块间距 | ≥ 20px；内边距 ≥ 10px |

### XML 基础模板

```xml
<mxfile>
  <diagram name="图名称">
    <mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="1169" pageHeight="827" math="0" shadow="0">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <!-- 输入模块（浅蓝） -->
        <mxCell id="2" value="输入数据" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F4FD;strokeColor=#4C72B0;fontFamily=Microsoft YaHei;fontSize=11;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="100" y="100" width="160" height="60" as="geometry"/>
        </mxCell>
        <!-- 处理模块（浅橙） -->
        <mxCell id="4" value="处理模块" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFF2E0;strokeColor=#DD8452;fontFamily=Microsoft YaHei;fontSize=11;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="320" y="100" width="160" height="60" as="geometry"/>
        </mxCell>
        <!-- 输出模块（深蓝白字） -->
        <mxCell id="5" value="输出结果" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#4C72B0;strokeColor=#2C5F8A;fontFamily=Microsoft YaHei;fontSize=11;fontColor=#FFFFFF;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="540" y="100" width="160" height="60" as="geometry"/>
        </mxCell>
        <!-- 连接线 -->
        <mxCell id="3" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="2" target="4" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
        <mxCell id="6" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="4" target="5" parent="1">
          <mxGeometry relative="1" as="geometry"/>
        </mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```

---

## B2. 模块级模型架构图

适用场景：以功能模块为基本单元，展示模块之间的数据流关系和层级结构。

### 适用场景

| 场景 | 示例 |
|------|------|
| 模型总体架构 | Backbone → Neck → Shared Encoder → [Det Head, Seg Head, Cls Head] |
| Encoder-Decoder 结构 | Transformer Encoder 6层 → Decoder 6层，标注 Query/Memory 流向 |
| 多任务分支 | 共享特征 → 并行分发至多个任务头 |
| 网络层级纵览 | Stage 1-4 的逐级下采样，标注通道数与分辨率 |

### 模型架构专用组件配色

在通用 4 层级配色基础上增加细分样式：

| 组件类型 | 填充色 | 边框色 | style 关键属性 | 示例 |
|---------|--------|--------|----------------|------|
| 骨干网络（Backbone） | `#E8F4FD` | `#4C72B0` | `strokeWidth=2` | Swin Transformer |
| 编码器（Encoder） | `#E0F0E8` | `#55A868` | `strokeWidth=1.5` | Deformable Encoder |
| 解码器（Decoder） | `#FFF2E0` | `#DD8452` | `strokeWidth=1.5` | DINO Decoder |
| 特征处理（Neck/FPN） | `#F0EBF8` | `#8172B3` | `strokeWidth=1.5` | ChannelMapper |
| 任务头（Head） | `#FDEEEE` | `#C44E52` | `strokeWidth=1.5` | Detection Head |
| 损失函数 | `#FFF8E0` | `#CCB974` | `dashed=1` | Focal Loss |
| 分组容器 | `#FAFAFA` | `#CCCCCC` | `dashed=1;strokeWidth=1` | "Shared Parameters" |

### 布局规则

- 默认从左到右（输入在左、输出在右），多任务分支在右侧纵向展开
- 纵向深度超过 5 层时改为从上到下
- 连接线上方标注特征维度（`C×H×W`），8pt 斜体灰色，仅在维度变化处标注
- 用虚线矩形（`dashed=1`）分组相关模块，标题 8pt 灰色斜体放左上角
- 重复结构用模块右下角小标注（如 "×6 layers"），避免重复画框
- 多任务头扇形分发，各分支垂直等距对齐
- 跳跃连接用弯曲虚线箭头（`curved=1;dashed=1`，颜色 `#55A868`）

### 模型架构 XML 模板

```xml
<mxfile>
  <diagram name="Model Architecture">
    <mxGraphModel dx="1422" dy="800" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1" page="1"
                  pageScale="1" pageWidth="1600" pageHeight="900" math="0" shadow="0">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <!-- 分组框：共享参数 -->
        <mxCell id="g1" value="Shared Parameters" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FAFAFA;strokeColor=#CCCCCC;dashed=1;strokeWidth=1;fontFamily=Arial;fontSize=8;fontStyle=2;fontColor=#888888;verticalAlign=top;align=left;spacingLeft=8;spacingTop=4;" vertex="1" parent="1">
          <mxGeometry x="40" y="30" width="600" height="200" as="geometry"/>
        </mxCell>
        <!-- 输入 -->
        <mxCell id="input" value="Input Image&lt;br&gt;&lt;font style='font-size:8px;color:#888'&gt;3×H×W&lt;/font&gt;" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F4FD;strokeColor=#4C72B0;fontFamily=Arial;fontSize=10;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="60" y="90" width="120" height="60" as="geometry"/>
        </mxCell>
        <!-- 骨干网络 -->
        <mxCell id="backbone" value="Swin-T Backbone" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F4FD;strokeColor=#4C72B0;strokeWidth=2;fontFamily=Arial;fontSize=10;fontColor=#333333;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="230" y="80" width="130" height="80" as="geometry"/>
        </mxCell>
        <!-- 编码器 -->
        <mxCell id="encoder" value="Shared Encoder&lt;br&gt;&lt;font style='font-size:8px;color:#888'&gt;6× Deformable Attn&lt;/font&gt;" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#E0F0E8;strokeColor=#55A868;strokeWidth=1.5;fontFamily=Arial;fontSize=10;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="420" y="80" width="160" height="80" as="geometry"/>
        </mxCell>
        <!-- 三个任务头 -->
        <mxCell id="det" value="DINO Detection Head" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FDEEEE;strokeColor=#C44E52;strokeWidth=1.5;fontFamily=Arial;fontSize=10;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="660" y="30" width="150" height="55" as="geometry"/>
        </mxCell>
        <mxCell id="seg" value="Mask2Former Seg Head" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FDEEEE;strokeColor=#C44E52;strokeWidth=1.5;fontFamily=Arial;fontSize=10;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="660" y="105" width="150" height="55" as="geometry"/>
        </mxCell>
        <mxCell id="cls" value="MlvlCls Cls Head" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FDEEEE;strokeColor=#C44E52;strokeWidth=1.5;fontFamily=Arial;fontSize=10;fontColor=#333333;" vertex="1" parent="1">
          <mxGeometry x="660" y="180" width="150" height="55" as="geometry"/>
        </mxCell>
        <!-- 连接线 -->
        <mxCell style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="input" target="backbone" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="backbone" target="encoder" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="encoder" target="det" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="encoder" target="seg" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell style="edgeStyle=orthogonalEdgeStyle;strokeColor=#666666;strokeWidth=1.5;endArrow=block;endFill=1;" edge="1" source="encoder" target="cls" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```
