# matplotlib 绘图规范

适用于：数据分析图（A 节）和机制级模型架构图（A2 节）。配色与字体见 `references/视觉设计规范.md`。

---

## A. 数据分析图

适用场景：精度曲线、损失曲线、消融实验柱状图、混淆矩阵、对比散点图、热力图。

### 执行流程

1. 在 `figures/scripts/` 目录下创建脚本 `figN_描述.py`（N 为图号）
2. 脚本末尾保存图像到 `figures/figN_描述.png`
3. 执行脚本，验证输出文件存在且大小 > 0
4. 如失败，诊断错误修复后重试，最多 3 次

### 脚本模板

```python
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# ============ 全局样式（所有脚本必须复制此段） ============
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': ['Times New Roman', 'Heiti TC', 'PingFang HK'],
    'font.size': 10,
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#CCB974']
# ============ 全局样式结束 ============

fig, ax = plt.subplots(figsize=(7, 4))

# --- 绘图逻辑（数据直接硬编码，不依赖外部文件） ---

ax.set_xlabel('X 轴标签', fontsize=10)
ax.set_ylabel('Y 轴标签', fontsize=10)
ax.set_title('图标题', fontsize=11)
ax.legend(framealpha=0.9, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig('figures/figN_描述.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: figures/figN_描述.png")
```

---

## A2. 机制级模型架构图

适用场景：需要展示特征图维度变化、注意力计算过程、窗口划分等细粒度信息的机制示意图。使用 `matplotlib.patches` 手工绘制，**不使用 axes 坐标轴**。

### 适用场景

| 场景 | 示例 |
|------|------|
| 特征图变换 | 输入图像 → Patch Embedding → 多尺度特征金字塔，标注每级 C×H×W |
| 注意力机制 | Q/K/V 矩阵运算、窗口划分与移位窗口示意、可变形采样点分布 |
| 编解码器内部 | Encoder Layer 内部结构（Attention → FFN → Residual）、Decoder 交叉注意力流 |
| 掩码预测 | Query Embedding × Pixel Embedding → Mask 的点积过程 |

### 设计规范

**画布设置：**
- 使用 `fig, ax = plt.subplots()` 后执行 `ax.set_xlim(); ax.set_ylim(); ax.axis('off')` 关闭坐标轴
- 所有元素用 `matplotlib.patches.FancyBboxPatch`（圆角矩形）和 `matplotlib.patches.FancyArrowPatch`（箭头）绘制
- 图宽 7~10 inch，高度根据内容自适应
- **文字层级规则：** 所有文字标签的 `zorder` 必须高于其所在图形元素。推荐：背景/分组框 zorder=0~1，图形 zorder=2~4，箭头 zorder=5，文字 zorder=6+

**组件配色：**

| 组件类型 | 填充色 | 边框色 | 说明 |
|---------|--------|--------|------|
| 输入/特征图 | `#E8F4FD` | `#4C72B0` | 输入图像、中间特征图 |
| 处理模块 | `#FFF2E0` | `#DD8452` | Attention、FFN、Conv 等运算 |
| 输出/预测 | `#4C72B0` | `#2C5F8A` | 最终输出（白色文字） |
| 辅助标注 | `#F5F5F5` | `#999999` | 分组框、虚线框 |
| 残差连接 | 无填充 | `#55A868` | 虚线弧形箭头 |

**特征图表示方法：**
- 用立体长方体（平行四边形+矩形组合）表示 3D 特征图
- 在长方体旁标注维度：`C×H×W`（如 `256×64×64`），字体 8pt，颜色 `#666666`
- 不同分辨率的特征图用不同大小的长方体表示（大=高分辨率，小=低分辨率）

**运算符号与标注：**
- 矩阵乘法：`⊗` 或 `MatMul`；逐元素加：`⊕`；拼接：`Concat`
- 箭头上方标注操作名称（如 "1×1 Conv", "GAP", "Softmax"），字体 8pt 斜体

**箭头规范：**
- 数据流箭头：实线，`#666666`，线宽 1.5
- 残差/跳跃连接：虚线弧形，`#55A868`，线宽 1.0
- 广播/复制：虚线直线，`#999999`，线宽 1.0

### 脚本模板

```python
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib as mpl
import numpy as np

# ============ 全局样式 ============
mpl.rcParams.update({
    'font.family': ['Times New Roman', 'Heiti TC', 'PingFang HK'],
    'font.size': 9,
    'axes.unicode_minus': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
C_INPUT = '#E8F4FD';  C_INPUT_B = '#4C72B0'
C_PROC  = '#FFF2E0';  C_PROC_B  = '#DD8452'
C_OUT   = '#4C72B0';  C_OUT_B   = '#2C5F8A'
C_AUX   = '#F5F5F5';  C_AUX_B   = '#999999'
C_ARROW = '#666666';  C_SKIP    = '#55A868'
C_TEXT  = '#333333';  C_DIM     = '#666666'

def draw_box(ax, x, y, w, h, label, fill, border,
             fontcolor='#333333', fontsize=9, fontweight='normal', zorder=2):
    box = patches.FancyBboxPatch((x, y), w, h,
        boxstyle='round,pad=0.02', facecolor=fill, edgecolor=border,
        linewidth=1.2, zorder=zorder)
    ax.add_patch(box)
    ax.text(x+w/2, y+h/2, label, ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight, color=fontcolor, zorder=zorder+1)

def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, style='->', lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

def draw_feature_map(ax, x, y, w, h, depth=0.15, fill=C_INPUT, border=C_INPUT_B):
    d = depth * w
    ax.add_patch(patches.Rectangle((x, y), w, h,
        facecolor=fill, edgecolor=border, linewidth=1.0, zorder=2))
    ax.add_patch(plt.Polygon(
        [(x, y+h), (x+d, y+h+d), (x+w+d, y+h+d), (x+w, y+h)],
        facecolor=fill, edgecolor=border, linewidth=1.0, zorder=2, alpha=0.85))
    ax.add_patch(plt.Polygon(
        [(x+w, y), (x+w+d, y+d), (x+w+d, y+h+d), (x+w, y+h)],
        facecolor=fill, edgecolor=border, linewidth=1.0, zorder=2, alpha=0.7))

def draw_dim_label(ax, x, y, text, fontsize=7):
    ax.text(x, y, text, ha='center', va='top', fontsize=fontsize,
            color=C_DIM, fontstyle='italic')
# ============ 全局样式结束 ============

fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, 10); ax.set_ylim(0, 4)
ax.axis('off'); ax.set_aspect('equal')

# --- 在此绘制架构图 ---

plt.tight_layout()
plt.savefig('figures/figN_描述.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: figures/figN_描述.png")
```

### 常见机制图绘制模式

**1. Transformer Block 内部结构**
```
[Input] → [LN] → [Attention] → [⊕] → [LN] → [FFN] → [⊕] → [Output]
                                 ↑ residual                ↑ residual
```
用 draw_box 绘制子模块，虚线弧形箭头表示残差连接。

**2. 多尺度特征金字塔**
用不同大小的 draw_feature_map 表示不同分辨率（大在上，小在下），右侧 draw_dim_label 标注维度。

**3. 注意力采样示意（可变形注意力）**
左侧特征图网格上标注参考点（红色圆点）和采样偏移点（蓝色小叉），右侧 draw_box 标注 "Weighted Sum"。

**4. 窗口划分与移位窗口**
不同颜色网格区域表示窗口划分，虚线框表示移位后边界，箭头标注 "Cyclic Shift"。
