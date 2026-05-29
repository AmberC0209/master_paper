"""
fig03_backbone_neck.py
Swin Transformer Backbone + ChannelMapper 特征提取流程架构图
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 300,
    'axes.grid': False,
})

# ── 配色 ──────────────────────────────────────────────────────────────────────
C_BLUE_DARK  = '#2C5F8A'
C_BLUE_MED   = '#4C72B0'
C_BLUE_LIGHT = '#E8F4FD'

# Stage 渐变色（浅→深，对应 Stage1→4）
STAGE_FILLS  = ['#D6EAF8', '#AED6F1', '#5DADE2', '#2471A3']
STAGE_TEXTS  = ['#1A3A5C', '#1A3A5C', '#000000', '#FFFFFF']

C_NECK_FILL  = '#EDE7F6'
C_NECK_STR   = '#8172B3'
C_NECK_EXTRA = '#D7BDE2'
C_NECK_ESTR  = '#7D3C98'

C_FPN_FILL   = '#FDEBD0'
C_FPN_STR    = '#C44E52'
C_P5_FILL    = '#F9EBEA'

C_PM_FILL    = '#F5F5F5'
C_PM_STR     = '#999999'

C_ARROW_BB   = '#2C5F8A'
C_ARROW_NECK = '#8172B3'
C_ARROW_OUT  = '#C44E52'

# ── 画布 ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(28.8, 12.8))
ax.set_xlim(0, 18)
ax.set_ylim(0, 8)
ax.set_aspect('equal')
ax.axis('off')
fig.patch.set_facecolor('white')

# ── 辅助函数 ──────────────────────────────────────────────────────────────────

def draw_box(ax, x, y, w, h, label_lines, fill, edgecolor, lw=1.5,
             fontsize=14, text_colors=None, radius=0.15, linestyle='-'):
    """绘制圆角矩形 + 多行文字"""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=lw, edgecolor=edgecolor, facecolor=fill,
                         linestyle=linestyle, zorder=3)
    ax.add_patch(box)
    if text_colors is None:
        text_colors = ['black'] * len(label_lines)
    total = len(label_lines)
    line_h = h / (total + 0.5)
    for i, (line, tc) in enumerate(zip(label_lines, text_colors)):
        ty = y + h - (i + 0.8) * line_h
        fs = fontsize if i == 0 else fontsize - 1
        fw = 'bold' if i == 0 else 'normal'
        ax.text(x + w / 2, ty, line, ha='center', va='center',
                fontsize=fs, fontweight=fw, color=tc, zorder=6)

def draw_arrow(ax, x0, y0, x1, y1, color, lw=1.5, arrowstyle='->', connectionstyle='arc3,rad=0.0'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=arrowstyle, color=color,
                                lw=lw, connectionstyle=connectionstyle),
                zorder=5)

def draw_dashed_rect(ax, x, y, w, h, color, lw=1.5, label='', label_y_offset=0):
    rect = mpatches.FancyBboxPatch((x, y), w, h,
                                   boxstyle="round,pad=0,rounding_size=0.2",
                                   linewidth=lw, edgecolor=color, facecolor='none',
                                   linestyle='--', zorder=2)
    ax.add_patch(rect)
    if label:
        ax.text(x + w / 2, y + h + 0.1 + label_y_offset, label,
                ha='center', va='bottom', fontsize=14, fontweight='bold',
                color=color, zorder=6)

# ── 布局参数 ──────────────────────────────────────────────────────────────────
# Y 坐标（从上到下：Stage1最上，Stage4最下）
Y_STAGE = [6.2, 4.7, 3.2, 1.5]   # Stage 1/2/3/4 的 y 坐标（矩形底边）
H_STAGE = 1.0
W_STAGE = 2.2

X_INPUT   = 0.3
X_PATCH   = 2.2
X_STAGE   = 4.8
X_NECK    = 9.5
X_OUT     = 14.5

W_INPUT   = 1.5
W_PATCH   = 1.3
W_NECK    = 2.0
W_OUT     = 2.8
W_PM      = 1.4
H_PM      = 0.5
H_NECK    = 0.8
H_OUT     = 0.8
H_INPUT   = 0.9

# 垂直中心（输入居中于 Stage2/3）
Y_INPUT_MID = (Y_STAGE[1] + Y_STAGE[2]) / 2 + H_STAGE / 2
Y_INPUT = Y_INPUT_MID - H_INPUT / 2

# ── 分组框 ──────────────────────────────────────────────────────────────────
# Backbone 分组框
draw_dashed_rect(ax, 4.5, 1.2, W_STAGE + 0.6, 6.3, C_BLUE_DARK, lw=2)
ax.text(4.5 + (W_STAGE + 0.6) / 2, 7.65, 'Swin Transformer Backbone',
        ha='center', va='bottom', fontsize=14, fontweight='bold', color=C_BLUE_DARK, zorder=4)

# Neck 分组框
draw_dashed_rect(ax, 9.2, 1.2, W_NECK + 2.6, 6.3, C_NECK_STR, lw=2)
ax.text(9.2 + (W_NECK + 2.6) / 2, 7.65, 'ChannelMapper (Neck)',
        ha='center', va='bottom', fontsize=14, fontweight='bold', color=C_NECK_STR, zorder=4)

# Output 分组框
draw_dashed_rect(ax, 14.2, 1.2, W_OUT + 0.6, 6.3, C_FPN_STR, lw=2)
ax.text(14.2 + (W_OUT + 0.6) / 2, 7.65, 'Multi-Scale Features',
        ha='center', va='bottom', fontsize=14, fontweight='bold', color=C_FPN_STR, zorder=4)

# ── 输入图像 ──────────────────────────────────────────────────────────────────
draw_box(ax, X_INPUT, Y_INPUT, W_INPUT, H_INPUT,
         ['Input Image', 'H × W × 3'],
         C_BLUE_LIGHT, C_BLUE_DARK, lw=2, fontsize=14,
         text_colors=[C_BLUE_DARK, '#444444'])

# ── Patch Partition ──────────────────────────────────────────────────────────
Y_PATCH = (Y_STAGE[0] + Y_STAGE[1]) / 2 + H_STAGE / 2 - 0.45
draw_box(ax, X_PATCH, Y_PATCH, W_PATCH, 0.9,
         ['Patch Partition', '4× 下采样'],
         C_PM_FILL, C_PM_STR, lw=1, fontsize=14,
         text_colors=['#333333', '#666666'])

# ── Stage 模块 ───────────────────────────────────────────────────────────────
STAGE_LABELS = [
    ['Stage 1', 'W-MSA / SW-MSA × 2', 'C × (H/4) × (W/4)', 'Low-level features'],
    ['Stage 2', 'W-MSA / SW-MSA × 2', '2C × (H/8) × (W/8)'],
    ['Stage 3', 'W-MSA / SW-MSA × 6', '4C × (H/16) × (W/16)'],
    ['Stage 4', 'W-MSA / SW-MSA × 2', '8C × (H/32) × (W/32)', 'High-level semantic'],
]
STAGE_TC = [
    [STAGE_TEXTS[0], '#444444', '#C44E52', '#777777'],
    [STAGE_TEXTS[1], '#444444', '#C44E52'],
    [STAGE_TEXTS[2], '#333333', '#C44E52'],
    ['#FFFFFF', '#DDDDDD', '#FFCCCC', '#EEEEEE'],
]

stage_centers = []
for i in range(4):
    sy = Y_STAGE[i]
    h = H_STAGE + (0.2 if i in [0, 3] else 0)  # Stage1/4 稍高
    sy_adj = sy - (0.1 if i in [0, 3] else 0)
    draw_box(ax, X_STAGE, sy_adj, W_STAGE, h,
             STAGE_LABELS[i], STAGE_FILLS[i], C_BLUE_DARK, lw=1.5,
             fontsize=14, text_colors=STAGE_TC[i])
    stage_centers.append((X_STAGE + W_STAGE / 2, sy_adj + h / 2))

# ── Patch Merging 节点 ───────────────────────────────────────────────────────
PM_Y = [
    (Y_STAGE[0] - 0.1 + Y_STAGE[1] + H_STAGE) / 2 - H_PM / 2,
    (Y_STAGE[1] + Y_STAGE[2] + H_STAGE) / 2 - H_PM / 2,
    (Y_STAGE[2] + Y_STAGE[3] + H_STAGE) / 2 - H_PM / 2,
]
PM_X = X_STAGE + (W_STAGE - W_PM) / 2

for py in PM_Y:
    draw_box(ax, PM_X, py, W_PM, H_PM,
             ['Patch Merging  2×↓'],
             C_PM_FILL, C_PM_STR, lw=1, fontsize=14,
             text_colors=['#555555'])

# ── ChannelMapper 卷积块 ─────────────────────────────────────────────────────
# Stage2/3/4 对应的颈部 1×1 Conv
NECK_STAGE_IDX = [1, 2, 3]   # Stage2, Stage3, Stage4
NECK_LABELS = [
    ['1×1 Conv', '2C → 256'],
    ['1×1 Conv', '4C → 256'],
    ['1×1 Conv', '8C → 256'],
]
neck_centers = []
for k, si in enumerate(NECK_STAGE_IDX):
    sy = Y_STAGE[si]
    h = H_NECK + (0.1 if si == 3 else 0)
    cy = sy + H_STAGE / 2 - h / 2
    draw_box(ax, X_NECK, cy, W_NECK, h,
             NECK_LABELS[k],
             C_NECK_FILL, C_NECK_STR, lw=1.5, fontsize=14,
             text_colors=[C_NECK_STR, '#555555'])
    neck_centers.append((X_NECK + W_NECK / 2, cy + h / 2))

# 额外的 stride-2 3×3 Conv（P5）
P5_CONV_Y = Y_STAGE[3] - 1.2
draw_box(ax, X_NECK + 2.3, P5_CONV_Y, W_NECK, H_NECK + 0.15,
         ['3×3 Conv  stride=2', '256 → 256'],
         C_NECK_EXTRA, C_NECK_ESTR, lw=1.5, fontsize=14,
         text_colors=[C_NECK_ESTR, '#555555'])
p5_conv_center = (X_NECK + 2.3 + W_NECK / 2, P5_CONV_Y + (H_NECK + 0.15) / 2)

# ── 输出特征金字塔 ───────────────────────────────────────────────────────────
OUT_LABELS = [
    ['P2', '256 × (H/8) × (W/8)'],
    ['P3', '256 × (H/16) × (W/16)'],
    ['P4', '256 × (H/32) × (W/32)'],
    ['P5', '256 × (H/64) × (W/64)'],
]
OUT_FILLS  = [C_FPN_FILL, C_FPN_FILL, C_FPN_FILL, C_P5_FILL]
out_centers = []
for k, si in enumerate(NECK_STAGE_IDX):
    sy = Y_STAGE[si]
    cy = sy + H_STAGE / 2 - H_OUT / 2
    draw_box(ax, X_OUT, cy, W_OUT, H_OUT,
             OUT_LABELS[k],
             OUT_FILLS[k], C_FPN_STR, lw=2, fontsize=14,
             text_colors=['#C44E52', '#333333'])
    out_centers.append((X_OUT + W_OUT / 2, cy + H_OUT / 2))

# P5 输出
P5_OUT_Y = P5_CONV_Y + (H_NECK + 0.15) / 2 - H_OUT / 2
draw_box(ax, X_OUT, P5_OUT_Y, W_OUT, H_OUT,
         OUT_LABELS[3],
         C_P5_FILL, C_FPN_STR, lw=2, fontsize=14,
         text_colors=['#C44E52', '#333333'])
out_centers.append((X_OUT + W_OUT / 2, P5_OUT_Y + H_OUT / 2))

# ── 连接箭头 ──────────────────────────────────────────────────────────────────

def mid_right(x, y, w, h): return (x + w, y + h / 2)
def mid_left(x, y, w, h):  return (x,     y + h / 2)
def mid_top(x, y, w, h):   return (x + w / 2, y + h)
def mid_bot(x, y, w, h):   return (x + w / 2, y)

# Input → Patch Partition (orthogonal)
ax.annotate('', xy=(X_PATCH, Y_PATCH + 0.45), xytext=(X_INPUT + W_INPUT, Y_INPUT + H_INPUT / 2),
            arrowprops=dict(arrowstyle='->', color=C_ARROW_BB, lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'), zorder=5)

# Patch Partition → Stage1（正交折线：先水平后垂直）
s1_bot_x = X_STAGE + W_STAGE / 2
s1_bot_y = Y_STAGE[0] - 0.1   # 底边（Stage1调整后）
pp_top_x = X_PATCH + W_PATCH / 2
pp_top_y = Y_PATCH + 0.9
ax.annotate('', xy=(s1_bot_x, s1_bot_y), xytext=(pp_top_x, pp_top_y),
            arrowprops=dict(arrowstyle='->', color=C_ARROW_BB, lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'), zorder=5)

# Stage1 ↓ PM → Stage2 → PM → Stage3 → PM → Stage4
for i in range(3):
    # Stage_i 底 → PM_i 顶
    st_x = X_STAGE + W_STAGE / 2
    st_bot_y = Y_STAGE[i] - (0.1 if i == 0 else 0)
    pm_top_y = PM_Y[i] + H_PM
    draw_arrow(ax, st_x, st_bot_y, st_x, pm_top_y, C_ARROW_BB, lw=1.5)
    # PM_i 底 → Stage_{i+1} 顶
    st_next_top_y = Y_STAGE[i + 1] + H_STAGE
    pm_bot_y = PM_Y[i]
    draw_arrow(ax, st_x, pm_bot_y, st_x, st_next_top_y, C_ARROW_BB, lw=1.5)

# Stage2/3/4 → ChannelMapper 1×1 Conv（正交折线）
for k, si in enumerate(NECK_STAGE_IDX):
    sx = X_STAGE + W_STAGE
    sy_c = Y_STAGE[si] + H_STAGE / 2
    nx = X_NECK
    ny_c = neck_centers[k][1]
    ax.annotate('', xy=(nx, ny_c), xytext=(sx, sy_c),
                arrowprops=dict(arrowstyle='->', color=C_ARROW_NECK, lw=1.5,
                                connectionstyle='angle,angleA=0,angleB=90'), zorder=5)

# Stage4 → P5 conv（额外下采样：正交折线）
nc4_x = X_NECK + W_NECK   # 1×1 conv for Stage4 右边
nc4_y = neck_centers[2][1]
ax.annotate('', xy=(p5_conv_center[0] - W_NECK / 2, p5_conv_center[1]),
            xytext=(nc4_x, nc4_y),
            arrowprops=dict(arrowstyle='->', color=C_NECK_ESTR, lw=1.5,
                            linestyle='dashed',
                            connectionstyle='angle,angleA=0,angleB=90'), zorder=5)
# 标注：stride-2
mid_x = (nc4_x + p5_conv_center[0] - W_NECK / 2) / 2
mid_y = (nc4_y + p5_conv_center[1]) / 2 + 0.15
ax.text(mid_x, mid_y, 'stride-2\nextra downsample', ha='center', va='bottom',
        fontsize=14, color=C_NECK_ESTR, style='italic', zorder=5)

# ChannelMapper 1×1 Conv → 输出 P2/P3/P4（正交折线）
for k in range(3):
    nx_r = X_NECK + W_NECK
    ny_c = neck_centers[k][1]
    ox = X_OUT
    oy_c = out_centers[k][1]
    ax.annotate('', xy=(ox, oy_c), xytext=(nx_r, ny_c),
                arrowprops=dict(arrowstyle='->', color=C_ARROW_OUT, lw=1.5,
                                connectionstyle='angle,angleA=0,angleB=90'), zorder=5)

# P5 conv → P5 输出（正交折线）
ax.annotate('', xy=(X_OUT, out_centers[3][1]),
            xytext=(p5_conv_center[0] + W_NECK / 2, p5_conv_center[1]),
            arrowprops=dict(arrowstyle='->', color=C_ARROW_OUT, lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'), zorder=5)

# ── 标注文字 ──────────────────────────────────────────────────────────────────
ax.text(8.75, 0.5, 'C = 96 (Swin-T) / 128 (Swin-S)',
        ha='center', va='center', fontsize=14, color='#666666', style='italic')
ax.text(15.9, 0.5, 'Output: 256 channels each',
        ha='center', va='center', fontsize=14, color=C_FPN_STR, fontweight='bold')

# Stage1 不进入颈部说明
ax.text(X_STAGE + W_STAGE / 2, Y_STAGE[0] + H_STAGE + 0.25,
        '(Stage 1 output not fed to Neck)',
        ha='center', va='bottom', fontsize=14, color='#999999', style='italic')

# ── 保存 ──────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.5)
OUTPUT = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_backbone_neck.png'
plt.savefig(OUTPUT, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {OUTPUT}")
