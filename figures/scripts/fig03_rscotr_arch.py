"""
fig03_rscotr_arch.py
RSCoTr 多任务模型架构示意图（学术论文用）
输出: ../fig03_rscotr_arch.png  (10x5 inch, 300 DPI)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ─── 全局字体设置 ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
})

# ─── 画布 ────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")

# ─── 色盲友好配色（Paul Tol 调色板） ────────────────────────────────────────────
C_INPUT   = "#DDDDDD"   # 浅灰
C_SHARED  = "#4477AA"   # 蓝（骨干 / 颈部）
C_DET     = "#EE6677"   # 玫红（检测）
C_SEG     = "#228833"   # 绿（分割）
C_CLS     = "#CCBB44"   # 黄绿（分类）
C_OUT_DET = "#FFCCCC"   # 检测输出底色
C_OUT_SEG = "#CCEECC"   # 分割输出底色
C_OUT_CLS = "#FFFFCC"   # 分类输出底色
C_ARROW   = "#555555"

EDGE_LW   = 1.2
RADIUS    = 0.08

def draw_box(ax, x, y, w, h, label, sublabel=None,
             fc="#FFFFFF", ec="#333333", fontsize=8.5,
             bold=False, lw=EDGE_LW, alpha=1.0):
    """绘制带圆角的矩形框及标签."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={RADIUS}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3, alpha=alpha
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if sublabel:
        ax.text(x, y + h * 0.13, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight=weight, color="white" if fc != C_INPUT else "#222222",
                zorder=4)
        ax.text(x, y - h * 0.22, sublabel,
                ha="center", va="center", fontsize=fontsize - 1.5,
                color="white" if fc != C_INPUT else "#555555",
                style="italic", zorder=4)
    else:
        ax.text(x, y, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight=weight, color="white" if fc not in (C_INPUT, C_OUT_DET, C_OUT_SEG, C_OUT_CLS) else "#222222",
                zorder=4)
    return box

def arrow(ax, x0, y0, x1, y1, color=C_ARROW, lw=1.5):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=12,
        ),
        zorder=5,
    )

# ════════════════════════════════════════════════════════════════════════════════
# 1. 输入图像
# ════════════════════════════════════════════════════════════════════════════════
X_IN = 0.85
draw_box(ax, X_IN, 2.5, 1.2, 1.0,
         "Input Image", "Optical RS Image",
         fc=C_INPUT, ec="#888888", bold=True, fontsize=8.5)

# ════════════════════════════════════════════════════════════════════════════════
# 2. Swin Transformer Backbone（4 个 Stage 小格）
# ════════════════════════════════════════════════════════════════════════════════
X_BB = 3.0
BB_W, BB_H = 2.6, 3.2

# 大外框
bb_outer = FancyBboxPatch(
    (X_BB - BB_W / 2, 2.5 - BB_H / 2), BB_W, BB_H,
    boxstyle=f"round,pad=0.02,rounding_size={RADIUS}",
    linewidth=1.8, edgecolor=C_SHARED, facecolor="#EAF1FB", zorder=2
)
ax.add_patch(bb_outer)
ax.text(X_BB, 2.5 + BB_H / 2 - 0.22, "Swin Transformer Backbone",
        ha="center", va="center", fontsize=9, fontweight="bold",
        color=C_SHARED, zorder=4)

# 4 个 Stage 小框（纵向排列）
stage_labels = ["Stage 1\n(1/4)", "Stage 2\n(1/8)", "Stage 3\n(1/16)", "Stage 4\n(1/32)"]
feat_labels  = ["P3", "P4", "P5", "P6"]
stage_ys = [3.72, 3.00, 2.28, 1.56]   # 从上到下
S_W, S_H = 1.85, 0.50

for i, (sy, sl, fl) in enumerate(zip(stage_ys, stage_labels, feat_labels)):
    draw_box(ax, X_BB, sy, S_W, S_H, sl,
             fc=C_SHARED, ec=C_SHARED, fontsize=7.5, bold=False)
    # 右侧特征标记
    ax.text(X_BB + S_W / 2 + 0.04, sy, fl,
            ha="left", va="center", fontsize=7.5,
            color=C_SHARED, fontstyle="italic", zorder=4)

# ════════════════════════════════════════════════════════════════════════════════
# 3. ChannelMapper（Feature Neck）
# ════════════════════════════════════════════════════════════════════════════════
X_NECK = 5.10
draw_box(ax, X_NECK, 2.5, 0.90, 2.8,
         "Channel\nMapper\n(Neck)",
         fc=C_SHARED, ec=C_SHARED, bold=True, fontsize=8.5)

# ════════════════════════════════════════════════════════════════════════════════
# 4. 三个任务头
# ════════════════════════════════════════════════════════════════════════════════
HEAD_X   = 6.70
HEAD_W   = 1.55
HEAD_H   = 0.58
HEAD_YS  = [3.72, 2.50, 1.28]   # Det / Seg / Cls
HEAD_COLS = [C_DET, C_SEG, C_CLS]
HEAD_LABELS = [
    "DINO\nDetection Head",
    "Mask2Former\nSeg. Head",
    "Classification\nHead",
]

for hx, hy, hc, hl in zip([HEAD_X]*3, HEAD_YS, HEAD_COLS, HEAD_LABELS):
    draw_box(ax, hx, hy, HEAD_W, HEAD_H, hl,
             fc=hc, ec=hc, bold=True, fontsize=7.8)

# ════════════════════════════════════════════════════════════════════════════════
# 5. 输出结果框
# ════════════════════════════════════════════════════════════════════════════════
OUT_X    = 8.70
OUT_W    = 1.45
OUT_H    = 0.50
OUT_YS   = HEAD_YS
OUT_FCS  = [C_OUT_DET, C_OUT_SEG, C_OUT_CLS]
OUT_ECS  = [C_DET, C_SEG, C_CLS]
OUT_LABELS = [
    "Detection\nResult (OBB)",
    "Segmentation\nResult (Mask)",
    "Scene Label\n(Classification)",
]

for oy, ofc, oec, ol in zip(OUT_YS, OUT_FCS, OUT_ECS, OUT_LABELS):
    draw_box(ax, OUT_X, oy, OUT_W, OUT_H, ol,
             fc=ofc, ec=oec, bold=False, fontsize=7.8)

# ════════════════════════════════════════════════════════════════════════════════
# 6. 箭头
# ════════════════════════════════════════════════════════════════════════════════

# 输入 → Backbone（水平）
arrow(ax, X_IN + 0.60, 2.5, X_BB - BB_W / 2 - 0.02, 2.5)

# Backbone 右边 → Neck（水平，从 Backbone 右缘中点出发）
arrow(ax, X_BB + BB_W / 2, 2.5, X_NECK - 0.45 - 0.02, 2.5)

# Neck → 三个任务头（从 Neck 右边中点拉到各 Head 左边）
for hy in HEAD_YS:
    # 先从 Neck 右边 (X_NECK+0.45) 到分叉点 (5.75)，再折到 Head 左侧
    ax.annotate(
        "", xy=(HEAD_X - HEAD_W / 2 - 0.02, hy),
        xytext=(X_NECK + 0.45, 2.5),
        arrowprops=dict(
            arrowstyle="-|>",
            color=C_ARROW,
            lw=1.4,
            mutation_scale=11,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=5,
    )

# 各 Head → 各输出框
for hy, hc in zip(HEAD_YS, HEAD_COLS):
    arrow(ax, HEAD_X + HEAD_W / 2, hy,
          OUT_X - OUT_W / 2 - 0.02, hy, color=hc)

# ════════════════════════════════════════════════════════════════════════════════
# 7. 图例（右下角任务颜色说明）
# ════════════════════════════════════════════════════════════════════════════════
legend_patches = [
    mpatches.Patch(facecolor=C_DET, edgecolor=C_DET, label="Object Detection"),
    mpatches.Patch(facecolor=C_SEG, edgecolor=C_SEG, label="Semantic Segmentation"),
    mpatches.Patch(facecolor=C_CLS, edgecolor=C_CLS, label="Scene Classification"),
    mpatches.Patch(facecolor=C_SHARED, edgecolor=C_SHARED, label="Shared Module"),
]
ax.legend(
    handles=legend_patches,
    loc="lower right",
    fontsize=7.5,
    framealpha=0.85,
    edgecolor="#AAAAAA",
    handlelength=1.2,
    handleheight=0.9,
    borderpad=0.6,
)

# ════════════════════════════════════════════════════════════════════════════════
# 8. 标题 & 保存
# ════════════════════════════════════════════════════════════════════════════════
ax.set_title(
    "Fig. 3  Architecture of RSCoTr Multi-Task Annotation Model",
    fontsize=10, fontweight="bold", pad=6,
    fontfamily="Times New Roman",
)

OUT_PATH = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_rscotr_arch.png"
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"Saved → {OUT_PATH}")
