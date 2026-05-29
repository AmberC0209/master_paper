"""
fig03_ctfim.py
CTFIM（跨任务特征交互模块）详细机制示意图
输出: figures/fig03_ctfim.png  (12x5 inch, 300 DPI)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ─── 全局字体设置 ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})

# ─── 画布 ────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(19.2, 8.0))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

# ─── 配色 ─────────────────────────────────────────────────────────────────────────
C_DET     = "#C44E52"   # 检测 砖红
C_SEG     = "#55A868"   # 分割 翠绿
C_CLS     = "#4C72B0"   # 分类 钢蓝
C_SHARED  = "#4477AA"   # 共享模块蓝
C_SHARED_LIGHT = "#EAF1FB"
C_ARROW   = "#666666"
C_DASHED  = "#999999"
C_BG_STEP = "#F7F9FC"   # 步骤背景
C_BORDER  = "#BBCCDD"   # 步骤边框

EDGE_LW   = 1.2
RADIUS    = 0.06

TASK_COLORS = [C_DET, C_SEG, C_CLS]
TASK_NAMES  = ["det", "seg", "cls"]
TASK_LABELS = ["Detection", "Segmentation", "Classification"]

# ─── 辅助函数 ──────────────────────────────────────────────────────────────────

def draw_box(ax, x, y, w, h, label, sublabel=None,
             fc="#FFFFFF", ec="#333333", fontsize=14,
             bold=False, lw=EDGE_LW, alpha=1.0, text_color=None,
             zorder=3):
    """绘制带圆角的矩形框及标签."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={RADIUS}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder, alpha=alpha
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if text_color is None:
        # auto: white on dark backgrounds
        brightness = sum(int(fc.lstrip('#')[i:i+2], 16) for i in (0,2,4))
        text_color = "#FFFFFF" if brightness < 400 else "#222222"
    if sublabel:
        ax.text(x, y + h * 0.15, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight=weight, color=text_color, zorder=max(zorder+1, 6))
        ax.text(x, y - h * 0.22, sublabel,
                ha="center", va="center", fontsize=fontsize,
                color=text_color, style="italic", zorder=max(zorder+1, 6))
    else:
        ax.text(x, y, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight=weight, color=text_color, zorder=max(zorder+1, 6))
    return box


def draw_arrow(ax, x0, y0, x1, y1, color=C_ARROW, lw=1.5, style="-|>",
               mutation_scale=10, zorder=5):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style, color=color, lw=lw,
            mutation_scale=mutation_scale,
        ),
        zorder=zorder,
    )


def draw_feature_map(ax, x, y, w, h, depth, label, fc="#4477AA",
                     alpha=0.7, fontsize=14, label_below=True):
    """绘制伪 3D 长方体（特征图）."""
    d = depth * 0.12  # 3D 偏移量
    # 前面
    front = plt.Polygon(
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        closed=True, fc=fc, ec="#333333", lw=0.8, alpha=alpha, zorder=4
    )
    ax.add_patch(front)
    # 顶面
    top = plt.Polygon(
        [(x, y + h), (x + w, y + h), (x + w + d, y + h + d), (x + d, y + h + d)],
        closed=True, fc=fc, ec="#333333", lw=0.8, alpha=alpha * 0.75, zorder=4
    )
    ax.add_patch(top)
    # 右面
    right = plt.Polygon(
        [(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)],
        closed=True, fc=fc, ec="#333333", lw=0.8, alpha=alpha * 0.6, zorder=4
    )
    ax.add_patch(right)
    # 标签
    if label:
        ly = y - 0.13 if label_below else y + h + d + 0.13
        va = "top" if label_below else "bottom"
        ax.text(x + w / 2 + d / 2, ly, label,
                ha="center", va=va, fontsize=fontsize, color="#333333",
                zorder=5, fontstyle="italic")


def draw_dim_label(ax, x, y, text, fontsize=14, color="#666666"):
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=color, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def draw_dashed_box(ax, x, y, w, h, label, label_pos="top"):
    """绘制虚线分组框."""
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size=0.08",
        linewidth=1.2, edgecolor=C_BORDER, facecolor=C_BG_STEP,
        linestyle=(0, (4, 3)), zorder=1, alpha=0.6
    )
    ax.add_patch(rect)
    if label_pos == "top":
        ax.text(x + w / 2, y + h + 0.08, label,
                ha="center", va="bottom", fontsize=14, fontweight="bold",
                color="#444444", zorder=2)
    else:
        ax.text(x + w / 2, y - 0.08, label,
                ha="center", va="top", fontsize=14, fontweight="bold",
                color="#444444", zorder=2)


# ════════════════════════════════════════════════════════════════════════════════
#  三个步骤的虚线分组框
# ════════════════════════════════════════════════════════════════════════════════
draw_dashed_box(ax, 0.15, 0.45, 3.65, 4.05,
                "(1) Task Summary Generation")
draw_dashed_box(ax, 4.05, 0.45, 3.30, 4.05,
                "(2) Cross-Task Attention")
draw_dashed_box(ax, 7.60, 0.45, 4.20, 4.05,
                "(3) FiLM Feature Modulation")


# ════════════════════════════════════════════════════════════════════════════════
#  Step 1: Task Summary Generation
# ════════════════════════════════════════════════════════════════════════════════

# 4 级共享编码器特征 F1~F4（3D 长方体，大小递减）
feat_specs = [
    # (x, y, w, h, depth, label)
    (0.35, 2.80, 0.50, 0.70, 4.0, "$F_1$"),
    (0.35, 1.95, 0.45, 0.55, 3.5, "$F_2$"),
    (0.35, 1.25, 0.40, 0.45, 3.0, "$F_3$"),
    (0.35, 0.65, 0.35, 0.35, 2.5, "$F_4$"),
]

for fx, fy, fw, fh, fd, fl in feat_specs:
    draw_feature_map(ax, fx, fy, fw, fh, fd, fl,
                     fc=C_SHARED, alpha=0.6, fontsize=14)

ax.text(0.65, 3.75, "Shared Encoder\nFeatures",
        ha="center", va="center", fontsize=14, color=C_SHARED,
        fontweight="bold", zorder=5)

# 3 个可学习任务查询
Q_X = 1.85
Q_YS = [3.30, 2.30, 1.30]
Q_W, Q_H = 0.60, 0.32

for i, (qy, tc, tn) in enumerate(zip(Q_YS, TASK_COLORS, TASK_NAMES)):
    draw_box(ax, Q_X, qy, Q_W, Q_H, f"$q_{{{tn}}}$",
             fc=tc, ec=tc, fontsize=14, bold=True)

ax.text(Q_X, 3.80, "Task\nQueries",
        ha="center", va="center", fontsize=14, color="#444444",
        fontweight="bold", zorder=5)

# 注意力池化模块
AP_X = 2.85
AP_Y = 2.30
draw_box(ax, AP_X, AP_Y, 0.70, 1.10, "Attention\nPooling",
         fc="#FFFFFF", ec=C_SHARED, fontsize=14, bold=True,
         text_color=C_SHARED)

# 箭头：特征 → 注意力池化（正交折线）
for fx, fy, fw, fh, fd, _ in feat_specs:
    ax.annotate("", xy=(AP_X - 0.35, AP_Y),
                xytext=(fx + fw + fd * 0.12 + 0.05, fy + fh / 2),
                arrowprops=dict(arrowstyle="-|>", color=C_SHARED, lw=0.8,
                                mutation_scale=10,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

# 箭头：查询 → 注意力池化（正交折线）
for qy in Q_YS:
    ax.annotate("", xy=(AP_X - 0.35, AP_Y),
                xytext=(Q_X + Q_W / 2, qy),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=0.8,
                                mutation_scale=10,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

# 注意力公式标注
ax.text(2.0, 0.80, r"$\mathrm{Softmax}\!\left(\frac{q \cdot F^\top}{\sqrt{d}}\right)\!\cdot F$",
        ha="center", va="center", fontsize=14, color="#555555",
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC",
                  lw=0.6, alpha=0.9))

# 输出摘要向量
S_X = 3.50
S_YS = [3.30, 2.30, 1.30]
S_W, S_H = 0.20, 0.30

for sy, tc, tn in zip(S_YS, TASK_COLORS, TASK_NAMES):
    rect = FancyBboxPatch(
        (S_X - S_W / 2, sy - S_H / 2), S_W, S_H,
        boxstyle=f"round,pad=0.01,rounding_size=0.03",
        linewidth=1.0, edgecolor=tc, facecolor=tc, zorder=4, alpha=0.8
    )
    ax.add_patch(rect)
    ax.text(S_X, sy, f"$s_{{{tn}}}$",
            ha="center", va="center", fontsize=14, color="white",
            fontweight="bold", zorder=5)

# 箭头：注意力池化 → 摘要向量（正交折线）
for sy in S_YS:
    ax.annotate("", xy=(S_X - S_W / 2 - 0.03, sy),
                xytext=(AP_X + 0.35, AP_Y),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=0.9,
                                mutation_scale=10,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

draw_dim_label(ax, S_X, 0.80, "256-d", fontsize=14)


# ════════════════════════════════════════════════════════════════════════════════
#  Step 2: Cross-Task Attention
# ════════════════════════════════════════════════════════════════════════════════

# 堆叠矩阵 S
STACK_X = 4.55
STACK_Y = 2.30
STACK_W = 0.55
STACK_H = 1.00

# 绘制堆叠的 3 个向量条
for i, (tc, tn) in enumerate(zip(TASK_COLORS, TASK_NAMES)):
    stripe_y = STACK_Y + 0.30 - i * 0.30
    rect = plt.Rectangle(
        (STACK_X - STACK_W / 2, stripe_y - 0.12), STACK_W, 0.24,
        fc=tc, ec="#333333", lw=0.6, alpha=0.7, zorder=4
    )
    ax.add_patch(rect)

ax.text(STACK_X, STACK_Y + 0.70, "$S \\in \\mathbb{R}^{3 \\times 256}$",
        ha="center", va="center", fontsize=14, color="#333333", zorder=5)

# 箭头：摘要向量 → 堆叠（正交折线）
for sy in S_YS:
    ax.annotate("", xy=(STACK_X - STACK_W / 2 - 0.03, STACK_Y),
                xytext=(S_X + S_W / 2 + 0.03, sy),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW, lw=0.9,
                                mutation_scale=10,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

# 4-Head Self-Attention 模块
SA_X = 5.60
SA_Y = 2.30
draw_box(ax, SA_X, SA_Y, 0.85, 0.70, "4-Head\nSelf-Attn",
         fc=C_SHARED, ec=C_SHARED, fontsize=14, bold=True)

# 箭头：堆叠 → Self-Attention
draw_arrow(ax, STACK_X + STACK_W / 2 + 0.03, STACK_Y,
           SA_X - 0.42 - 0.03, SA_Y, color=C_ARROW, lw=1.2)

# 残差连接（虚线弧形箭头）
ax.annotate(
    "", xy=(SA_X + 0.42 + 0.15, SA_Y),
    xytext=(STACK_X - STACK_W / 2 - 0.05, STACK_Y),
    arrowprops=dict(
        arrowstyle="-|>", color=C_DASHED, lw=1.0,
        linestyle=(0, (3, 3)),
        connectionstyle="arc3,rad=-0.5",
        mutation_scale=10,
    ),
    zorder=3,
)
ax.text(5.10, 1.20, "Residual", ha="center", va="center",
        fontsize=14, color=C_DASHED, fontstyle="italic", zorder=5)

# 加号（残差加法）
add_x = SA_X + 0.42 + 0.25
draw_box(ax, add_x, SA_Y, 0.22, 0.22, "+",
         fc="#FFFFFF", ec="#888888", fontsize=14, bold=True,
         text_color="#555555", lw=1.0)

# 箭头：Self-Attention → Add
draw_arrow(ax, SA_X + 0.42, SA_Y, add_x - 0.11 - 0.02, SA_Y,
           color=C_ARROW, lw=1.2)

# 输出 S'
SP_X = 6.85
SP_Y = 2.30
SP_W = 0.55
SP_H = 1.00

for i, (tc, tn) in enumerate(zip(TASK_COLORS, TASK_NAMES)):
    stripe_y = SP_Y + 0.30 - i * 0.30
    rect = plt.Rectangle(
        (SP_X - SP_W / 2, stripe_y - 0.12), SP_W, 0.24,
        fc=tc, ec="#333333", lw=0.8, alpha=0.85, zorder=4
    )
    ax.add_patch(rect)

ax.text(SP_X, SP_Y + 0.70, "$S' \\in \\mathbb{R}^{3 \\times 256}$",
        ha="center", va="center", fontsize=14, color="#333333", zorder=5)

# 箭头：Add → S'
draw_arrow(ax, add_x + 0.11, SA_Y, SP_X - SP_W / 2 - 0.03, SP_Y,
           color=C_ARROW, lw=1.2)

# 双向交互箭头（暗示任务间信息交换）
for i in range(3):
    for j in range(i + 1, 3):
        y_i = SP_Y + 0.30 - i * 0.30
        y_j = SP_Y + 0.30 - j * 0.30
        ax.annotate(
            "", xy=(SP_X + SP_W / 2 + 0.05, y_j),
            xytext=(SP_X + SP_W / 2 + 0.05, y_i),
            arrowprops=dict(
                arrowstyle="<->", color="#AAAAAA", lw=0.7,
                mutation_scale=8,
            ),
            zorder=3,
        )

ax.text(SP_X + SP_W / 2 + 0.20, SP_Y, "info\nexch.",
        ha="left", va="center", fontsize=14, color="#AAAAAA",
        fontstyle="italic", zorder=5)


# ════════════════════════════════════════════════════════════════════════════════
#  Step 3: FiLM Feature Modulation
# ════════════════════════════════════════════════════════════════════════════════

# 从 S' 的每个 s'_t 生成 gamma 和 beta
LINEAR_X = 8.30
FILM_YS = [3.50, 2.30, 1.10]  # 三个任务的 y 位置

for i, (fy, tc, tn) in enumerate(zip(FILM_YS, TASK_COLORS, TASK_NAMES)):
    # s'_t 小方块
    st_x = 7.90
    st_w, st_h = 0.18, 0.22
    rect = FancyBboxPatch(
        (st_x - st_w / 2, fy - st_h / 2), st_w, st_h,
        boxstyle=f"round,pad=0.01,rounding_size=0.03",
        linewidth=0.8, edgecolor=tc, facecolor=tc, zorder=4, alpha=0.85
    )
    ax.add_patch(rect)
    ax.text(st_x, fy, f"$s'_{{{tn}}}$",
            ha="center", va="center", fontsize=14, color="white",
            fontweight="bold", zorder=5)

    # Linear 层
    lin_x = 8.60
    draw_box(ax, lin_x, fy, 0.50, 0.32, "Linear",
             fc="#FFFFFF", ec=tc, fontsize=14, bold=True,
             text_color=tc, lw=1.0)

    # 箭头 s'_t → Linear
    draw_arrow(ax, st_x + st_w / 2, fy, lin_x - 0.25 - 0.02, fy,
               color=tc, lw=0.9)

    # gamma 和 beta 输出
    gb_x = 9.30
    # gamma
    draw_box(ax, gb_x, fy + 0.16, 0.28, 0.18, f"$\\gamma_{{{tn}}}$",
             fc=tc, ec=tc, fontsize=14, bold=True, lw=0.8)
    # beta
    draw_box(ax, gb_x, fy - 0.16, 0.28, 0.18, f"$\\beta_{{{tn}}}$",
             fc=tc, ec=tc, fontsize=14, bold=True, lw=0.8)

    # 箭头 Linear → gamma/beta（正交折线）
    ax.annotate("", xy=(gb_x - 0.14 - 0.02, fy + 0.16),
                xytext=(lin_x + 0.25, fy + 0.05),
                arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.7,
                                mutation_scale=8,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)
    ax.annotate("", xy=(gb_x - 0.14 - 0.02, fy - 0.16),
                xytext=(lin_x + 0.25, fy - 0.05),
                arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.7,
                                mutation_scale=8,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

    # FiLM 调制运算框
    film_x = 9.90
    draw_box(ax, film_x, fy, 0.40, 0.40, "FiLM",
             fc="#FFFFFF", ec=tc, fontsize=14, bold=True,
             text_color=tc, lw=1.2)

    # 箭头 gamma/beta → FiLM（正交折线）
    ax.annotate("", xy=(film_x - 0.20 - 0.02, fy + 0.05),
                xytext=(gb_x + 0.14, fy + 0.16),
                arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.7,
                                mutation_scale=8,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)
    ax.annotate("", xy=(film_x - 0.20 - 0.02, fy - 0.05),
                xytext=(gb_x + 0.14, fy - 0.16),
                arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.7,
                                mutation_scale=8,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

    # 输出特征 3D 长方体
    out_x = 10.55
    out_w, out_h = 0.35, 0.35
    draw_feature_map(ax, out_x, fy - out_h / 2, out_w, out_h, 2.5,
                     f"$F^{{({tn})}}$", fc=tc, alpha=0.65, fontsize=14,
                     label_below=True)

    # 箭头 FiLM → 输出
    draw_arrow(ax, film_x + 0.20, fy, out_x - 0.03, fy,
               color=tc, lw=1.0)

# 共享特征 F_l 从左侧进入 FiLM（用一条从 Step 1 区域延伸的箭头表示）
# 在 FiLM 区域左侧画一个 F_l 标签
fl_x = 9.90
fl_y = 0.75
ax.text(fl_x, fl_y, r"$F_l^{(t)} = F_l \odot (1+\gamma_t) + \beta_t$",
        ha="center", va="center", fontsize=14, color="#444444",
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC",
                  lw=0.6, alpha=0.9))

# 共享特征 F_l 输入标注（小箭头从上方进入每个 FiLM）
for fy, tc in zip(FILM_YS, TASK_COLORS):
    # 从左侧一个虚拟位置来
    fl_in_x = film_x - 0.02
    fl_in_y = fy + 0.28
    ax.annotate(
        "", xy=(film_x, fy + 0.20),
        xytext=(film_x, fy + 0.42),
        arrowprops=dict(
            arrowstyle="-|>", color=C_SHARED, lw=0.8,
            mutation_scale=8,
        ),
        zorder=3,
    )

# F_l 标签在 FiLM 框上方
ax.text(9.90, 4.20, "$F_l$ (shared feat.)",
        ha="center", va="center", fontsize=14, color=C_SHARED,
        fontweight="bold", zorder=5)
# 虚线从 F_l 标签向下连接到各 FiLM
ax.plot([9.90, 9.90], [4.05, 3.92], ls=(0, (3, 3)), color=C_SHARED,
        lw=0.8, zorder=3)

# 输出标签（右侧）
ax.text(11.40, 2.30, "Task-adapted\nFeatures",
        ha="center", va="center", fontsize=14, color="#444444",
        fontweight="bold", zorder=5)

# 连接 S' 到 Step 3 的 s'_t（正交折线）
for i, (fy, tc) in enumerate(zip(FILM_YS, TASK_COLORS)):
    sp_stripe_y = SP_Y + 0.30 - i * 0.30
    st_x = 7.90
    ax.annotate("", xy=(st_x - 0.09 - 0.02, fy),
                xytext=(SP_X + SP_W / 2 - 0.02, sp_stripe_y),
                arrowprops=dict(arrowstyle="-|>", color=tc, lw=0.9,
                                mutation_scale=10,
                                connectionstyle="angle,angleA=0,angleB=90"),
                zorder=5)

# ════════════════════════════════════════════════════════════════════════════════
#  底部标注
# ════════════════════════════════════════════════════════════════════════════════
ax.text(6.0, 0.15,
        "Additional parameters $\\approx$ 1.2M (~3% of total)",
        ha="center", va="center", fontsize=14, color="#777777",
        fontstyle="italic", zorder=5)

# ════════════════════════════════════════════════════════════════════════════════
#  图例
# ════════════════════════════════════════════════════════════════════════════════
legend_patches = [
    mpatches.Patch(facecolor=C_DET, edgecolor=C_DET, label="Detection"),
    mpatches.Patch(facecolor=C_SEG, edgecolor=C_SEG, label="Segmentation"),
    mpatches.Patch(facecolor=C_CLS, edgecolor=C_CLS, label="Classification"),
    mpatches.Patch(facecolor=C_SHARED, edgecolor=C_SHARED, label="Shared"),
]
ax.legend(
    handles=legend_patches,
    loc="upper right",
    fontsize=14,
    framealpha=0.85,
    edgecolor="#AAAAAA",
    handlelength=1.0,
    handleheight=0.8,
    borderpad=0.5,
    bbox_to_anchor=(0.99, 0.98),
)

# ════════════════════════════════════════════════════════════════════════════════
#  保存
# ════════════════════════════════════════════════════════════════════════════════
OUT_PATH = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_ctfim.png"
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"Saved -> {OUT_PATH}")
