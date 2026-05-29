"""
fig03_deform_attn.py
Multi-Scale Deformable Attention 机制示意图（学术论文用）
输出: figures/fig03_deform_attn.png  (10x5 inch, 300 DPI)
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
})

# ─── 画布 ────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 9))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")

# ─── 配色 ─────────────────────────────────────────────────────────────────────
C_BLUE     = "#4477AA"
C_FILL     = "#E8F4FD"
C_EDGE     = "#2C5F8A"
C_RED      = "#CC3333"
C_ORANGE   = "#DD8452"
C_GREEN    = "#228833"
C_ARROW    = "#666666"
C_LIGHT    = "#F5F8FC"
C_FEAT     = ["#BBDDEE", "#99CCDD", "#77BBCC", "#55AABB"]  # 4 级特征图渐变

RADIUS = 0.06
EDGE_LW = 1.2


def draw_box(ax, x, y, w, h, label, fc="#FFFFFF", ec="#333333",
             fontsize=14, bold=False, lw=EDGE_LW, sublabel=None,
             text_color=None):
    """绘制带圆角的矩形框及标签."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={RADIUS}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    tc = text_color if text_color else ("#FFFFFF" if fc in (C_BLUE, C_EDGE) else "#222222")
    if sublabel:
        ax.text(x, y + h * 0.15, label, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, color=tc, zorder=6)
        ax.text(x, y - h * 0.20, sublabel, ha="center", va="center",
                fontsize=fontsize - 1.5, color=tc, style="italic", zorder=6,
                alpha=0.8)
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, color=tc, zorder=6)
    return box


def arrow(ax, x0, y0, x1, y1, color=C_ARROW, lw=1.5, style="-|>"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=12),
        zorder=5,
    )


def draw_3d_block(ax, cx, cy, w, h, depth_x=0.12, depth_y=0.10,
                  fc="#BBDDEE", ec=C_EDGE, lw=1.0):
    """绘制 3D 立体长方体表示特征图."""
    # 正面
    front = plt.Rectangle((cx - w/2, cy - h/2), w, h,
                           facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(front)
    # 顶面
    top_x = [cx - w/2, cx - w/2 + depth_x, cx + w/2 + depth_x, cx + w/2]
    top_y = [cy + h/2, cy + h/2 + depth_y, cy + h/2 + depth_y, cy + h/2]
    ax.fill(top_x, top_y, facecolor=fc, edgecolor=ec, lw=lw, zorder=3,
            alpha=0.85)
    # 右侧面
    right_x = [cx + w/2, cx + w/2 + depth_x, cx + w/2 + depth_x, cx + w/2]
    right_y = [cy + h/2, cy + h/2 + depth_y, cy - h/2 + depth_y, cy - h/2]
    ax.fill(right_x, right_y, facecolor=fc, edgecolor=ec, lw=lw, zorder=3,
            alpha=0.7)


# ════════════════════════════════════════════════════════════════════════════════
# 区域标题
# ════════════════════════════════════════════════════════════════════════════════
ax.text(1.55, 4.70, "Multi-Scale Feature Maps",
        ha="center", va="center", fontsize=14, fontweight="bold",
        color=C_EDGE, zorder=6)

ax.text(5.0, 4.70, "Deformable Sampling",
        ha="center", va="center", fontsize=14, fontweight="bold",
        color=C_EDGE, zorder=6)

ax.text(8.5, 4.70, "Aggregation",
        ha="center", va="center", fontsize=14, fontweight="bold",
        color=C_EDGE, zorder=6)

# ════════════════════════════════════════════════════════════════════════════════
# 1. 左侧：多尺度特征图金字塔（3D 立体长方体，大小递减）
# ════════════════════════════════════════════════════════════════════════════════
feat_cx = 1.55
feat_ys = [4.05, 3.15, 2.35, 1.65]     # Level 1~4 的 y 中心
feat_ws = [1.80, 1.40, 1.05, 0.75]     # 宽度递减
feat_hs = [0.40, 0.32, 0.26, 0.20]     # 高度递减
feat_dims = [
    r"$256\times\frac{H}{4}\times\frac{W}{4}$",
    r"$256\times\frac{H}{8}\times\frac{W}{8}$",
    r"$256\times\frac{H}{16}\times\frac{W}{16}$",
    r"$256\times\frac{H}{32}\times\frac{W}{32}$",
]
feat_levels = ["Level 1", "Level 2", "Level 3", "Level 4"]

for i, (fy, fw, fh, fd, fl) in enumerate(zip(
        feat_ys, feat_ws, feat_hs, feat_dims, feat_levels)):
    draw_3d_block(ax, feat_cx, fy, fw, fh, depth_x=0.10, depth_y=0.08,
                  fc=C_FEAT[i], ec=C_EDGE)
    # Level 标注（左侧）
    ax.text(feat_cx - fw/2 - 0.15, fy, fl,
            ha="right", va="center", fontsize=14, color=C_EDGE,
            fontweight="bold", zorder=4)
    # 维度标注（右侧）
    ax.text(feat_cx + fw/2 + 0.28, fy, fd,
            ha="left", va="center", fontsize=14, color="#444444", zorder=4)


# ════════════════════════════════════════════════════════════════════════════════
# 2. 中间：采样过程 — 在每级特征图上画参考点 + 偏移采样点
# ════════════════════════════════════════════════════════════════════════════════

# 采样可视化区域（放大展示）
sample_cx = 5.0
sample_ys_vis = [4.05, 3.15, 2.35, 1.65]  # 与特征图对齐

# 每级的参考点位置
ref_xs = [sample_cx - 0.15, sample_cx + 0.10, sample_cx - 0.05, sample_cx + 0.15]

# K=4 个采样点偏移（相对参考点）
offsets = [
    [(-0.35, 0.12), (0.30, 0.15), (-0.25, -0.10), (0.40, -0.08)],
    [(-0.30, 0.10), (0.25, 0.12), (-0.20, -0.12), (0.35, -0.06)],
    [(-0.28, 0.08), (0.32, 0.10), (-0.18, -0.10), (0.30, -0.12)],
    [(-0.25, 0.06), (0.28, 0.08), (-0.22, -0.08), (0.25, -0.10)],
]

# 注意力权重标注
attn_weights = [
    [r"$A_{1}$", r"$A_{2}$", r"$A_{3}$", r"$A_{4}$"],
    [r"$A_{5}$", r"$A_{6}$", r"$A_{7}$", r"$A_{8}$"],
    [r"$A_{9}$", r"$A_{10}$", r"$A_{11}$", r"$A_{12}$"],
    [r"$A_{13}$", r"$A_{14}$", r"$A_{15}$", r"$A_{16}$"],
]

# 绘制采样区域背景框
for i, fy in enumerate(sample_ys_vis):
    # 浅色背景表示"特征图平面"
    bg = FancyBboxPatch(
        (sample_cx - 0.75, fy - 0.22), 1.5, 0.44,
        boxstyle=f"round,pad=0.01,rounding_size=0.04",
        linewidth=0.8, edgecolor="#AABBCC", facecolor=C_LIGHT,
        zorder=2, alpha=0.6, linestyle="--"
    )
    ax.add_patch(bg)

    rx = ref_xs[i]

    # 参考点（红色实心圆）
    ax.plot(rx, fy, 'o', color=C_RED, markersize=7, zorder=6,
            markeredgecolor="white", markeredgewidth=0.8)

    # K=4 个采样点
    for j, (dx, dy) in enumerate(offsets[i]):
        sx, sy = rx + dx, fy + dy
        # 虚线连接
        ax.plot([rx, sx], [fy, sy], '--', color=C_BLUE, lw=0.8,
                zorder=4, alpha=0.7)
        # 蓝色小叉
        ax.plot(sx, sy, 'x', color=C_BLUE, markersize=6, markeredgewidth=1.5,
                zorder=6)
        # 注意力权重标注（仅在第 1、3 级标注以避免拥挤）
        if i in (0, 2):
            ax.text(sx + 0.04, sy + 0.06, attn_weights[i][j],
                    ha="left", va="bottom", fontsize=14, color=C_BLUE,
                    zorder=6, alpha=0.85)

# 连接线：特征图 → 采样区
for i, fy in enumerate(feat_ys):
    fw = feat_ws[i]
    arrow(ax, feat_cx + fw/2 + 0.18, fy,
          sample_cx - 0.75 - 0.02, fy,
          color="#88AABB", lw=1.0, style="-|>")

# 标注 "Learnable Offsets"
ax.annotate(
    r"Learnable Offsets $\Delta\mathbf{p}$",
    xy=(sample_cx + 0.25, sample_ys_vis[0] + 0.15),
    xytext=(sample_cx + 0.85, sample_ys_vis[0] + 0.35),
    fontsize=14, color=C_BLUE, fontweight="bold",
    arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.0,
                    mutation_scale=10),
    zorder=6,
)

# 参考点图例
ax.plot([], [], 'o', color=C_RED, markersize=6, label="Reference point",
        markeredgecolor="white", markeredgewidth=0.8)
ax.plot([], [], 'x', color=C_BLUE, markersize=6, markeredgewidth=1.5,
        label="Sampled point (K=4)")

# ════════════════════════════════════════════════════════════════════════════════
# 3. 右侧：加权聚合
# ════════════════════════════════════════════════════════════════════════════════

# 汇聚箭头：从每级采样区 → Weighted Sum 框
agg_x = 7.6
agg_y = 2.85
agg_w = 1.10
agg_h = 1.00

# Weighted Sum 框
draw_box(ax, agg_x, agg_y, agg_w, agg_h,
         "Weighted\nSum", fc=C_ORANGE, ec="#B06830",
         fontsize=14, bold=True, text_color="white")

# 汇聚箭头
for i, fy in enumerate(sample_ys_vis):
    arrow(ax, sample_cx + 0.75 + 0.02, fy,
          agg_x - agg_w/2 - 0.02, agg_y + (fy - agg_y) * 0.3,
          color="#88AABB", lw=1.0)

# 求和符号标注
ax.text(agg_x, agg_y - agg_h/2 - 0.18,
        r"$\sum_{l=1}^{L}\sum_{k=1}^{K} A_{mlqk} \cdot \mathbf{x}^l(\mathbf{p}_q + \Delta\mathbf{p}_{mlqk})$",
        ha="center", va="top", fontsize=14, color="#444444", zorder=4)

# 输出特征向量
out_x = 9.15
out_y = agg_y
out_w = 1.10
out_h = 0.65

arrow(ax, agg_x + agg_w/2, agg_y, out_x - out_w/2 - 0.02, out_y,
      color=C_ORANGE, lw=1.4)

draw_box(ax, out_x, out_y, out_w, out_h,
         "Output", fc=C_FILL, ec=C_EDGE, fontsize=14, bold=True,
         sublabel=r"$M$ heads $\times$ 256 dim")

# ════════════════════════════════════════════════════════════════════════════════
# 4. 底部复杂度标注
# ════════════════════════════════════════════════════════════════════════════════
ax.text(5.0, 0.35,
        r"Computational Complexity:  $\mathcal{O}(M \cdot L \cdot K)$"
        r"  — independent of spatial size $H \times W$",
        ha="center", va="center", fontsize=14, color="#555555",
        style="italic", zorder=4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F8F8",
                  edgecolor="#CCCCCC", lw=0.8))

# ════════════════════════════════════════════════════════════════════════════════
# 5. 图例
# ════════════════════════════════════════════════════════════════════════════════
legend = ax.legend(
    loc="lower left", fontsize=14,
    framealpha=0.85, edgecolor="#AAAAAA",
    handlelength=1.5, handleheight=1.0, borderpad=0.5,
)

# ════════════════════════════════════════════════════════════════════════════════
# 6. 保存
# ════════════════════════════════════════════════════════════════════════════════
OUT_PATH = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_deform_attn.png"
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"Saved → {OUT_PATH}")
