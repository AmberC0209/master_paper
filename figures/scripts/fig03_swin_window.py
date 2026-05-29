"""
fig03_swin_window.py
Swin Transformer 窗口注意力机制示意图（W-MSA 与 SW-MSA）
输出: ../fig03_swin_window.png  (8x4 inch, 300 DPI)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np

# ─── 全局字体设置 ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ─── 配色：4 个窗口的淡色填充 ──────────────────────────────────────────────────
WINDOW_COLORS = [
    "#C6DBEF",  # 淡蓝
    "#FDD0A2",  # 淡橙
    "#C7E9C0",  # 淡绿
    "#DADAEB",  # 淡紫
]

GRID_COLOR = "#666666"
BORDER_COLOR = "#2C5F8A"
SHIFT_BORDER = "#C44E52"
ARROW_COLOR = "#666666"

# ─── 画布 ────────────────────────────────────────────────────────────────────────
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 7))

# 单元格大小
cell = 1.0
grid_n = 8    # 8x8 grid
win_n = 4     # 4x4 window
shift = 2     # M/2 = 2


def draw_grid(ax, x0, y0, n, cell_size):
    """绘制 n x n 网格线"""
    for i in range(n + 1):
        lw = 0.3
        ax.plot([x0, x0 + n * cell_size], [y0 + i * cell_size, y0 + i * cell_size],
                color=GRID_COLOR, linewidth=lw, zorder=2)
        ax.plot([x0 + i * cell_size, x0 + i * cell_size], [y0, y0 + n * cell_size],
                color=GRID_COLOR, linewidth=lw, zorder=2)


def fill_window(ax, x0, y0, w, h, color, cell_size):
    """用颜色填充一个窗口区域"""
    rect = mpatches.Rectangle((x0, y0), w * cell_size, h * cell_size,
                               facecolor=color, edgecolor="none", alpha=0.6, zorder=1)
    ax.add_patch(rect)


def draw_window_border(ax, x0, y0, w, h, cell_size, color=BORDER_COLOR,
                       linestyle="-", linewidth=2.0):
    """绘制窗口边框"""
    rect = mpatches.Rectangle((x0, y0), w * cell_size, h * cell_size,
                               facecolor="none", edgecolor=color,
                               linestyle=linestyle, linewidth=linewidth, zorder=3)
    ax.add_patch(rect)


# ═══════════════════════════════════════════════════════════════════════════════
# 左半部分：W-MSA
# ═══════════════════════════════════════════════════════════════════════════════
ax = ax_left
ax.set_xlim(-0.8, 9.5)
ax.set_ylim(-1.5, 10)
ax.set_aspect("equal")
ax.axis("off")

origin_x, origin_y = 0.5, 0.5

# 填充 4 个窗口 (2x2 布局，每个 4x4)
# 窗口布局：
# [2] [3]   (上行)
# [0] [1]   (下行)
window_positions = [
    (0, 0),  # 左下
    (4, 0),  # 右下
    (0, 4),  # 左上
    (4, 4),  # 右上
]

for idx, (wx, wy) in enumerate(window_positions):
    fill_window(ax, origin_x + wx * cell, origin_y + wy * cell,
                win_n, win_n, WINDOW_COLORS[idx], cell)
    draw_window_border(ax, origin_x + wx * cell, origin_y + wy * cell,
                       win_n, win_n, cell, color=BORDER_COLOR, linewidth=2.0)

# 绘制网格
draw_grid(ax, origin_x, origin_y, grid_n, cell)

# 在每个窗口中心标注 "Self-Attn"
for idx, (wx, wy) in enumerate(window_positions):
    cx = origin_x + (wx + win_n / 2) * cell
    cy = origin_y + (wy + win_n / 2) * cell
    ax.text(cx, cy, f"Window {idx+1}", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#333333", zorder=5)

# 标题
ax.text(origin_x + grid_n * cell / 2, origin_y + grid_n * cell + 0.6,
        "W-MSA", ha="center", va="bottom", fontsize=16, fontweight="bold",
        color=BORDER_COLOR)

# 标注 M=4
ax.annotate("", xy=(origin_x + 4 * cell, origin_y - 0.3),
            xytext=(origin_x, origin_y - 0.3),
            arrowprops=dict(arrowstyle="<->", color=ARROW_COLOR, lw=1.5))
ax.text(origin_x + 2 * cell, origin_y - 0.6, "$M=4$",
        ha="center", va="top", fontsize=14, color=ARROW_COLOR)

# 复杂度标注
ax.text(origin_x + grid_n * cell / 2, -1.0,
        r"$\Omega(\mathrm{W\text{-}MSA}) = 4hwM^2C$",
        ha="center", va="top", fontsize=14, color="#333333",
        style="italic")


# ═══════════════════════════════════════════════════════════════════════════════
# 右半部分：SW-MSA
# ═══════════════════════════════════════════════════════════════════════════════
ax = ax_right
ax.set_xlim(-0.8, 9.5)
ax.set_ylim(-1.5, 10)
ax.set_aspect("equal")
ax.axis("off")

origin_x, origin_y = 0.5, 0.5

# SW-MSA: 窗口沿 (M/2, M/2) = (2,2) 偏移
# 偏移后的窗口划分产生 9 个区域（但通过 cyclic shift 可归并为 4 个窗口）
# 这里展示偏移后的效果

# 先绘制原始窗口边界（虚线），表示偏移前
for wx, wy in window_positions:
    draw_window_border(ax, origin_x + wx * cell, origin_y + wy * cell,
                       win_n, win_n, cell, color="#999999",
                       linestyle="--", linewidth=1.2)

# 偏移后的窗口位置：偏移 (2,2)
# 新窗口中心在 (2,2), (6,2), (2,6), (6,6)
# 由于 cyclic shift，边界处 wrap around
shifted_windows = [
    # (x_start, y_start, width, height, color_idx)
    # 中心大窗口
    (2, 2, 4, 4, 0),
    # 右侧
    (6, 2, 2, 4, 1),
    (0, 2, 2, 4, 1),
    # 上方
    (2, 6, 4, 2, 2),
    (2, 0, 4, 2, 2),
    # 四角
    (6, 6, 2, 2, 3),
    (0, 6, 2, 2, 3),
    (6, 0, 2, 2, 3),
    (0, 0, 2, 2, 3),
]

for (wx, wy, w, h, ci) in shifted_windows:
    fill_window(ax, origin_x + wx * cell, origin_y + wy * cell,
                w, h, WINDOW_COLORS[ci], cell)

# 绘制偏移后的窗口实线边框（主要的新分区线）
# 偏移后分界线在 x=2, x=6 和 y=2, y=6
for pos in [2, 6]:
    ax.plot([origin_x + pos * cell, origin_x + pos * cell],
            [origin_y, origin_y + grid_n * cell],
            color=SHIFT_BORDER, linewidth=2.0, zorder=3)
    ax.plot([origin_x, origin_x + grid_n * cell],
            [origin_y + pos * cell, origin_y + pos * cell],
            color=SHIFT_BORDER, linewidth=2.0, zorder=3)

# 外边框
draw_window_border(ax, origin_x, origin_y, grid_n, grid_n, cell,
                   color=SHIFT_BORDER, linewidth=2.0)

# 绘制网格
draw_grid(ax, origin_x, origin_y, grid_n, cell)

# 标注区域：在中心大窗口标注
ax.text(origin_x + 4 * cell, origin_y + 4 * cell,
        "Window 1\n(shifted)", ha="center", va="center",
        fontsize=14, fontweight="bold", color="#333333", zorder=5)

# 标注 wrap-around 区域
# 右侧两个小块用花括号连接表示合并
ax.text(origin_x + 7 * cell, origin_y + 4 * cell,
        "W2", ha="center", va="center", fontsize=14, color="#333333",
        fontweight="bold", zorder=5)
ax.text(origin_x + 1 * cell, origin_y + 4 * cell,
        "W2'", ha="center", va="center", fontsize=14, color="#333333",
        fontweight="bold", zorder=5)

ax.text(origin_x + 4 * cell, origin_y + 7 * cell,
        "W3", ha="center", va="center", fontsize=14, color="#333333",
        fontweight="bold", zorder=5)
ax.text(origin_x + 4 * cell, origin_y + 1 * cell,
        "W3'", ha="center", va="center", fontsize=14, color="#333333",
        fontweight="bold", zorder=5)

# 四角标注
for (cx, cy) in [(7, 7), (1, 7), (7, 1), (1, 1)]:
    ax.text(origin_x + cx * cell, origin_y + cy * cell,
            "W4", ha="center", va="center", fontsize=14, color="#333333",
            fontweight="bold", zorder=5)

# 标题
ax.text(origin_x + grid_n * cell / 2, origin_y + grid_n * cell + 0.6,
        "SW-MSA", ha="center", va="bottom", fontsize=16, fontweight="bold",
        color=SHIFT_BORDER)

# 标注偏移量 M/2
ax.annotate("", xy=(origin_x + 2 * cell, origin_y - 0.3),
            xytext=(origin_x, origin_y - 0.3),
            arrowprops=dict(arrowstyle="<->", color=ARROW_COLOR, lw=1.5))
ax.text(origin_x + 1 * cell, origin_y - 0.6, r"$\lfloor M/2 \rfloor$",
        ha="center", va="top", fontsize=14, color=ARROW_COLOR)

# 复杂度标注
ax.text(origin_x + grid_n * cell / 2, -1.0,
        r"$\Omega(\mathrm{SW\text{-}MSA}) = 4hwM^2C$",
        ha="center", va="top", fontsize=14, color="#333333",
        style="italic")


# ═══════════════════════════════════════════════════════════════════════════════
# 中间箭头：连接左右两部分
# ═══════════════════════════════════════════════════════════════════════════════
# 使用 fig 坐标绘制跨 subplot 的箭头
arrow = fig.add_artist(
    FancyArrowPatch(
        posA=(0.48, 0.55), posB=(0.52, 0.55),
        arrowstyle="->,head_width=4,head_length=4",
        color=ARROW_COLOR, linewidth=1.8,
        transform=fig.transFigure,
        zorder=10,
    )
)

fig.text(0.50, 0.60, "Cyclic Shift\n$(\\lfloor M/2 \\rfloor, \\lfloor M/2 \\rfloor)$",
         ha="center", va="bottom", fontsize=14, color=ARROW_COLOR,
         transform=fig.transFigure)

# ─── 图例 ────────────────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(facecolor=WINDOW_COLORS[i], edgecolor="#999999",
                   label=f"Window {i+1}")
    for i in range(4)
]
legend_patches.append(
    mpatches.Patch(facecolor="none", edgecolor="#999999",
                   linestyle="--", label="Original boundary")
)
legend_patches.append(
    mpatches.Patch(facecolor="none", edgecolor=SHIFT_BORDER,
                   linewidth=1.5, label="Shifted boundary")
)

fig.legend(handles=legend_patches, loc="lower center", ncol=6,
           fontsize=14, frameon=True, fancybox=True,
           edgecolor="#CCCCCC", bbox_to_anchor=(0.5, -0.02))

# ─── 保存 ────────────────────────────────────────────────────────────────────
plt.tight_layout(rect=[0, 0.06, 1, 1])
out_path = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_swin_window.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.close()
print(f"OK: {out_path}")
