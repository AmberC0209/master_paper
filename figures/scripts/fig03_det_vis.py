"""
fig03_det_vis.py
RSCoTr 目标检测定性结果示意图（2×2 子图）
场景：机场净空区 / 储油罐群 / 港口码头 / 人员密集区
GT 框：绿色实线；预测框：蓝色虚线
输出: ../fig03_det_vis.png  (10x8 inch, 300 DPI)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import numpy as np

# ─── 全局字体设置 ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
})

rng = np.random.default_rng(42)

# ─── 配色 ────────────────────────────────────────────────────────────────────
C_GT   = "#228833"   # 绿（GT）
C_PRED = "#4477AA"   # 蓝（预测）
C_BG   = "#2A3244"   # 深蓝灰（模拟夜间/高分遥感底色）

# ─── 场景定义 ─────────────────────────────────────────────────────────────────
# 每个场景包含：标题、对象类别列表、GT 框 (x,y,w,h)（归一化坐标 0-1）、
# 各 GT 框对应的预测偏移（dx, dy, dw, dh）
SCENES = [
    {
        "title": "(a) Airport / Clearance Zone",
        "bg_style": "airport",
        "objects": [
            # GT bbox (x, y, w, h) in axes coords [0,1]
            {"gt": (0.08, 0.15, 0.82, 0.12), "label": "Runway",    "color": "#CCCCCC"},
            {"gt": (0.10, 0.42, 0.35, 0.18), "label": "Apron",     "color": "#AAAAAA"},
            {"gt": (0.52, 0.42, 0.38, 0.18), "label": "Terminal",  "color": "#AAAAAA"},
            {"gt": (0.20, 0.68, 0.20, 0.14), "label": "Aircraft",  "color": "#DDDDDD"},
            {"gt": (0.55, 0.68, 0.18, 0.14), "label": "Aircraft",  "color": "#DDDDDD"},
        ],
    },
    {
        "title": "(b) Oil Storage Tanks",
        "bg_style": "tank",
        "objects": [
            {"gt": (0.10, 0.08, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.38, 0.08, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.66, 0.08, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.10, 0.38, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.38, 0.38, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.66, 0.38, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.24, 0.68, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
            {"gt": (0.52, 0.68, 0.22, 0.22), "label": "Tank", "color": "#BBCCDD"},
        ],
    },
    {
        "title": "(c) Harbor / Berth",
        "bg_style": "harbor",
        "objects": [
            {"gt": (0.05, 0.20, 0.55, 0.14), "label": "Vessel",  "color": "#DDDDCC"},
            {"gt": (0.05, 0.42, 0.45, 0.14), "label": "Vessel",  "color": "#DDDDCC"},
            {"gt": (0.05, 0.64, 0.50, 0.14), "label": "Vessel",  "color": "#DDDDCC"},
            {"gt": (0.65, 0.15, 0.28, 0.68), "label": "Wharf",   "color": "#AAAAAA"},
        ],
    },
    {
        "title": "(d) Dense Urban Area",
        "bg_style": "urban",
        "objects": [
            {"gt": (0.05, 0.05, 0.28, 0.28), "label": "Stadium",  "color": "#CC9966"},
            {"gt": (0.38, 0.05, 0.22, 0.18), "label": "Building", "color": "#AAAAAA"},
            {"gt": (0.65, 0.05, 0.28, 0.28), "label": "Building", "color": "#AAAAAA"},
            {"gt": (0.05, 0.40, 0.55, 0.22), "label": "Square",   "color": "#CCBBAA"},
            {"gt": (0.65, 0.40, 0.28, 0.18), "label": "Building", "color": "#AAAAAA"},
            {"gt": (0.05, 0.70, 0.28, 0.22), "label": "Building", "color": "#AAAAAA"},
            {"gt": (0.38, 0.68, 0.55, 0.24), "label": "Parking",  "color": "#777788"},
        ],
    },
]

# ─── 预测框偏移参数 ────────────────────────────────────────────────────────────
# 模拟小偏移（IoU ≈ 0.75~0.90）
def jitter_box(gt, scale=0.03):
    x, y, w, h = gt
    dx = rng.uniform(-scale, scale) * w
    dy = rng.uniform(-scale, scale) * h
    dw = rng.uniform(-scale * 0.5, scale * 0.5) * w
    dh = rng.uniform(-scale * 0.5, scale * 0.5) * h
    return (
        max(0.0, x + dx),
        max(0.0, y + dy),
        max(0.05, w + dw),
        max(0.05, h + dh),
    )

# ─── 辅助：绘制模拟背景 ───────────────────────────────────────────────────────
def draw_bg(ax, style, objects):
    """用简单几何形状模拟遥感图像底色及地物纹理."""
    ax.set_facecolor(C_BG)

    if style == "airport":
        # 大地块 + 跑道底色
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#3A4A3A", zorder=0))
        # 跑道（浅灰条带）
        ax.add_patch(Rectangle((0.07, 0.13), 0.84, 0.16, color="#888888", zorder=1))
        ax.add_patch(Rectangle((0.09, 0.40), 0.82, 0.24, color="#555566", zorder=1))

    elif style == "tank":
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#3A3A4A", zorder=0))
        # 罐区底色
        ax.add_patch(Rectangle((0.05, 0.03), 0.88, 0.92, color="#444455", zorder=1))
        for obj in objects:
            x, y, w, h = obj["gt"]
            # 圆形储罐底色
            circle = plt.Circle((x + w/2, y + h/2), min(w, h)/2 * 0.9,
                                 color="#334455", zorder=2)
            ax.add_patch(circle)

    elif style == "harbor":
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#253040", zorder=0))
        # 水面（深蓝）
        ax.add_patch(Rectangle((0.0, 0.12), 0.60, 0.78, color="#1A2A40", zorder=1))
        # 码头（灰）
        ax.add_patch(Rectangle((0.62, 0.10), 0.36, 0.80, color="#4A4A4A", zorder=1))

    elif style == "urban":
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#3A3830", zorder=0))
        # 道路网格
        for xr in [0.33, 0.62]:
            ax.add_patch(Rectangle((xr, 0), 0.04, 1, color="#555550", zorder=1))
        for yr in [0.35, 0.65]:
            ax.add_patch(Rectangle((0, yr), 1, 0.04, color="#555550", zorder=1))


def draw_label_tag(ax, x, y, text, color, fontsize=6.5):
    """在框左上角绘制小标签."""
    ax.text(x, y, text, fontsize=fontsize, color="white",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=color,
                      edgecolor="none", alpha=0.85),
            va="bottom", ha="left", zorder=10,
            transform=ax.transAxes)


# ─── 主绘图 ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.ravel()

for ax, scene in zip(axes, SCENES):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_bg(ax, scene["bg_style"], scene["objects"])

    for obj in scene["objects"]:
        gt = obj["gt"]
        pred = jitter_box(gt, scale=0.04)

        # 地物填充（半透明，模拟遥感地物色调）
        ax.add_patch(Rectangle(
            (gt[0], gt[1]), gt[2], gt[3],
            facecolor=obj["color"], alpha=0.25, zorder=3,
            transform=ax.transAxes
        ))

        # GT 框（绿色实线）
        ax.add_patch(Rectangle(
            (gt[0], gt[1]), gt[2], gt[3],
            linewidth=1.4, edgecolor=C_GT, facecolor="none", zorder=5,
            transform=ax.transAxes
        ))

        # 预测框（蓝色虚线）
        ax.add_patch(Rectangle(
            (pred[0], pred[1]), pred[2], pred[3],
            linewidth=1.4, edgecolor=C_PRED, facecolor="none",
            linestyle="--", zorder=6,
            transform=ax.transAxes
        ))

        # 类别标签（GT 框左上角）
        ax.text(gt[0] + 0.01, gt[1] + gt[3] - 0.01,
                obj["label"],
                fontsize=6.0, color="white", fontweight="bold",
                va="top", ha="left", zorder=8,
                bbox=dict(boxstyle="round,pad=0.12",
                          facecolor=C_GT, edgecolor="none", alpha=0.80),
                transform=ax.transAxes)

    ax.set_title(scene["title"], fontsize=9.5, fontweight="bold",
                 color="#222222", pad=5)

# ─── 图例（放在 figure 底部） ─────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(facecolor="none", edgecolor=C_GT,
                   linewidth=1.5, label="Ground Truth"),
    mpatches.Patch(facecolor="none", edgecolor=C_PRED,
                   linewidth=1.5, linestyle="--", label="Prediction"),
]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=2,
    fontsize=9,
    framealpha=0.90,
    edgecolor="#AAAAAA",
    bbox_to_anchor=(0.5, 0.01),
)

plt.tight_layout(rect=[0, 0.05, 1, 1])

OUT_PATH = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_det_vis.png"
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"Saved → {OUT_PATH}")
