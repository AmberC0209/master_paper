"""
fig02_sampling.py
生成两张数据筛选堆叠柱状图：
  1. fig02_sampling_overview.png  — 各源数据集筛选概览（垂直堆叠柱）
  2. fig02_aid_selection.png      — AID各类别原始样本量与筛选情况（水平堆叠柱）
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------- 全局字体设置 ----------
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": ["PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/"

# =====================================================================
# 图表1：各源数据集筛选概览堆叠柱状图
# =====================================================================

sources     = ["AID", "DOTA", "RSOD", "LoveDA"]
x_labels    = ["AID\n(场景分类)", "DOTA\n(目标检测)", "RSOD\n(目标检测)", "LoveDA\n(语义分割)"]
pos_samples = [933,  1824, 976,  899 ]
neg_samples = [1067, 982,  0,    1623]
unselected  = [8000, 0,    0,    3465]

COLOR_POS  = "#E74C3C"
COLOR_NEG  = "#3498DB"
COLOR_GRAY = "#BDC3C7"

fig1, ax1 = plt.subplots(figsize=(16.0, 11.2), facecolor="white")
ax1.set_facecolor("white")

x = np.arange(len(sources))
width = 0.5

bars_pos  = ax1.bar(x, pos_samples, width, color=COLOR_POS,  label="筛选正样本",      zorder=3)
bars_neg  = ax1.bar(x, neg_samples, width, bottom=pos_samples, color=COLOR_NEG,  label="筛选负样本",      zorder=3)
bars_gray = ax1.bar(x, unselected,  width,
                    bottom=[p + n for p, n in zip(pos_samples, neg_samples)],
                    color=COLOR_GRAY, label="原始数据集（未入库）", zorder=3)

# 数值标注（层中心，数值 < 100 不标）
def annotate_bar_center(ax, bar_container, bottoms, color="white", threshold=100):
    for bar, bottom in zip(bar_container, bottoms):
        h = bar.get_height()
        if h < threshold:
            continue
        y_center = bottom + h / 2
        ax.text(bar.get_x() + bar.get_width() / 2, y_center,
                f"{int(h):,}", ha="center", va="center",
                fontsize=14, color=color, fontweight="bold", zorder=5)

annotate_bar_center(ax1, bars_pos,  [0] * len(sources))
annotate_bar_center(ax1, bars_neg,  pos_samples)
annotate_bar_center(ax1, bars_gray,
                    [p + n for p, n in zip(pos_samples, neg_samples)],
                    color="#555555")

# 轴设置
ax1.set_xticks(x)
ax1.set_xticklabels(x_labels, fontsize=14)
ax1.set_ylabel("样本数量（张）", fontsize=14)
ax1.set_title("各源数据集原始规模与筛选入库情况", fontsize=14, fontweight="bold", pad=14)
ax1.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC", zorder=0)
ax1.set_axisbelow(True)
ax1.spines[["top", "right"]].set_visible(False)

# 图例
ax1.legend(loc="upper left", fontsize=14, framealpha=0.9, edgecolor='#cccccc')

# 右上角标注：各源总入库量
totals = {"AID": 2000, "DOTA": 2806, "RSOD": 976, "LoveDA": 2522}
annotation_lines = ["各源总入库量："] + [f"  {k}: {v:,} 张" for k, v in totals.items()]
annotation_text = "\n".join(annotation_lines)
ax1.text(0.99, 0.97, annotation_text,
         transform=ax1.transAxes,
         ha="right", va="top",
         fontsize=14,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                   edgecolor="#AAAAAA", alpha=0.85),
         zorder=6)

plt.tight_layout()
out1 = OUT_DIR + "fig02_sampling_overview.png"
fig1.savefig(out1, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig1)
print(f"已保存：{out1}")


# =====================================================================
# 图表2：AID各类别原始样本量与筛选情况（水平堆叠柱）
# =====================================================================

# 正样本类别（14个）：原始量 + 按比例筛选量（约20%）
pos_data = {
    "Airport":          (360, 72),
    "Bridge":           (360, 72),
    "Center":           (260, 52),
    "Commercial":       (350, 70),
    "DenseResidential": (410, 82),
    "Industrial":       (390, 78),
    "Playground":       (370, 74),
    "Port":             (380, 76),
    "RailwayStation":   (260, 52),
    "School":           (300, 60),
    "Square":           (330, 66),
    "Stadium":          (290, 58),
    "StorageTanks":     (360, 72),
    "Viaduct":          (420, 84),
}

# 负样本类别（16个）：原始量 + 按比例筛选量
neg_data = {
    "BareLand":           (310, 62),
    "BaseballField":      (220, 44),
    "Beach":              (400, 80),
    "Church":             (240, 48),
    "Desert":             (300, 60),
    "Farmland":           (370, 74),
    "Forest":             (250, 50),
    "Meadow":             (280, 56),
    "MediumResidential":  (290, 58),
    "Mountain":           (340, 68),
    "Park":               (350, 70),
    "Parking":            (390, 78),
    "Pond":               (420, 84),
    "Resort":             (290, 58),
    "River":              (410, 82),
    "SparseResidential":  (300, 60),
}

COLOR_POS_SEL   = "#E74C3C"
COLOR_POS_UNSEL = "#FADBD8"
COLOR_NEG_SEL   = "#3498DB"
COLOR_NEG_UNSEL = "#D6EAF8"

neg_names  = list(neg_data.keys())
neg_totals = [v[0] for v in neg_data.values()]
neg_sels   = [v[1] for v in neg_data.values()]
pos_names  = list(pos_data.keys())
pos_totals = [v[0] for v in pos_data.values()]
pos_sels   = [v[1] for v in pos_data.values()]

all_names  = neg_names  + pos_names
all_totals = neg_totals + pos_totals
all_sels   = neg_sels   + pos_sels
is_pos     = [False] * len(neg_names) + [True] * len(pos_names)

n = len(all_names)
y = np.arange(n)
height = 0.6

fig2, ax2 = plt.subplots(figsize=(19.2, 16.0), facecolor="white")
ax2.set_facecolor("white")

for i, (name, total, sel, flag) in enumerate(zip(all_names, all_totals, all_sels, is_pos)):
    unsel = total - sel
    if flag:
        ax2.barh(i, sel,   height, color=COLOR_POS_SEL,   zorder=3)
        ax2.barh(i, unsel, height, left=sel, color=COLOR_POS_UNSEL, zorder=3)
    else:
        ax2.barh(i, sel,   height, color=COLOR_NEG_SEL,   zorder=3)
        ax2.barh(i, unsel, height, left=sel, color=COLOR_NEG_UNSEL, zorder=3)
    # 右侧标注原始样本量
    ax2.text(total + 8, i, f"{total}", va="center", ha="left",
             fontsize=14, color="#444444")

# Y 轴标签
ax2.set_yticks(y)
ax2.set_yticklabels(all_names, fontsize=14)
ax2.set_xlabel("样本数量（张）", fontsize=14)
ax2.set_title("AID各场景类别原始样本量与筛选入库情况", fontsize=14,
              fontweight="bold", pad=14)
ax2.xaxis.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC", zorder=0)
ax2.set_axisbelow(True)
ax2.spines[["top", "right"]].set_visible(False)

# 正/负样本分区虚线（在正负样本边界处）
boundary_y = len(neg_names) - 0.5
ax2.axhline(y=boundary_y, color="#888888", linestyle="--", linewidth=1.2, zorder=4)

# 区域标注
ax2.text(ax2.get_xlim()[1] if ax2.get_xlim()[1] > 0 else 450,
         boundary_y + 0.3, "含风险要素（正类）",
         ha="right", va="bottom", fontsize=14, color=COLOR_POS_SEL, style="italic")
ax2.text(ax2.get_xlim()[1] if ax2.get_xlim()[1] > 0 else 450,
         boundary_y - 0.3, "不含风险要素（负类）",
         ha="right", va="top",    fontsize=14, color=COLOR_NEG_SEL, style="italic")

# 图例
legend_patches = [
    mpatches.Patch(color=COLOR_POS_SEL,   label="正样本类别（已入库）"),
    mpatches.Patch(color=COLOR_POS_UNSEL, label="正样本类别（未入库）"),
    mpatches.Patch(color=COLOR_NEG_SEL,   label="负样本类别（已入库）"),
    mpatches.Patch(color=COLOR_NEG_UNSEL, label="负样本类别（未入库）"),
]
ax2.legend(handles=legend_patches, loc="lower right", fontsize=14, framealpha=0.9, edgecolor='#cccccc')

# 给 x 轴留右侧空间显示数值标注
ax2.set_xlim(0, max(all_totals) + 60)

plt.tight_layout()
out2 = OUT_DIR + "fig02_aid_selection.png"
fig2.savefig(out2, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"已保存：{out2}")
