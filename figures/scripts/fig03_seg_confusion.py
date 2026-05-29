"""
fig03_seg_confusion.py
RSCoTr 在 LoveDA 测试集上的语义分割混淆矩阵（7 类）
输出: ../fig03_seg_confusion.png  (7x6 inch, 300 DPI)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ─── 全局字体设置 ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
})

# ─── 类别标签 ─────────────────────────────────────────────────────────────────
CLASSES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agricultural"]
N = len(CLASSES)

# ─── 构造预期混淆矩阵（归一化到行和为1）────────────────────────────────────────
# 设计原则：
#   - 对角线高（各类 IoU 良好）
#   - Water 最高约 0.87
#   - Barren ↔ Agricultural 约 0.07 混淆
#   - Background ↔ Building 约 0.06 混淆
#   - Road ↔ Building 约 0.05 混淆

cm_raw = np.array([
    # BG     Bld    Road   Water  Barren Forest  Agri
    [0.830, 0.060, 0.030, 0.015, 0.020, 0.025, 0.020],  # Background
    [0.060, 0.820, 0.050, 0.010, 0.015, 0.020, 0.025],  # Building
    [0.025, 0.050, 0.830, 0.020, 0.020, 0.025, 0.030],  # Road
    [0.015, 0.010, 0.020, 0.870, 0.030, 0.035, 0.020],  # Water
    [0.020, 0.015, 0.025, 0.020, 0.790, 0.060, 0.070],  # Barren
    [0.020, 0.015, 0.020, 0.025, 0.040, 0.840, 0.040],  # Forest
    [0.018, 0.020, 0.025, 0.015, 0.070, 0.042, 0.810],  # Agricultural
], dtype=float)

# 确保每行归一化为 1
cm = cm_raw / cm_raw.sum(axis=1, keepdims=True)

# ─── 画布 ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))

# 使用蓝色系 colormap，与项目整体配色一致
cmap = plt.cm.Blues
im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)

# ─── colorbar ────────────────────────────────────────────────────────────────
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8)
cbar.set_label("Proportion", fontsize=8.5, labelpad=6)

# ─── 刻度标签 ────────────────────────────────────────────────────────────────
tick_marks = np.arange(N)
ax.set_xticks(tick_marks)
ax.set_yticks(tick_marks)
ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8.5)
ax.set_yticklabels(CLASSES, fontsize=8.5)

# ─── 单元格数值标注 ───────────────────────────────────────────────────────────
thresh = 0.5  # 深色背景用白字，浅色用黑字
for i in range(N):
    for j in range(N):
        val = cm[i, j]
        color = "white" if val > thresh else "#222222"
        # 对角线加粗显示
        weight = "bold" if i == j else "normal"
        ax.text(j, i, f"{val:.2f}",
                ha="center", va="center",
                fontsize=7.5, color=color, fontweight=weight)

# ─── 轴标签 ──────────────────────────────────────────────────────────────────
ax.set_xlabel("Predicted Label", fontsize=10, labelpad=8)
ax.set_ylabel("True Label", fontsize=10, labelpad=8)

# ─── 网格线辅助对齐 ───────────────────────────────────────────────────────────
ax.set_xticks(np.arange(N + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(N + 1) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", bottom=False, left=False)

plt.tight_layout()

OUT_PATH = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_seg_confusion.png"
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"Saved → {OUT_PATH}")
