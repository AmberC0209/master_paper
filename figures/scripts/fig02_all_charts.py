"""第二章所有图表统一生成脚本"""
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os

# ============ 全局样式 ============
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': ['Times New Roman', 'SimHei', 'STHeiti'],
    'font.size': 14,
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#CCB974']
OUT = 'figures/'

# ============ 1. AID 类别分布 (水平条形图) ============
aid_classes = [
    'Airport', 'BareLand', 'BaseballField', 'Beach', 'Bridge',
    'Center', 'Church', 'Commercial', 'DenseResidential', 'Desert',
    'Farmland', 'Forest', 'Industrial', 'Meadow', 'MediumResidential',
    'Mountain', 'Park', 'Parking', 'Playground', 'Pond',
    'Port', 'RailwayStation', 'Resort', 'River', 'School',
    'SparseResidential', 'Square', 'Stadium', 'StorageTanks', 'Viaduct'
]
aid_counts = [
    360, 310, 220, 400, 360,
    260, 240, 350, 410, 300,
    370, 250, 390, 280, 290,
    340, 350, 390, 370, 420,
    380, 260, 290, 410, 300,
    300, 330, 290, 360, 420
]

fig, ax = plt.subplots(figsize=(11.2, 11.2))
y = np.arange(len(aid_classes))
bars = ax.barh(y, aid_counts, height=0.7, color=COLORS[0], alpha=0.85, edgecolor='white', linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels(aid_classes, fontsize=14)
ax.set_xlabel('Number of Images', fontsize=14)
ax.invert_yaxis()
for i, v in enumerate(aid_counts):
    ax.text(v + 5, i, str(v), va='center', fontsize=14, color='#333333')
ax.set_xlim(0, max(aid_counts) * 1.15)
plt.tight_layout()
plt.savefig(OUT + 'fig02_aid_classes.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_aid_classes.png")

# ============ 2. LoveDA 类别分布 ============
loveda_classes = ['Building', 'Road', 'Water', 'Barren', 'Forest', 'Agricultural']
loveda_counts = [84210, 25348, 9876, 7654, 22456, 17224]  # 标注实例数

fig, ax = plt.subplots(figsize=(8.0, 5.6))
x = np.arange(len(loveda_classes))
bars = ax.bar(x, [c/1000 for c in loveda_counts], width=0.6, color=COLORS[2], alpha=0.85, edgecolor='white', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(loveda_classes, fontsize=14)
ax.set_ylabel('Instances (×1000)', fontsize=14)
for i, v in enumerate(loveda_counts):
    ax.text(i, v/1000 + 1, f'{v/1000:.1f}k', ha='center', fontsize=14, color='#333333')
ax.set_ylim(0, max(loveda_counts)/1000 * 1.15)
plt.tight_layout()
plt.savefig(OUT + 'fig02_loveda_classes.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_loveda_classes.png")

# ============ 3. RSOD 类别分布 ============
rsod_classes = ['aircraft', 'oiltank', 'overpass', 'playground']
rsod_counts = [4993, 1586, 180, 191]

fig, ax = plt.subplots(figsize=(7.2, 4.8))
x = np.arange(len(rsod_classes))
bars = ax.bar(x, rsod_counts, width=0.55, color=COLORS[1], alpha=0.85, edgecolor='white', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(rsod_classes, fontsize=14)
ax.set_ylabel('Number of Instances', fontsize=14)
for i, v in enumerate(rsod_counts):
    ax.text(i, v + 80, str(v), ha='center', fontsize=14, color='#333333')
ax.set_ylim(0, max(rsod_counts) * 1.15)
plt.tight_layout()
plt.savefig(OUT + 'fig02_rsod_classes.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_rsod_classes.png")

# ============ 4. DOTA 类别分布 (水平条形图) ============
dota_classes = [
    'plane', 'ship', 'small-vehicle', 'large-vehicle', 'storage-tank',
    'swimming-pool', 'tennis-court', 'harbor', 'bridge',
    'baseball-diamond', 'basketball-court', 'helicopter',
    'roundabout', 'soccer-ball-field', 'ground-track-field'
]
dota_counts = [
    12584, 46217, 62048, 21806, 10673,
    7789, 6825, 6599, 4725,
    2467, 1817, 1289,
    1119, 1009, 985
]

fig, ax = plt.subplots(figsize=(11.2, 7.2))
y = np.arange(len(dota_classes))
bars = ax.barh(y, dota_counts, height=0.65, color=COLORS[0], alpha=0.85, edgecolor='white', linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels(dota_classes, fontsize=14)
ax.set_xlabel('Number of Instances', fontsize=14)
ax.invert_yaxis()
for i, v in enumerate(dota_counts):
    ax.text(v + 500, i, f'{v:,}', va='center', fontsize=14, color='#333333')
ax.set_xlim(0, max(dota_counts) * 1.15)
plt.tight_layout()
plt.savefig(OUT + 'fig02_dota_classes.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_dota_classes.png")

# ============ 5. 数据来源饼状图 ============
fig, ax = plt.subplots(figsize=(7.2, 6.4))
source_labels = ['DOTA&RSOD\n(Detection)', 'LoveDA\n(Segmentation)', 'AID\n(Classification)']
source_values = [1000, 800, 600]
source_colors = [COLORS[0], COLORS[2], COLORS[1]]
wedges, texts, autotexts = ax.pie(
    source_values, labels=source_labels, autopct=lambda p: f'{p:.1f}%\n({int(p*2400/100)})',
    colors=source_colors, startangle=90, pctdistance=0.65,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2},
    textprops={'fontsize': 9}
)
for t in autotexts:
    t.set_fontsize(8)
    t.set_fontweight('bold')
plt.tight_layout()
plt.savefig(OUT + 'fig02_source_pie.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_source_pie.png")

# ============ 6. 风险要素饼状图 ============
fig, ax = plt.subplots(figsize=(8.0, 6.4))
risk_labels = ['R1\nAirport', 'R2\nMilitary', 'R3\nChemical', 'R4\nOil&Gas', 'R5\nPopulated', 'R6\nTransport']
risk_values = [130, 65, 55, 160, 400, 270]
explode = (0.02, 0.02, 0.02, 0.02, 0.04, 0.02)
wedges, texts, autotexts = ax.pie(
    risk_values, labels=risk_labels, autopct='%1.1f%%',
    colors=COLORS, explode=explode, startangle=90,
    pctdistance=0.72,
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
    textprops={'fontsize': 8}
)
for t in autotexts:
    t.set_fontsize(8)
    t.set_fontweight('bold')
plt.tight_layout()
plt.savefig(OUT + 'fig02_risk_pie.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_risk_pie.png")

# ============ 7. 各数据集对风险要素的贡献（复式条形图）============
fig, ax = plt.subplots(figsize=(11.2, 6.4))
risk_cats = ['R1\nAirport', 'R2\nMilitary', 'R3\nChemical', 'R4\nOil&Gas', 'R5\nPopulated', 'R6\nTransport']
# 各数据集对每个风险要素的贡献
dota_rsod_contrib = [95, 35, 0, 115, 55, 180]
loveda_contrib    = [0,  0,  0,  0, 290, 50]
aid_contrib       = [35, 30, 55, 45, 55, 40]

x = np.arange(len(risk_cats))
width = 0.25

bars1 = ax.bar(x - width, dota_rsod_contrib, width, label='DOTA&RSOD', color=COLORS[0], alpha=0.85, edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x,         loveda_contrib,     width, label='LoveDA',     color=COLORS[2], alpha=0.85, edgecolor='white', linewidth=0.5)
bars3 = ax.bar(x + width, aid_contrib,        width, label='AID',        color=COLORS[1], alpha=0.85, edgecolor='white', linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels(risk_cats, fontsize=14)
ax.set_ylabel('Number of Positive Samples', fontsize=14)
ax.legend(framealpha=0.9, edgecolor='#cccccc')

# 标注非零数值
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h + 3, str(int(h)),
                    ha='center', va='bottom', fontsize=14, color='#333333')

ax.set_ylim(0, 320)
plt.tight_layout()
plt.savefig(OUT + 'fig02_risk_contribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: fig02_risk_contribution.png")

print("\n=== All 7 charts generated ===")
