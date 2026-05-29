#!/usr/bin/env python3
"""Generate risk element distribution chart (R1-R5, no military R2).
Left: pie chart of risk element proportions.
Right: stacked bar chart showing dataset source contributions."""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

import matplotlib as mpl
mpl.rcParams.update({
    'font.family': ['Heiti TC', 'Times New Roman'],
    'axes.unicode_minus': False,
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# R1-R5 risk elements (after removing military)
risk_labels = [
    'R1 机场与净空区',
    'R2 核电/危化设施',
    'R3 油气储运',
    'R4 人员密集区',
    'R5 交通/工业枢纽'
]

# Total positive samples: 4,632
# Proportions from text: R1=22.2%, R2=0.9%, R3=16.8%, R4=31.5%, R5=28.6%
total_positive = 4632
r1_total = 1029  # 22.2%
r2_total = 42    # 0.9%
r3_total = 778   # 16.8%
r4_total = 1459  # 31.5%
r5_total = 1324  # 28.6%

totals = [r1_total, r2_total, r3_total, r4_total, r5_total]

# Source contributions (AID, DOTA, RSOD, LoveDA)
# R1 (机场): AID Airport=360, DOTA plane=223 images, RSOD aircraft=446
r1_aid, r1_dota, r1_rsod, r1_loveda = 360, 223, 446, 0

# R2 (核化): from AID Industrial (human review) ~42
r2_aid, r2_dota, r2_rsod, r2_loveda = 42, 0, 0, 0

# R3 (油气): AID StorageTanks=360, DOTA storage-tank ~133 images, RSOD oiltank=285
r3_aid, r3_dota, r3_rsod, r3_loveda = 360, 133, 285, 0

# R4 (人员密集): AID Dense/Commercial/Center/School/Playground/Square/Stadium ~491,
#   DOTA ground-track-field ~69 images, RSOD playground=69, LoveDA Building>=30% ~899
r4_aid, r4_dota, r4_rsod, r4_loveda = 422, 69, 69, 899

# R5 (交通/工业): AID Bridge/Port/Railway/Viaduct ~283+380+260+420=587 (subset),
#   DOTA harbor+bridge ~461 images, RSOD overpass=176, LoveDA=0
r5_aid, r5_dota, r5_rsod, r5_loveda = 587, 561, 176, 0

aid_vals = [r1_aid, r2_aid, r3_aid, r4_aid, r5_aid]
dota_vals = [r1_dota, r2_dota, r3_dota, r4_dota, r5_dota]
rsod_vals = [r1_rsod, r2_rsod, r3_rsod, r4_rsod, r5_rsod]
loveda_vals = [r1_loveda, r2_loveda, r3_loveda, r4_loveda, r5_loveda]

colors_pie = ['#4E79A7', '#59A14F', '#F28E2B', '#E15759', '#76B7B2']
colors_bar = ['#4E79A7', '#F28E2B', '#E15759', '#59A14F']  # AID, DOTA, RSOD, LoveDA

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.2, 8.0), gridspec_kw={'width_ratios': [1, 1.3]})

# Left: Pie chart
percentages = [t / sum(totals) * 100 for t in totals]
wedges, texts, autotexts = ax1.pie(
    totals, labels=None, autopct='%1.1f%%',
    colors=colors_pie, startangle=90, pctdistance=0.75,
    textprops={'fontsize': 10}
)
ax1.legend(
    [f'{l} ({t})' for l, t in zip(risk_labels, totals)],
    loc='lower left', fontsize=14, bbox_to_anchor=(-0.1, -0.15),
    framealpha=0.9, edgecolor='#cccccc'
)
ax1.set_title('正样本风险要素占比', fontsize=14, fontweight='bold')

# Right: Stacked bar chart
x = np.arange(len(risk_labels))
width = 0.5

bars_aid = ax2.bar(x, aid_vals, width, label='AID', color=colors_bar[0])
bars_dota = ax2.bar(x, dota_vals, width, bottom=aid_vals, label='DOTA', color=colors_bar[1])
bottom2 = [a + d for a, d in zip(aid_vals, dota_vals)]
bars_rsod = ax2.bar(x, rsod_vals, width, bottom=bottom2, label='RSOD', color=colors_bar[2])
bottom3 = [b + r for b, r in zip(bottom2, rsod_vals)]
bars_loveda = ax2.bar(x, loveda_vals, width, bottom=bottom3, label='LoveDA', color=colors_bar[3])

# Add total labels on top
for i, t in enumerate(totals):
    ax2.text(i, t + 20, str(t), ha='center', va='bottom', fontsize=14, fontweight='bold')

ax2.set_xticks(x)
ax2.set_xticklabels(['R1\n机场与净空区', 'R2\n核电/危化', 'R3\n油气储运',
                      'R4\n人员密集区', 'R5\n交通/工业'], fontsize=14)
ax2.set_ylabel('样本数量', fontsize=14)
ax2.set_title('各数据来源对风险要素的贡献', fontsize=14, fontweight='bold')
ax2.legend(loc='upper right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_risk_distribution.png',
            dpi=300, bbox_inches='tight')
plt.close()
print('Done: fig02_risk_distribution.png')
