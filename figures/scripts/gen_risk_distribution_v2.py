#!/usr/bin/env python3
"""Risk element distribution (R1-R5) with corrected AID proportional contributions."""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = ['Heiti TC', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 11

risk_labels = [
    'R1 机场与净空区',
    'R2 核电/危化设施',
    'R3 油气储运',
    'R4 人员密集区',
    'R5 交通/工业枢纽'
]

# Corrected contributions (AID uses 20% proportional split, not full category size)
# AID: Airport=72→R1, Industrial split(15 R2, 15 R3, 48 R5),
#   StorageTanks=72→R3, DenseRes+Com+Center+School+Play+Sq+Stad=462→R4,
#   Bridge+Port+Rail+Via+IndR5=332→R5
# DOTA: ~350→R1, ~250→R3, ~124→R4, ~1100→R5
# RSOD: aircraft446→R1, oiltank285→R3, playground69→R4, overpass176→R5
# LoveDA: 899→R4

aid_vals   = [72,  15,  87,   462,  332]
dota_vals  = [350, 0,   250,  124,  1100]
rsod_vals  = [446, 0,   285,  69,   176]
loveda_vals= [0,   0,   0,    899,  0]

totals = [a+d+r+l for a,d,r,l in zip(aid_vals, dota_vals, rsod_vals, loveda_vals)]
# R1=868, R2=15, R3=622, R4=1554, R5=1608, sum=4667

colors_pie = ['#4E79A7', '#59A14F', '#F28E2B', '#E15759', '#76B7B2']
colors_bar = ['#4E79A7', '#F28E2B', '#E15759', '#59A14F']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [1, 1.3]})

# Left: Pie chart
wedges, texts, autotexts = ax1.pie(
    totals, labels=None, autopct='%1.1f%%',
    colors=colors_pie, startangle=90, pctdistance=0.75,
    textprops={'fontsize': 10}
)
ax1.legend(
    [f'{l} ({t})' for l, t in zip(risk_labels, totals)],
    loc='lower left', fontsize=9, bbox_to_anchor=(-0.1, -0.15)
)
ax1.set_title('正样本风险要素占比', fontsize=13, fontweight='bold')

# Right: Stacked bar chart
x = np.arange(len(risk_labels))
width = 0.5

bars_aid = ax2.bar(x, aid_vals, width, label='AID', color=colors_bar[0])
bars_dota = ax2.bar(x, dota_vals, width, bottom=aid_vals, label='DOTA', color=colors_bar[1])
bottom2 = [a + d for a, d in zip(aid_vals, dota_vals)]
bars_rsod = ax2.bar(x, rsod_vals, width, bottom=bottom2, label='RSOD', color=colors_bar[2])
bottom3 = [b + r for b, r in zip(bottom2, rsod_vals)]
bars_loveda = ax2.bar(x, loveda_vals, width, bottom=bottom3, label='LoveDA', color=colors_bar[3])

for i, t in enumerate(totals):
    ax2.text(i, t + 20, str(t), ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_xticks(x)
ax2.set_xticklabels(['R1\n机场与净空区', 'R2\n核电/危化', 'R3\n油气储运',
                      'R4\n人员密集区', 'R5\n交通/工业'], fontsize=9)
ax2.set_ylabel('样本数量', fontsize=12)
ax2.set_title('各数据来源对风险要素的贡献', fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=9)

plt.tight_layout()
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_risk_distribution.png',
            dpi=300, bbox_inches='tight')
plt.close()
print('Done: fig02_risk_distribution.png')
