#!/usr/bin/env python3
"""Overall sampling overview: original dataset size vs selected (with pos/neg breakdown)."""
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

datasets = ['AID\n（场景分类）', 'DOTA\n（目标检测）', 'RSOD\n（目标检测）', 'LoveDA\n（语义分割）']
raw_sizes = [10000, 2806, 976, 5987]
pos_counts = [968, 1824, 976, 899]
neg_counts = [1032, 982, 0, 1623]
selected = [p + n for p, n in zip(pos_counts, neg_counts)]
unselected = [r - s for r, s in zip(raw_sizes, selected)]

fig, ax = plt.subplots(figsize=(16.0, 9.6))
x = np.arange(len(datasets))
width = 0.5

# Stacked: positive (bottom) + negative (middle) + unselected (top)
bars_pos = ax.bar(x, pos_counts, width, label='筛选正样本', color='#E15759')
bars_neg = ax.bar(x, neg_counts, width, bottom=pos_counts, label='筛选负样本', color='#4E79A7')
bottom2 = [p + n for p, n in zip(pos_counts, neg_counts)]
bars_unsel = ax.bar(x, unselected, width, bottom=bottom2, label='原始数据量（未入库）',
                     color='#D3D3D3', alpha=0.6)

# Labels
for i, (r, s, p, n) in enumerate(zip(raw_sizes, selected, pos_counts, neg_counts)):
    ax.text(i, r + 50, f'{r:,}', ha='center', va='bottom', fontsize=14, color='#333333')
    # Show selected count
    if n > 0:
        ax.text(i, s / 2, f'{p:,}\n{n:,}', ha='center', va='center', fontsize=14,
                color='white', fontweight='bold')
    else:
        ax.text(i, s / 2, f'{p:,}', ha='center', va='center', fontsize=14,
                color='white', fontweight='bold')

# Right side annotation
info_text = (f'各数据集入库量\n'
             f'AID: {selected[0]:,} 张\n'
             f'DOTA: {selected[1]:,} 张\n'
             f'RSOD: {selected[2]:,} 张\n'
             f'LoveDA: {selected[3]:,} 张')
ax.text(3.7, 8500, info_text, fontsize=14, va='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.5))

ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=14)
ax.set_ylabel('样本数量（张）', fontsize=14)
ax.set_title('各源数据集原始规模与筛选入库情况', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_sampling_overview.png',
            dpi=300, bbox_inches='tight')
plt.close()
print('Done: fig02_sampling_overview.png')
