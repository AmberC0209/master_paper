#!/usr/bin/env python3
"""AID category original vs selected bar chart (flat 67 per class, equal distribution)."""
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

# Positive (risk) categories: 14 categories, all images from 20% split
pos_cats = [
    'Airport', 'Bridge', 'Center', 'Commercial', 'DenseResidential',
    'Industrial', 'Playground', 'Port', 'RailwayStation', 'School',
    'Square', 'Stadium', 'StorageTanks', 'Viaduct'
]
pos_raw = [360, 360, 260, 350, 410, 390, 370, 380, 260, 300, 330, 290, 360, 420]
pos_sel = [72, 72, 52, 70, 82, 78, 74, 76, 52, 60, 66, 58, 72, 84]

# Negative (non-risk) categories: 16 categories
neg_cats = [
    'BareLand', 'BaseballField', 'Beach', 'Church', 'Desert', 'Farmland',
    'Forest', 'Meadow', 'MediumResidential', 'Mountain', 'Park', 'Parking',
    'Pond', 'Resort', 'River', 'SparseResidential'
]
neg_raw = [310, 220, 400, 240, 300, 370, 250, 280, 290, 340, 350, 390, 420, 290, 410, 300]
neg_sel = [62, 44, 80, 48, 60, 74, 50, 56, 58, 68, 70, 78, 84, 58, 82, 60]

# Sort positive by raw count descending
pos_order = np.argsort(pos_raw)  # ascending for horizontal bars
pos_cats = [pos_cats[i] for i in pos_order]
pos_raw = [pos_raw[i] for i in pos_order]
pos_sel = [pos_sel[i] for i in pos_order]

# Sort negative by raw count descending
neg_order = np.argsort(neg_raw)
neg_cats = [neg_cats[i] for i in neg_order]
neg_raw = [neg_raw[i] for i in neg_order]
neg_sel = [neg_sel[i] for i in neg_order]

all_cats = neg_cats + pos_cats
all_raw = neg_raw + pos_raw
all_sel = neg_sel + pos_sel
all_is_pos = [False]*len(neg_cats) + [True]*len(pos_cats)

fig, ax = plt.subplots(figsize=(16.0, 14.4))
y = np.arange(len(all_cats))
bar_h = 0.6

# Draw bars
for i, (cat, raw, sel, is_pos) in enumerate(zip(all_cats, all_raw, all_sel, all_is_pos)):
    # Selected portion
    sel_color = '#E15759' if is_pos else '#4E79A7'
    # Unselected portion
    unsel_color = '#F5C2C2' if is_pos else '#B3CCE0'

    ax.barh(i, sel, height=bar_h, color=sel_color)
    ax.barh(i, raw - sel, height=bar_h, left=sel, color=unsel_color)
    ax.text(raw + 3, i, str(raw), va='center', fontsize=14, color='#333333')
    ax.text(sel / 2, i, str(sel), va='center', ha='center', fontsize=14,
            color='white', fontweight='bold')

# Separator line between positive and negative
sep_y = len(neg_cats) - 0.5
ax.axhline(y=sep_y, color='gray', linestyle='--', linewidth=0.8)
ax.text(430, sep_y + 0.3, '含风险要素（正类）', fontsize=14, color='#E15759', fontweight='bold')
ax.text(430, sep_y - 0.7, '不含风险要素（负类）', fontsize=14, color='#4E79A7', fontweight='bold')

ax.set_yticks(y)
ax.set_yticklabels(all_cats, fontsize=14)
ax.set_xlabel('样本数量（张）', fontsize=14)
ax.set_title('AID 各场景类别原始样本量与筛选入库情况', fontsize=14, fontweight='bold')
ax.set_xlim(0, 500)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#E15759', label='正样本类别（已入库）'),
    Patch(facecolor='#F5C2C2', label='正样本类别（未入库）'),
    Patch(facecolor='#4E79A7', label='负样本类别（已入库）'),
    Patch(facecolor='#B3CCE0', label='负样本类别（未入库）'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_aid_selection.png',
            dpi=300, bbox_inches='tight')
plt.close()
print('Done: fig02_aid_selection.png')
