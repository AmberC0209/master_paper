#!/usr/bin/env python3
"""Generate combined DOTA+RSOD category distribution bar chart."""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

import matplotlib as mpl
mpl.rcParams.update({
    'font.family': ['Times New Roman'],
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

# DOTA categories and instance counts
dota_cats = [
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

# RSOD categories and instance counts
rsod_cats = ['aircraft', 'oiltank', 'overpass', 'playground']
rsod_counts = [4993, 1586, 180, 191]

# Merge: align RSOD to DOTA equivalents
# aircraft → plane, oiltank → storage-tank, overpass → bridge, playground → ground-track-field
merged_cats = dota_cats.copy()
merged_dota = dota_counts.copy()
merged_rsod = [0] * len(dota_cats)

rsod_mapping = {
    'aircraft': 'plane',
    'oiltank': 'storage-tank',
    'overpass': 'bridge',
    'playground': 'ground-track-field'
}

for rsod_cat, count in zip(rsod_cats, rsod_counts):
    dota_equiv = rsod_mapping[rsod_cat]
    idx = merged_cats.index(dota_equiv)
    merged_rsod[idx] = count

# Sort by total count descending
total = [d + r for d, r in zip(merged_dota, merged_rsod)]
sort_idx = np.argsort(total)  # ascending for horizontal bars

merged_cats = [merged_cats[i] for i in sort_idx]
merged_dota = [merged_dota[i] for i in sort_idx]
merged_rsod = [merged_rsod[i] for i in sort_idx]
total = [total[i] for i in sort_idx]

fig, ax = plt.subplots(figsize=(12.8, 9.6))

y = np.arange(len(merged_cats))
bar_height = 0.6

# Stacked horizontal bars
bars_dota = ax.barh(y, merged_dota, height=bar_height, color='#6A8EAE', label='DOTA')
bars_rsod = ax.barh(y, merged_rsod, height=bar_height, left=merged_dota, color='#E8915B', label='RSOD')

# Add total count labels
for i, (t, d, r) in enumerate(zip(total, merged_dota, merged_rsod)):
    label = f'{t:,}'
    if r > 0:
        label += f' (RSOD: {r:,})'
    ax.text(t + 200, i, label, va='center', fontsize=14)

ax.set_yticks(y)
ax.set_yticklabels(merged_cats, fontsize=14)
ax.set_xlabel('Number of Instances', fontsize=14)
ax.legend(loc='lower right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')
ax.set_xlim(0, max(total) * 1.25)

plt.tight_layout()
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_dotarsod_classes.png',
            dpi=300, bbox_inches='tight')
plt.close()
print('Done: fig02_dotarsod_classes.png')
