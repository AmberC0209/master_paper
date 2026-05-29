import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#CCB974']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.6), gridspec_kw={'width_ratios': [1.2, 1]})

# --- Left: Stacked bar chart ---
sources = ['DOTA&RSOD', 'LoveDA', 'AID']
positive = [480, 340, 260]
negative = [520, 460, 340]

x = np.arange(len(sources))
width = 0.5

bars_neg = ax1.bar(x, negative, width, label='Negative', color=COLORS[0], alpha=0.85)
bars_pos = ax1.bar(x, positive, width, bottom=negative, label='Positive', color=COLORS[1], alpha=0.85)

for i, (p, n) in enumerate(zip(positive, negative)):
    ax1.text(i, n / 2, str(n), ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax1.text(i, n + p / 2, str(p), ha='center', va='center', fontsize=14, fontweight='bold', color='white')
    ax1.text(i, n + p + 30, str(n + p), ha='center', va='bottom', fontsize=14, fontweight='bold', color='#333333')

ax1.set_xlabel('Data Source', fontsize=14)
ax1.set_ylabel('Number of Samples', fontsize=14)
ax1.set_title('(a) Sample Distribution by Source', fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(sources)
ax1.legend(loc='upper right', framealpha=0.9, edgecolor='#cccccc')
ax1.set_ylim(0, 1250)

# --- Right: Pie chart (6 risk elements) ---
risk_labels = [
    'Airport/\nRunway',
    'Military\nFacilities',
    'Nuclear/\nChemical',
    'Oil & Gas\nStorage',
    'Populated\nArea',
    'Transport\nHub'
]
risk_values = [130, 65, 55, 160, 400, 270]
explode = (0.03, 0.03, 0.03, 0.03, 0.05, 0.03)

wedges, texts, autotexts = ax2.pie(
    risk_values, labels=risk_labels, autopct='%1.1f%%',
    colors=COLORS, explode=explode, startangle=90,
    textprops={'fontsize': 8}, pctdistance=0.75
)
for t in autotexts:
    t.set_fontsize(8)
    t.set_fontweight('bold')

ax2.set_title('(b) Risk Type Distribution\n(Positive Samples)', fontsize=14)

plt.tight_layout()
plt.savefig('figures/fig02_dataset_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("OK: figures/fig02_dataset_distribution.png")
