import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Global style
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
})

# Colors
COLOR_CLS = '#4472C4'   # Classification - blue
COLOR_DET = '#E07B39'   # Detection - orange
COLOR_SEG = '#5BA85A'   # Segmentation - green
COLOR_MAP = {'cls': COLOR_CLS, 'det': COLOR_DET, 'seg': COLOR_SEG}

# Sequences for each strategy
seq_uniform = ['cls', 'det', 'cls', 'seg', 'det', 'cls', 'seg', 'det', 'cls',
               'det', 'seg', 'cls', 'det', 'cls', 'seg', 'det', 'seg', 'cls']
seq_weighted = ['det', 'cls', 'det', 'det', 'seg', 'det', 'cls', 'det', 'det',
                'cls', 'det', 'seg', 'det', 'cls', 'det', 'det', 'cls', 'det']
seq_roundrobin = ['cls', 'det', 'seg'] * 6  # strict cycle

sequences = [seq_uniform, seq_weighted, seq_roundrobin]
n_batches = 18
COLS = 6          # max blocks per sub-row
ROWS_PER = n_batches // COLS   # = 3 sub-rows per strategy panel

# Row labels
row_labels = ["Uniform\nRandom", "Size-Weighted\nRandom", "Round-Robin\n(Ours)"]

# Figure setup: 3 strategy panels, each panel has 3 sub-rows of 6 blocks
fig, axes = plt.subplots(3, 1, figsize=(12, 10.0))
fig.patch.set_facecolor('white')

block_w = 0.72   # block width in data units
block_h = 0.55   # block height in data units

for row_idx, (ax, seq, label) in enumerate(zip(axes, sequences, row_labels)):
    ax.set_facecolor('white')
    ax.set_xlim(0.5, COLS + 0.5)
    ax.set_ylim(0, ROWS_PER)

    # Highlight background for Round-Robin row
    if row_idx == 2:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.5, 0.0), COLS, ROWS_PER,
            boxstyle="round,pad=0.01",
            linewidth=1.5,
            edgecolor='#4472C4',
            facecolor='#EEF4FB',
            zorder=0,
            transform=ax.transData,
            clip_on=False,
        ))

    # Draw colored blocks: layout as ROWS_PER sub-rows × COLS columns
    # sub-row 0 is at top (y near ROWS_PER), sub-row ROWS_PER-1 at bottom (y near 0)
    for i, dataset in enumerate(seq):
        sub_row = i // COLS           # 0, 1, 2
        col = i % COLS                # 0..5
        x_center = col + 1
        # y_center: top sub-row gets highest y; leave margin 0.1 at top and bottom
        y_center = ROWS_PER - sub_row - 0.5
        color = COLOR_MAP[dataset]
        rect = FancyBboxPatch(
            (x_center - block_w / 2, y_center - block_h / 2),
            block_w, block_h,
            boxstyle="round,pad=0.04",
            linewidth=0.8,
            edgecolor='white',
            facecolor=color,
            zorder=2,
        )
        ax.add_patch(rect)

        # Dataset abbreviation label inside block
        abbrev = {'cls': 'C', 'det': 'D', 'seg': 'S'}[dataset]
        ax.text(
            x_center, y_center, abbrev,
            ha='center', va='center',
            fontsize=12, color='white', fontweight='bold',
            fontfamily='Times New Roman',
            zorder=5,
        )

        # Iteration number below each block (only bottom sub-row shows iteration axis)
        iter_num = i + 1
        if sub_row == ROWS_PER - 1:
            ax.text(x_center, y_center - block_h / 2 - 0.06, str(iter_num),
                    ha='center', va='top', fontsize=9,
                    fontfamily='Times New Roman', color='#555555', zorder=4)

    # Sub-row separators (light dashed lines)
    for sr in range(1, ROWS_PER):
        ax.axhline(y=ROWS_PER - sr, color='#dddddd', lw=0.6, ls='--', zorder=1)

    # Remove all spines and ticks
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks([])
    ax.yaxis.set_visible(False)
    ax.grid(False)

    # X-axis: only show on bottom strategy panel, label columns 1-6
    if row_idx == 2:
        ax.set_xticks(range(1, COLS + 1))
        ax.set_xticklabels([str(i) for i in range(1, COLS + 1)],
                           fontsize=12, fontfamily='Times New Roman')
        ax.tick_params(axis='x', length=0, pad=3)
        ax.set_xlabel('Iteration Index (per sub-row)', fontsize=13,
                      fontfamily='Times New Roman', labelpad=6)
    else:
        ax.set_xticks([])

    # Row label on the left (y-axis label area)
    fontweight = 'bold' if row_idx == 2 else 'normal'
    ax.set_ylabel(label, fontsize=13, fontfamily='Times New Roman',
                  fontweight=fontweight,
                  rotation=0, va='center', ha='right',
                  labelpad=6)
    ax.yaxis.set_label_coords(-0.08, 0.5)

# Legend at the top
legend_patches = [
    mpatches.Patch(color=COLOR_CLS, label='Classification'),
    mpatches.Patch(color=COLOR_DET, label='Detection'),
    mpatches.Patch(color=COLOR_SEG, label='Segmentation'),
]
fig.legend(
    handles=legend_patches,
    loc='upper center',
    ncol=3,
    fontsize=14,
    frameon=True,
    framealpha=0.9,
    edgecolor='#cccccc',
    bbox_to_anchor=(0.5, 1.02),
    prop={'family': 'Times New Roman', 'size': 10},
)

plt.subplots_adjust(hspace=0.30, left=0.16, right=0.97, top=0.90, bottom=0.10)

out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_sampling_strategy.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
