import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

# ── Global style ──────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'DejaVu Serif',   # fallback; Times New Roman used via fontdict
    'font.size': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 300,
})

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']
PRED_COLOR = '#C44E52'      # brick-red for predictions
GT_COLOR   = '#4C72B0'      # blue for ground truth
MATCH_COLOR = '#55A868'     # green for matches
NOMATCH_COLOR = '#AAAAAA'   # grey for unmatched

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 7), facecolor='white')
fig.patch.set_facecolor('white')

# Three axes: left (predictions), middle (cost matrix), right (matching)
ax_pred   = fig.add_axes([0.01, 0.08, 0.22, 0.84])   # predictions panel
ax_cost   = fig.add_axes([0.30, 0.08, 0.34, 0.84])   # cost matrix heatmap
ax_match  = fig.add_axes([0.72, 0.08, 0.27, 0.84])   # matching panel

for ax in [ax_pred, ax_cost, ax_match]:
    ax.set_facecolor('white')
    ax.grid(False)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 – Predictions
# ══════════════════════════════════════════════════════════════════════════════
ax_pred.set_xlim(0, 1)
ax_pred.set_ylim(-0.3, 4.3)
ax_pred.axis('off')
ax_pred.set_title('Predictions', fontsize=16, fontweight='bold',
                  fontfamily='DejaVu Serif', pad=6)

pred_labels = ['pred 1', 'pred 2', 'pred 3', 'pred 4\n(none)']
pred_y      = [3.5, 2.5, 1.5, 0.4]
pred_colors = [PRED_COLOR, PRED_COLOR, PRED_COLOR, NOMATCH_COLOR]

# Small bbox sketches (different sizes/positions for visual variety)
bbox_specs = [
    dict(x=0.04, y=3.22, w=0.28, h=0.34),   # pred 1
    dict(x=0.04, y=2.22, w=0.22, h=0.28),   # pred 2
    dict(x=0.04, y=1.22, w=0.30, h=0.32),   # pred 3
    dict(x=0.04, y=0.14, w=0.26, h=0.26),   # pred 4 (empty/grey)
]
for spec, c in zip(bbox_specs, pred_colors):
    rect = FancyBboxPatch(
        (spec['x'], spec['y']), spec['w'], spec['h'],
        boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=c, facecolor=(*mpl.colors.to_rgb(c), 0.15), zorder=2
    )
    ax_pred.add_patch(rect)

# Labels
for label, y, c in zip(pred_labels, pred_y, pred_colors):
    ax_pred.text(0.65, y, label, ha='center', va='center',
                 fontsize=14, fontfamily='DejaVu Serif',
                 color=c, fontweight='bold', zorder=10)

# Section label
ax_pred.text(0.5, -0.15, 'N = 4 predictions', ha='center', va='center',
             fontsize=14, fontstyle='italic', color='#555555',
             fontfamily='DejaVu Serif', zorder=10)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 – Cost Matrix heatmap
# ══════════════════════════════════════════════════════════════════════════════
# Cost matrix: rows = preds (4), cols = GTs (3)
# Lower value = better match; optimal assignment marked
cost = np.array([
    [0.18, 0.82, 0.71],   # pred 1 -> best to GT1
    [0.75, 0.22, 0.68],   # pred 2 -> best to GT2
    [0.63, 0.58, 0.19],   # pred 3 -> best to GT3
    [0.88, 0.79, 0.84],   # pred 4 -> no good match (∅)
], dtype=float)

optimal = [(0, 0), (1, 1), (2, 2)]   # optimal assignment pairs

im = ax_cost.imshow(cost, cmap='Blues', aspect='auto',
                    vmin=0.0, vmax=1.0, zorder=2)

# Colorbar
cbar = fig.colorbar(im, ax=ax_cost, fraction=0.04, pad=0.04)
cbar.ax.tick_params(labelsize=14)
cbar.set_label('Matching cost', fontsize=14, fontfamily='DejaVu Serif')

# Annotate each cell
for r in range(4):
    for c in range(3):
        val = cost[r, c]
        txt_color = 'white' if val > 0.6 else 'black'
        ax_cost.text(c, r, f'{val:.2f}', ha='center', va='center',
                     fontsize=14, color=txt_color,
                     fontfamily='DejaVu Serif', zorder=10)

# Highlight optimal cells with green rectangle
for (r, c) in optimal:
    rect = mpatches.Rectangle(
        (c - 0.5, r - 0.5), 1.0, 1.0,
        linewidth=2.5, edgecolor=MATCH_COLOR, facecolor='none', zorder=4
    )
    ax_cost.add_patch(rect)

ax_cost.set_xticks([0, 1, 2])
ax_cost.set_xticklabels(['GT 1', 'GT 2', 'GT 3'],
                         fontsize=14, fontfamily='DejaVu Serif')
ax_cost.set_yticks([0, 1, 2, 3])
ax_cost.set_yticklabels(['pred 1', 'pred 2', 'pred 3', 'pred 4'],
                         fontsize=14, fontfamily='DejaVu Serif')
ax_cost.set_title('Cost Matrix', fontsize=16, fontweight='bold',
                  fontfamily='DejaVu Serif', pad=6)

# Cost formula annotation below matrix
ax_cost.text(1, 4.35,
             r'$\mathcal{C}(i,j)=\mathcal{L}_{\rm cls}+'
             r'\lambda_{\rm L1}\mathcal{L}_{\rm bbox}+'
             r'\lambda_{\rm giou}\mathcal{L}_{\rm giou}$',
             ha='center', va='center', fontsize=14,
             color='#333333', zorder=10,
             transform=ax_cost.transData,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#F9F9F9',
                       edgecolor='#CCCCCC', linewidth=0.8))

ax_cost.tick_params(left=False, bottom=False)
for spine in ax_cost.spines.values():
    spine.set_visible(False)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 – Optimal Matching
# ══════════════════════════════════════════════════════════════════════════════
ax_match.set_xlim(0, 1)
ax_match.set_ylim(-0.3, 4.3)
ax_match.axis('off')
ax_match.set_title('Optimal Matching', fontsize=16, fontweight='bold',
                   fontfamily='DejaVu Serif', pad=6)

# Left column: 4 preds; right column: 3 GTs + ∅
pred_x, gt_x = 0.18, 0.82
pred_y_m = [3.5, 2.5, 1.5, 0.4]
gt_y_m   = [3.3, 2.2, 1.1]
null_y   = 0.4

# Draw pred nodes
for i, (y, c) in enumerate(zip(pred_y_m, pred_colors)):
    circ = plt.Circle((pred_x, y), 0.18, color=c, alpha=0.85,
                       linewidth=1.5, zorder=3)
    ax_match.add_patch(circ)
    ax_match.text(pred_x, y, f'p{i+1}', ha='center', va='center',
                  fontsize=14, color='white', fontweight='bold',
                  fontfamily='DejaVu Serif', zorder=10)

# Draw GT nodes
for j, y in enumerate(gt_y_m):
    circ = plt.Circle((gt_x, y), 0.18, color=GT_COLOR, alpha=0.85,
                       linewidth=1.5, zorder=3)
    ax_match.add_patch(circ)
    ax_match.text(gt_x, y, f'GT{j+1}', ha='center', va='center',
                  fontsize=14, color='white', fontweight='bold',
                  fontfamily='DejaVu Serif', zorder=10)

# Draw ∅ (no-object) node
null_box = FancyBboxPatch(
    (gt_x - 0.18, null_y - 0.15), 0.36, 0.30,
    boxstyle="round,pad=0.03", linewidth=1.5,
    edgecolor=NOMATCH_COLOR, facecolor='#F0F0F0', zorder=3
)
ax_match.add_patch(null_box)
ax_match.text(gt_x, null_y, r'$\emptyset$', ha='center', va='center',
              fontsize=14, color=NOMATCH_COLOR, fontweight='bold',
              fontfamily='DejaVu Serif', zorder=10)

# Matched connections: pred1->GT1, pred2->GT2, pred3->GT3
matches = [(0, 0), (1, 1), (2, 2)]
for pi, gi in matches:
    py = pred_y_m[pi]
    gy = gt_y_m[gi]
    ax_match.annotate('',
        xy=(gt_x - 0.18, gy),
        xytext=(pred_x + 0.18, py),
        arrowprops=dict(arrowstyle='->', color=MATCH_COLOR,
                        lw=2.0, connectionstyle='arc3,rad=0'),
        zorder=5)

# Unmatched pred4 -> ∅ (dashed)
ax_match.annotate('',
    xy=(gt_x - 0.18, null_y),
    xytext=(pred_x + 0.18, pred_y_m[3]),
    arrowprops=dict(arrowstyle='->', color=NOMATCH_COLOR,
                    lw=1.5, linestyle='dashed',
                    connectionstyle='arc3,rad=0'),
    zorder=5)

# "no object" label
ax_match.text(gt_x, null_y - 0.28, 'no object', ha='center', va='top',
              fontsize=14, color=NOMATCH_COLOR, fontstyle='italic',
              fontfamily='DejaVu Serif', zorder=10)

# Column labels
ax_match.text(pred_x, 4.1, 'Pred', ha='center', va='center',
              fontsize=14, fontweight='bold', color='#444444',
              fontfamily='DejaVu Serif', zorder=10)
ax_match.text(gt_x, 4.1, 'GT', ha='center', va='center',
              fontsize=14, fontweight='bold', color='#444444',
              fontfamily='DejaVu Serif', zorder=10)

# Legend: annotation at bottom
ax_match.text(0.5, -0.18,
              '1-to-1 matching, no NMS needed',
              ha='center', va='center', fontsize=14,
              fontstyle='italic', color='#333333',
              fontfamily='DejaVu Serif', zorder=10)

# ── Section arrows between panels (figure-level) ─────────────────────────────
# Arrow from pred panel to cost matrix
fig.patches.append(mpatches.FancyArrowPatch(
    (0.235, 0.50), (0.295, 0.50),
    transform=fig.transFigure,
    arrowstyle='->', mutation_scale=14,
    color='#666666', linewidth=1.5, zorder=5
))
# Arrow from cost matrix to matching panel
fig.patches.append(mpatches.FancyArrowPatch(
    (0.655, 0.50), (0.715, 0.50),
    transform=fig.transFigure,
    arrowstyle='->', mutation_scale=14,
    color='#666666', linewidth=1.5, zorder=5
))

# ── Figure-level title ────────────────────────────────────────────────────────
fig.text(0.50, 0.97,
         'Hungarian Matching Algorithm in DETR Training',
         ha='center', va='top', fontsize=16, fontweight='bold',
         fontfamily='DejaVu Serif')

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_hungarian.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'OK: {out_path}')
