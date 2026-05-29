import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Global style
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 300,
})

COLORS = {
    'feat': '#4C72B0',        # blue for feature maps
    'feat_light': '#E8F4FD',  # light blue fill
    'vec': '#55A868',         # green for vectors
    'vec_light': '#EBF5EC',   # light green fill
    'op': '#DD8452',          # orange for operations
    'op_light': '#FEF3EC',    # light orange fill
    'out': '#C44E52',         # red for output
    'out_light': '#FDECEA',   # light red fill
    'border': '#2C5F8A',      # dark blue border
    'arrow': '#666666',
    'text': '#1a1a1a',
}

fig, ax = plt.subplots(figsize=(14, 15))
ax.set_xlim(0, 12)
ax.set_ylim(0, 14)
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')


def draw_rect(ax, x, y, w, h, facecolor, edgecolor, label, sublabel=None,
              fontsize=14, bold=False, radius=0.2):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                         boxstyle=f"round,pad=0.05,rounding_size={radius}",
                         linewidth=1.2,
                         edgecolor=edgecolor,
                         facecolor=facecolor,
                         zorder=3)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    if sublabel:
        ax.text(x, y + 0.10, label, ha='center', va='center',
                fontsize=fontsize, color=COLORS['text'], fontweight=weight, zorder=6)
        ax.text(x, y - 0.22, sublabel, ha='center', va='center',
                fontsize=14, color='#555555', zorder=6)
    else:
        ax.text(x, y, label, ha='center', va='center',
                fontsize=fontsize, color=COLORS['text'], fontweight=weight, zorder=6)


def arrow(ax, x1, y1, x2, y2, label=None, label_side='right'):
    """Draw an arrow between two points with optional label."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'],
                                lw=1.5, connectionstyle='arc3,rad=0'),
                zorder=5)
    if label:
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        offset_x = 0.18 if label_side == 'right' else -0.18
        ax.text(mx + offset_x, my, label, ha='left' if label_side == 'right' else 'right',
                va='center', fontsize=14, color='#555555', zorder=6)


# ── Feature pyramid widths (visual) ────────────────────────────────────────
feat_widths = [3.2, 2.4, 1.6, 1.0]   # P2 widest → P5 narrowest
feat_labels = ['P2', 'P3', 'P4', 'P5']
feat_res    = ['H/8 × W/8', 'H/16 × W/16', 'H/32 × W/32', 'H/64 × W/64']
feat_h      = 0.60
feat_y      = 12.8
xs          = [1.8, 5.8, 8.6, 10.5]   # horizontal positions (spread to avoid P2/P3 overlap)

# Section label
ax.text(6.2, 13.6, 'Multi-level Feature Maps (Shared Encoder Output)',
        ha='center', va='center', fontsize=14, color='#333333',
        fontstyle='italic')

for i, (x, fw, fl, fr) in enumerate(zip(xs, feat_widths, feat_labels, feat_res)):
    draw_rect(ax, x, feat_y, fw, feat_h,
              facecolor=COLORS['feat_light'], edgecolor=COLORS['border'],
              label=fl, sublabel=f'256 × {fr}',
              fontsize=14, bold=True)

# Channel annotation on the right
ax.annotate('', xy=(11.2, feat_y + feat_h / 2), xytext=(11.2, feat_y - feat_h / 2),
            arrowprops=dict(arrowstyle='<->', color=COLORS['border'], lw=1.5), zorder=5)
ax.text(11.35, feat_y, 'C=256', ha='left', va='center', fontsize=14, color=COLORS['border'])

# ── Arrows: Feature → GAP ───────────────────────────────────────────────────
gap_y = 11.2
for x in xs:
    arrow(ax, x, feat_y - feat_h / 2 - 0.03, x, gap_y + 0.25)

# ── GAP boxes ────────────────────────────────────────────────────────────────
for x in xs:
    draw_rect(ax, x, gap_y, 1.3, 0.50,
              facecolor=COLORS['op_light'], edgecolor=COLORS['op'],
              label='GAP', fontsize=14, bold=False)

# ── Arrows: GAP → 256-d vectors ──────────────────────────────────────────────
vec_y = 9.85
for x in xs:
    arrow(ax, x, gap_y - 0.25, x, vec_y + 0.28)

# ── 256-d vector rectangles ──────────────────────────────────────────────────
for x in xs:
    draw_rect(ax, x, vec_y, 0.55, 0.55,
              facecolor=COLORS['vec_light'], edgecolor=COLORS['vec'],
              label='256-d', fontsize=14)

# ── Concat: converging arrows then bracket ────────────────────────────────────
concat_y = 8.55
cx = 6.2   # center of concatenated vector

# Lines from each vector to concat box (orthogonal)
for x in xs:
    ax.annotate('', xy=(cx, concat_y + 0.28), xytext=(x, vec_y - 0.28),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'],
                                lw=1.5,
                                connectionstyle='angle,angleA=0,angleB=90'),
                zorder=5)

# Concat box (wide)
draw_rect(ax, cx, concat_y, 4.8, 0.56,
          facecolor=COLORS['vec_light'], edgecolor=COLORS['vec'],
          label='Concat  →  1024-d Multi-scale Feature Vector',
          fontsize=14, bold=False)

# ── Arrows: concat → FC ──────────────────────────────────────────────────────
fc_y = 7.20
arrow(ax, cx, concat_y - 0.28, cx, fc_y + 0.28)

# ── FC layer ─────────────────────────────────────────────────────────────────
draw_rect(ax, cx, fc_y, 3.8, 0.56,
          facecolor=COLORS['op_light'], edgecolor=COLORS['op'],
          label='FC Layer   (1024 → N)',
          fontsize=14, bold=False)

# ── Arrows: FC → Softmax ─────────────────────────────────────────────────────
sm_y = 5.90
arrow(ax, cx, fc_y - 0.28, cx, sm_y + 0.28)

# ── Softmax box ──────────────────────────────────────────────────────────────
draw_rect(ax, cx, sm_y, 2.8, 0.56,
          facecolor=COLORS['op_light'], edgecolor=COLORS['op'],
          label='Softmax',
          fontsize=14, bold=False)

# ── Arrow: Softmax → output ──────────────────────────────────────────────────
out_y = 4.65
arrow(ax, cx, sm_y - 0.28, cx, out_y + 0.30)

# ── Output box ───────────────────────────────────────────────────────────────
draw_rect(ax, cx, out_y, 3.8, 0.60,
          facecolor=COLORS['out_light'], edgecolor=COLORS['out'],
          label='Scene Category Prediction',
          fontsize=16, bold=True)

# ── Dimension annotations along right side ───────────────────────────────────
ann_x = 10.0
annotations = [
    (gap_y,      '4 × 256-d'),
    (vec_y,      '4 × 256-d'),
    (concat_y,   '1024-d'),
    (fc_y,       'N-d logits'),
    (sm_y,       'N-d probs'),
    (out_y,      'argmax → class'),
]
for ay, atxt in annotations:
    ax.text(ann_x, ay, atxt, ha='left', va='center',
            fontsize=14, color='#777777', zorder=6)

plt.tight_layout(pad=0.5)
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_mlvlcls.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
