import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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
    'axes.titlesize': 16,
    'legend.fontsize': 14,
    'figure.dpi': 300,
})

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']
C_BLUE   = '#4C72B0'
C_ORANGE = '#DD8452'
C_GREEN  = '#55A868'
C_RED    = '#C44E52'
C_PURPLE = '#8172B3'
C_LIGHT_BLUE = '#D0E4F7'
C_LIGHT_GREEN = '#D5EDD9'
C_LIGHT_ORANGE = '#FAE5D3'
C_LIGHT_RED   = '#F5D5D5'
C_LIGHT_PURPLE = '#E8E0F0'
C_GRAY   = '#888888'

fig, axes = plt.subplots(1, 3, figsize=(20, 8))
fig.patch.set_facecolor('white')

# Remove grid from all axes
for ax in axes:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor('white')

# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def draw_box(ax, x, y, w, h, label, sublabel=None,
             fc='#E8F4FD', ec='#2C5F8A', lw=1.2,
             fontsize=14, subsize=12, dashed=False,
             label_color='black'):
    ls = (0, (5, 4)) if dashed else 'solid'
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.01",
                          facecolor=fc, edgecolor=ec,
                          linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(rect)
    cy = y + h / 2 + (0.025 if sublabel else 0)
    ax.text(x + w / 2, cy, label,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=label_color, zorder=10)
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.045, sublabel,
                ha='center', va='center', fontsize=subsize,
                color='#444444', zorder=10, style='italic')

def draw_arrow(ax, x0, y0, x1, y1, color='#666666', lw=1.5,
               dashed=False, zorder=5):
    ls = '--' if dashed else '-'
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, linestyle=ls),
                zorder=zorder)

def panel_title(ax, title, subtitle, color):
    ax.text(0.5, 0.97, title,
            ha='center', va='top', fontsize=16,
            fontweight='bold', color=color, zorder=10,
            transform=ax.transAxes)
    ax.text(0.5, 0.90, subtitle,
            ha='center', va='top', fontsize=14,
            color='#555555', zorder=10, transform=ax.transAxes)

def panel_border(ax, color, label):
    rect = FancyBboxPatch((0.01, 0.01), 0.98, 0.98,
                          boxstyle="round,pad=0.01",
                          facecolor='none', edgecolor=color,
                          linewidth=1.8, linestyle=(0,(7,4)), zorder=1,
                          transform=ax.transAxes, clip_on=False)
    ax.add_patch(rect)

def note_text(ax, x, y, text, color='#333333', size=14, ha='center'):
    ax.text(x, y, text, ha=ha, va='center', fontsize=size,
            color=color, zorder=10,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFFDE7',
                      edgecolor='#BDBDBD', lw=0.8, alpha=0.9))

# ===============================================================
# Panel 1: DeNoising Training
# ===============================================================
ax1 = axes[0]
panel_border(ax1, C_ORANGE, '')
panel_title(ax1, 'Panel (1)  DeNoising Training',
            'Accelerates convergence', C_ORANGE)

# GT boxes (green)
draw_box(ax1, 0.12, 0.73, 0.35, 0.10, 'GT Box 1',
         fc=C_LIGHT_GREEN, ec=C_GREEN, lw=1.4)
draw_box(ax1, 0.53, 0.73, 0.35, 0.10, 'GT Box 2',
         fc=C_LIGHT_GREEN, ec=C_GREEN, lw=1.4)
ax1.text(0.5, 0.86, 'Ground Truth Boxes', ha='center', va='center',
         fontsize=14, color=C_GREEN, fontweight='bold', zorder=10)

# Noise arrow down
draw_arrow(ax1, 0.5, 0.73, 0.5, 0.625, color=C_ORANGE, lw=1.5)
ax1.text(0.5, 0.655, 'Add Noise:  Δcls,  Δbbox',
         ha='center', va='center', fontsize=14,
         color=C_ORANGE, fontweight='bold', zorder=10,
         bbox=dict(boxstyle='round,pad=0.15', facecolor='#FFF3E0',
                   edgecolor=C_ORANGE, lw=1.0))

# DN Queries (dashed orange)
draw_box(ax1, 0.12, 0.46, 0.76, 0.11, 'DN Queries  (noisy)',
         fc='#FFF8F0', ec=C_ORANGE, lw=1.5, dashed=True, fontsize=14)

# Arrow to decoder
draw_arrow(ax1, 0.5, 0.46, 0.5, 0.365, color=C_BLUE, lw=1.4)

# Decoder
draw_box(ax1, 0.12, 0.25, 0.76, 0.11, 'Transformer Decoder',
         sublabel='(shared with object queries)',
         fc=C_LIGHT_BLUE, ec=C_BLUE, lw=1.4, fontsize=14, subsize=12)

# Attn mask note
ax1.annotate('Attention mask\nisolates DN from\nobject queries',
             xy=(0.88, 0.305), xytext=(0.88, 0.305),
             fontsize=14, color=C_PURPLE, ha='left', va='center',
             zorder=10)

# Arrow to supervision
draw_arrow(ax1, 0.5, 0.25, 0.5, 0.165, color=C_RED, lw=1.4)

# Supervision box
draw_box(ax1, 0.15, 0.09, 0.70, 0.10, 'Direct Supervision  L_DN  ← GT',
         fc=C_LIGHT_RED, ec=C_RED, lw=1.4, fontsize=14)

# ===============================================================
# Panel 2: Two-Stage Anchor Init
# ===============================================================
ax2 = axes[1]
panel_border(ax2, C_BLUE, '')
panel_title(ax2, 'Panel (2)  Two-Stage Anchor Init',
            'Better query initialization', C_BLUE)

# Encoder feature map (grid visual)
fm_x, fm_y, fm_w, fm_h = 0.08, 0.62, 0.42, 0.22
rect_fm = FancyBboxPatch((fm_x, fm_y), fm_w, fm_h,
                         boxstyle="round,pad=0.01",
                         facecolor='#EEF2FF', edgecolor=C_BLUE,
                         linewidth=1.4, zorder=3)
ax2.add_patch(rect_fm)
ax2.text(fm_x + fm_w/2, fm_y + fm_h/2 + 0.03, 'Encoder Output',
         ha='center', va='center', fontsize=14, fontweight='bold',
         color=C_BLUE, zorder=10)
ax2.text(fm_x + fm_w/2, fm_y + fm_h/2 - 0.03, 'Feature Map',
         ha='center', va='center', fontsize=14, color='#444444', zorder=10)

# Draw small grid inside feature map
for gi in range(4):
    for gj in range(3):
        gx = fm_x + 0.04 + gi * 0.085
        gy = fm_y + 0.07 + gj * 0.045
        c = C_ORANGE if (gi == 1 and gj == 1) or (gi == 2 and gj == 2) else '#C5D8F0'
        rect_g = plt.Rectangle((gx, gy), 0.06, 0.032,
                               facecolor=c, edgecolor='#7FA8D0', lw=0.6, zorder=4)
        ax2.add_patch(rect_g)

# Select top-k label
ax2.text(fm_x + fm_w/2, fm_y - 0.04, 'Select top-k regions',
         ha='center', va='center', fontsize=14,
         color=C_ORANGE, fontweight='bold', zorder=10,
         bbox=dict(boxstyle='round,pad=0.15', facecolor='#FFF3E0',
                   edgecolor=C_ORANGE, lw=0.9))
draw_arrow(ax2, fm_x + fm_w/2, fm_y, fm_x + fm_w/2, 0.53, color=C_ORANGE, lw=1.5)

# Anchor-based init box
draw_box(ax2, 0.08, 0.40, 0.42, 0.12, 'Anchor-based Init',
         sublabel='(DINO)',
         fc='#FFF3E0', ec=C_ORANGE, lw=1.4, fontsize=14)
draw_arrow(ax2, 0.29, 0.40, 0.29, 0.30, color=C_BLUE, lw=1.4)

# vs: Random init (DETR) — dashed
draw_box(ax2, 0.55, 0.40, 0.38, 0.12, 'Random Init',
         sublabel='(DETR baseline)',
         fc='#F5F5F5', ec=C_GRAY, lw=1.2, dashed=True,
         fontsize=14, label_color=C_GRAY)
ax2.text(0.495, 0.46, 'vs', ha='center', va='center',
         fontsize=14, fontweight='bold', color='#888888', zorder=10)
draw_arrow(ax2, 0.735, 0.40, 0.735, 0.30, color=C_GRAY, lw=1.2, dashed=True)

# Decoder queries
draw_box(ax2, 0.08, 0.18, 0.42, 0.11, 'Decoder Object Queries',
         sublabel='(position-aware)',
         fc=C_LIGHT_BLUE, ec=C_BLUE, lw=1.4, fontsize=14)
draw_box(ax2, 0.55, 0.18, 0.38, 0.11, 'Decoder Object Queries',
         sublabel='(random)',
         fc='#F0F0F0', ec=C_GRAY, lw=1.2, dashed=True,
         fontsize=14, label_color=C_GRAY)

# Quality annotation
note_text(ax2, 0.50, 0.08,
          'Anchor-based init\n→ faster convergence,\nhigher AP', size=7.5)

# ===============================================================
# Panel 3: Iterative Box Refinement
# ===============================================================
ax3 = axes[2]
panel_border(ax3, C_GREEN, '')
panel_title(ax3, 'Panel (3)  Iterative Box Refinement',
            'Layer-by-layer refinement', C_GREEN)

n_layers = 6
layer_labels = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6']
# Box error decreases: large → small, red → green
errors = [0.22, 0.17, 0.12, 0.08, 0.05, 0.02]
# Color interpolation: red → green
def lerp_color(t):
    r = int(196 - t * (196 - 85))
    g = int(78  + t * (168 - 78))
    b = int(78  + t * (104 - 78))
    return '#{:02X}{:02X}{:02X}'.format(r, g, b)

layer_y_positions = np.linspace(0.85, 0.18, n_layers)
box_center_x = 0.50

for i, (ly, label, err) in enumerate(
        zip(layer_y_positions, layer_labels, errors)):
    t = i / (n_layers - 1)
    col = lerp_color(t)
    bw = 0.08 + err * 1.2
    bh = 0.055 + err * 0.9

    # Decoder layer label (left)
    ax3.text(0.13, ly, label, ha='center', va='center',
             fontsize=14, fontweight='bold', color=C_BLUE, zorder=10,
             bbox=dict(boxstyle='round,pad=0.25', facecolor=C_LIGHT_BLUE,
                       edgecolor=C_BLUE, lw=0.9))

    # Predicted bounding box
    bx = box_center_x - bw / 2
    by = ly - bh / 2
    rect_b = FancyBboxPatch((bx, by), bw, bh,
                            boxstyle="round,pad=0.005",
                            facecolor='none', edgecolor=col,
                            linewidth=2.0 - i * 0.15, zorder=4)
    ax3.add_patch(rect_b)

    # GT box (thin green, always same size)
    gt_w, gt_h = 0.12, 0.065
    gt_rect = plt.Rectangle((box_center_x - gt_w/2, ly - gt_h/2),
                             gt_w, gt_h, fill=False,
                             edgecolor=C_GREEN, lw=1.0,
                             linestyle='--', zorder=3)
    ax3.add_patch(gt_rect)

    # Arrow between layers
    if i < n_layers - 1:
        next_ly = layer_y_positions[i + 1]
        draw_arrow(ax3, 0.13, ly - 0.035, 0.13, next_ly + 0.035,
                   color=C_BLUE, lw=1.5)

# "Refine at each layer" annotation
ax3.annotate('', xy=(0.82, layer_y_positions[-1]),
             xytext=(0.82, layer_y_positions[0]),
             arrowprops=dict(arrowstyle='->', color=C_GREEN,
                             lw=1.5, connectionstyle='arc3,rad=0.0'),
             zorder=5)
ax3.text(0.90, (layer_y_positions[0] + layer_y_positions[-1]) / 2,
         'Refine\nat each\nlayer',
         ha='center', va='center', fontsize=14,
         color=C_GREEN, fontweight='bold', zorder=10)

# Legend for boxes
ax3.plot([], [], color=lerp_color(0.0), lw=2, label='Early layer (coarse)')
ax3.plot([], [], color=lerp_color(1.0), lw=2, label='Final layer (precise)')
ax3.plot([], [], color=C_GREEN, lw=1.0, linestyle='--', label='GT box')
leg = ax3.legend(loc='lower center', fontsize=14,
                 frameon=True, ncol=1,
                 bbox_to_anchor=(0.5, 0.0),
                 handlelength=1.5)
leg.get_frame().set_edgecolor('#CCCCCC')
leg.get_frame().set_facecolor('white')

# ---------------------------------------------------------------
# Overall title
# ---------------------------------------------------------------
fig.suptitle('DINO: Three Key Improvements', fontsize=18,
             fontweight='bold', y=1.01, color='#1A1A1A')

plt.tight_layout(pad=1.2)

out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_dino_improvements.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
