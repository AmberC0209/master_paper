import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────────────────────────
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
rng = np.random.default_rng(42)

fig = plt.figure(figsize=(18, 9))
fig.patch.set_facecolor('white')

# ── 布局：left panel | divider | right panel ──────────────────────────────────
# bottom=0.28 leaves space for 3 annotation lines + formula at 0.02
ax_left  = fig.add_axes([0.03, 0.30, 0.42, 0.64])   # standard cross-attention
ax_right = fig.add_axes([0.55, 0.30, 0.42, 0.64])   # masked attention
ax_mid   = fig.add_axes([0.455, 0.46, 0.09, 0.22])  # "vs" divider (invisible)
ax_mid.axis('off')

GRID = 12   # feature map grid size

# ── helper: draw grid outline over an axes ────────────────────────────────────
def draw_grid(ax, alpha=0.25):
    for i in range(GRID + 1):
        ax.axhline(i, color='gray', lw=0.4, zorder=3, alpha=alpha)
        ax.axvline(i, color='gray', lw=0.4, zorder=3, alpha=alpha)

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT PANEL — Standard Cross-Attention
# ═══════════════════════════════════════════════════════════════════════════════
ax_left.set_xlim(0, GRID)
ax_left.set_ylim(0, GRID)
ax_left.set_aspect('equal')
ax_left.axis('off')

# 1. Attention heatmap — full map, varied intensity
attn_full = rng.uniform(0.15, 0.85, (GRID, GRID))
# add a "blob" of high attention spread across multiple regions (realistic)
for (cy, cx) in [(3, 4), (8, 9), (6, 2), (2, 9)]:
    Y, X = np.ogrid[:GRID, :GRID]
    attn_full += 0.55 * np.exp(-((Y - cy)**2 + (X - cx)**2) / 4.0)
attn_full = np.clip(attn_full, 0, 1)

ax_left.imshow(attn_full, cmap='hot', origin='lower',
               extent=[0, GRID, 0, GRID], zorder=2, alpha=0.85)
draw_grid(ax_left)

# 2. Scatter of "query positions" spread across the map
query_x = rng.uniform(0.5, GRID - 0.5, 8)
query_y = rng.uniform(0.5, GRID - 0.5, 8)
ax_left.scatter(query_x, query_y, color='red', s=55, zorder=6,
                edgecolors='white', linewidths=0.6)

# 3. Panel title & annotations
ax_left.set_title('Standard Cross-Attention', fontsize=16,
                  fontweight='bold', pad=8, color='#333333')
# annotations placed in figure coords below the left axes
fig.text(0.24, 0.275, 'Feature Map', ha='center', va='top',
         fontsize=14, color='#555555', zorder=10)
fig.text(0.24, 0.235, 'Attends to ALL positions',
         ha='center', va='top', fontsize=14,
         color='#C44E52', fontweight='bold', zorder=10)
fig.text(0.24, 0.195, 'High noise from background',
         ha='center', va='top', fontsize=14, color='#555555',
         style='italic', zorder=10)

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — Masked Attention
# ═══════════════════════════════════════════════════════════════════════════════
ax_right.set_xlim(0, GRID)
ax_right.set_ylim(0, GRID)
ax_right.set_aspect('equal')
ax_right.axis('off')

# 1. Build a binary foreground mask (irregular blob — simulates predicted mask)
Y2, X2 = np.ogrid[:GRID, :GRID]
fg_mask = (
    ((Y2 - 4.5)**2 / 9 + (X2 - 5.5)**2 / 16 < 1.0) |
    ((Y2 - 7.0)**2 / 4 + (X2 - 8.0)**2 / 9  < 1.0)
)  # shape (GRID, GRID), bool

# 2. Attention heatmap — high only inside foreground
attn_masked = rng.uniform(0.05, 0.20, (GRID, GRID))
attn_masked[fg_mask] = rng.uniform(0.55, 1.00, fg_mask.sum())
attn_masked = np.clip(attn_masked, 0, 1)

ax_right.imshow(attn_masked, cmap='hot', origin='lower',
                extent=[0, GRID, 0, GRID], zorder=2, alpha=0.85)
draw_grid(ax_right)

# 3. Overlay: foreground border (green contour proxy via Rectangle patches)
# Use a green overlay for the foreground region (semi-transparent)
fg_overlay = np.zeros((GRID, GRID, 4), dtype=float)
fg_overlay[fg_mask] = [0.33, 0.70, 0.41, 0.30]     # RGBA green, 30% alpha
fg_overlay[~fg_mask] = [0.0,  0.0,  0.0,  0.0]
ax_right.imshow(fg_overlay, origin='lower',
                extent=[0, GRID, 0, GRID], zorder=4)

# 4. Background: draw × markers at suppressed positions
bg_y, bg_x = np.where(~fg_mask)
# subsample to avoid clutter
step = 2
ax_right.scatter(bg_x[::step] + 0.5, bg_y[::step] + 0.5,
                 marker='x', color='#888888', s=18, linewidths=0.7,
                 zorder=5, alpha=0.7)

# 5. Foreground query positions
fgy, fgx = np.where(fg_mask)
idx = rng.choice(len(fgy), size=6, replace=False)
ax_right.scatter(fgx[idx] + 0.5, fgy[idx] + 0.5, color='red', s=55,
                 zorder=6, edgecolors='white', linewidths=0.6)

# 6. Legend patches
fg_patch = mpatches.Patch(facecolor='#55A868', alpha=0.6, label='Foreground (M=0)')
bg_patch = mpatches.Patch(facecolor='#888888', alpha=0.5, label='Background (M=−∞)')
ax_right.legend(handles=[fg_patch, bg_patch], loc='upper left',
                fontsize=14, framealpha=0.85, edgecolor='#cccccc')

# 7. Panel title & annotations
ax_right.set_title('Masked Attention', fontsize=16,
                   fontweight='bold', pad=8, color='#333333')
fig.text(0.76, 0.275, 'Feature Map + Predicted Mask',
         ha='center', va='top', fontsize=14, color='#555555', zorder=10)
fig.text(0.76, 0.235, 'Attends ONLY to foreground',
         ha='center', va='top', fontsize=14,
         color='#55A868', fontweight='bold', zorder=10)
fig.text(0.76, 0.195, r'Background masked: $\mathcal{M}$ = $-\infty$',
         ha='center', va='top', fontsize=14, color='#555555',
         style='italic', zorder=10)

# ═══════════════════════════════════════════════════════════════════════════════
# MIDDLE: "vs" label + bidirectional context arrow
# ═══════════════════════════════════════════════════════════════════════════════
ax_mid.text(0.5, 0.6, 'vs', ha='center', va='center',
            fontsize=16, fontweight='bold', color='#4C72B0',
            transform=ax_mid.transAxes)
ax_mid.annotate('', xy=(1.0, 0.5), xytext=(0.0, 0.5),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='<->', color='#4C72B0',
                                lw=1.5), zorder=5)

# ═══════════════════════════════════════════════════════════════════════════════
# BOTTOM: formula
# ═══════════════════════════════════════════════════════════════════════════════
formula = (r'$\mathbf{X}_{\mathrm{attn}} = \mathrm{softmax}'
           r'\!\left(\frac{QK^\top}{\sqrt{d}} + \mathcal{M}\right)V$'
           r',  $\mathcal{M}_{ij} = 0$ (foreground)  or  $-\infty$ (background)')
fig.text(0.5, 0.02, formula, ha='center', va='bottom',
         fontsize=14, color='#333333',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#F7F7F7',
                   edgecolor='#CCCCCC', alpha=0.9))

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_masked_attn.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()
print(f'OK: {out_path}')
