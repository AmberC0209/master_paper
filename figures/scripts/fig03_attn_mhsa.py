"""
fig03_attn_mhsa.py
Self-Attention vs Multi-Head Attention comparison diagram (mechanism level).
Output: figures/fig03_attn_mhsa.png  (300 DPI, 10×5 inch)
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ── Global style ──────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 300,
})

# ── Palette ───────────────────────────────────────────────────────────────────
C_Q      = '#4C72B0'   # steel blue
C_K      = '#55A868'   # emerald green
C_V      = '#DD8452'   # warm orange
C_PROC   = '#8172B3'   # purple  – processing modules
C_OUT    = '#C44E52'   # red     – output
C_BG_L   = '#F5F8FF'   # left panel bg
C_BG_R   = '#F5FFF8'   # right panel bg
C_BORDER = '#2C5F8A'
HEAD_COLORS = ['#4C72B0', '#55A868', '#DD8452', '#8172B3']
WHITE      = '#FFFFFF'
EDGE       = '#333333'

FIG_W, FIG_H = 16, 8.6

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.set_aspect('equal')
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# ── Helper functions ──────────────────────────────────────────────────────────

def rect(ax, x, y, w, h, fc, ec=EDGE, lw=0.8, alpha=1.0, zorder=2, radius=0.12):
    """Draw a rounded rectangle."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={radius}',
        facecolor=fc, edgecolor=ec, linewidth=lw,
        alpha=alpha, zorder=zorder
    )
    ax.add_patch(box)

def label(ax, x, y, txt, fontsize=14, color='black', zorder=10, **kw):
    ax.text(x, y, txt, fontsize=fontsize, color=color, zorder=zorder,
            ha='center', va='center', **kw)

def arrow(ax, x1, y1, x2, y2, zorder=5, color='#666666', lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle='arc3,rad=0'),
                zorder=zorder)

def multi_arrow(ax, sources, target, zorder=5, color='#666666', lw=1.5):
    """Draw arrows from multiple (x,y) sources to one target (x,y)."""
    for s in sources:
        arrow(ax, s[0], s[1], target[0], target[1], zorder=zorder,
              color=color, lw=lw)

# ═══════════════════════════════════════════════════════════════════════════════
# LEFT PANEL  –  Scaled Dot-Product Attention   (x: 0 → 4.0)
# ═══════════════════════════════════════════════════════════════════════════════
L_MID  = 2.0   # x-centre of left panel
L_X0   = 0.25  # left edge of panel content

# Background panel
rect(ax, 0.12, 0.25, 3.86, 4.85, C_BG_L, ec='#AABBD0', lw=1.0,
     alpha=0.55, zorder=0, radius=0.18)

# ── Panel title ───────────────────────────────────────────────────────────────
label(ax, L_MID, 4.98, 'Scaled Dot-Product Attention',
      fontsize=14, fontweight='bold', color=C_BORDER)

# ── Row heights (bottom-up) ───────────────────────────────────────────────────
BW, BH = 0.78, 0.38   # box width, height
GAP    = 0.32          # gap between adjacent input boxes (≥ BW/3 ≈ 0.26)

# Row 1  — Input boxes Q K V   (y bottom edge)
Y_IN   = 0.50
Y_IN_C = Y_IN + BH / 2   # centre

# Place Q, K, V symmetrically: total span = 3*BW + 2*GAP, centred at L_MID
TOTAL_IN = 3 * BW + 2 * GAP
X_Q = L_MID - TOTAL_IN / 2
X_K = X_Q + BW + GAP
X_V = X_K + BW + GAP

for (xb, lbl, fc) in [(X_Q, 'Q', C_Q), (X_K, 'K', C_K), (X_V, 'V', C_V)]:
    rect(ax, xb, Y_IN, BW, BH, fc, lw=1.0, zorder=3)
    label(ax, xb + BW/2, Y_IN_C, lbl, fontsize=14, color=WHITE,
          fontweight='bold', zorder=10)

# Row 2  — MatMul (Q,K)
Y_MM1   = 1.28
Y_MM1_C = Y_MM1 + BH / 2
MM1_W   = 1.20
MM1_X   = L_MID - MM1_W / 2
rect(ax, MM1_X, Y_MM1, MM1_W, BH, C_PROC, zorder=3)
label(ax, L_MID, Y_MM1_C, 'MatMul', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# Row 3  — Scale
Y_SC   = 1.96
Y_SC_C = Y_SC + BH / 2
SC_W   = 1.20
SC_X   = L_MID - SC_W / 2
rect(ax, SC_X, Y_SC, SC_W, BH, C_PROC, zorder=3)
label(ax, L_MID, Y_SC_C, r'Scale  ($\div\sqrt{d_k}$)', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# Row 4  — Softmax
Y_SM   = 2.64
Y_SM_C = Y_SM + BH / 2
SM_W   = 1.20
SM_X   = L_MID - SM_W / 2
rect(ax, SM_X, Y_SM, SM_W, BH, C_PROC, zorder=3)
label(ax, L_MID, Y_SM_C, 'Softmax', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# Row 5  — MatMul (attn, V)
Y_MM2   = 3.32
Y_MM2_C = Y_MM2 + BH / 2
MM2_W   = 1.20
MM2_X   = L_MID - MM2_W / 2
rect(ax, MM2_X, Y_MM2, MM2_W, BH, C_PROC, zorder=3)
label(ax, L_MID, Y_MM2_C, 'MatMul', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# Row 6  — Output
Y_OUT   = 4.10
Y_OUT_C = Y_OUT + BH / 2
OUT_W   = 1.40
OUT_X   = L_MID - OUT_W / 2
rect(ax, OUT_X, Y_OUT, OUT_W, BH, C_OUT, zorder=3)
label(ax, L_MID, Y_OUT_C, 'Attention Output', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# ── Arrows  (left panel) ──────────────────────────────────────────────────────
# Q → MatMul1 (orthogonal: horizontal then vertical)
ax.annotate('', xy=(MM1_X + MM1_W*0.25, Y_MM1), xytext=(X_Q + BW/2, Y_IN + BH),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'),
            zorder=5)
# K → MatMul1 (orthogonal: horizontal then vertical)
ax.annotate('', xy=(MM1_X + MM1_W*0.75, Y_MM1), xytext=(X_K + BW/2, Y_IN + BH),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'),
            zorder=5)
# MatMul1 → Scale
arrow(ax, L_MID, Y_MM1 + BH, L_MID, Y_SC, lw=1.5)
# Scale → Softmax
arrow(ax, L_MID, Y_SC + BH, L_MID, Y_SM, lw=1.5)
# Softmax → MatMul2 (orthogonal)
ax.annotate('', xy=(MM2_X + MM2_W*0.30, Y_MM2), xytext=(L_MID, Y_SM + BH),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5,
                            connectionstyle='angle,angleA=0,angleB=90'),
            zorder=5)
# V — long branch right → MatMul2 (orthogonal: vertical then horizontal)
V_CX = X_V + BW/2
ax.annotate('', xy=(MM2_X + MM2_W*0.72, Y_MM2),
            xytext=(V_CX, Y_IN + BH),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5,
                            connectionstyle='angle,angleA=90,angleB=0'),
            zorder=5)
# MatMul2 → Output
arrow(ax, L_MID, Y_MM2 + BH, L_MID, Y_OUT, lw=1.5)

# ── Formula annotation ────────────────────────────────────────────────────────
label(ax, L_MID + 1.45, 3.0,
      r'$\mathrm{softmax}\!\left(\dfrac{QK^T}{\sqrt{d_k}}\right)\!V$',
      fontsize=14, color='#333333', zorder=10)

# ═══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL  –  Multi-Head Attention   (x: 4.2 → 10.0)
# ═══════════════════════════════════════════════════════════════════════════════
R_X0   = 4.15
R_W    = 5.72
R_MID  = R_X0 + R_W / 2   # ≈ 7.01

# Background panel
rect(ax, R_X0, 0.25, R_W, 4.85, C_BG_R, ec='#AAD0AA', lw=1.0,
     alpha=0.55, zorder=0, radius=0.18)

# Panel title
label(ax, R_MID, 4.98, 'Multi-Head Attention',
      fontsize=14, fontweight='bold', color='#285A28')

# ── Right panel geometry ──────────────────────────────────────────────────────
N_HEADS = 4
H_W     = 0.55   # head column width
H_GAP   = 0.18   # gap between head columns
TOTAL_H = N_HEADS * H_W + (N_HEADS - 1) * H_GAP   # ≈ 2.74
H_X0    = R_MID - TOTAL_H / 2                      # leftmost head x

def head_cx(i):
    return H_X0 + i * (H_W + H_GAP) + H_W / 2

# ── Input Q K V  (right) ─────────────────────────────────────────────────────
IN_W  = 0.55
IN_H  = 0.33
IN_Y  = 0.50
IN_CY = IN_Y + IN_H / 2

X_RQ = R_MID - IN_W * 1.5 - 0.14
X_RK = R_MID - IN_W / 2
X_RV = R_MID + IN_W / 2 + 0.14

for (xb, lbl, fc) in [(X_RQ, 'Q', C_Q), (X_RK, 'K', C_K), (X_RV, 'V', C_V)]:
    rect(ax, xb, IN_Y, IN_W, IN_H, fc, lw=1.0, zorder=3)
    label(ax, xb + IN_W/2, IN_CY, lbl, fontsize=14, color=WHITE,
          fontweight='bold', zorder=10)

# ── Linear projection boxes (per head) ───────────────────────────────────────
LIN_W = H_W
LIN_H = 0.28
LIN_Y = 1.28
LIN_CY = LIN_Y + LIN_H / 2

for i in range(N_HEADS):
    fc = HEAD_COLORS[i]
    cx = head_cx(i)
    rect(ax, cx - LIN_W/2, LIN_Y, LIN_W, LIN_H, fc, alpha=0.85, zorder=3)
    label(ax, cx, LIN_CY, 'Linear', fontsize=14, color=WHITE,
          fontweight='bold', zorder=10)

# ── Scaled Dot-Product Attention icons (per head) ─────────────────────────────
SDPA_W = H_W
SDPA_H = 0.30
SDPA_Y = 1.85
SDPA_CY = SDPA_Y + SDPA_H / 2

for i in range(N_HEADS):
    fc = HEAD_COLORS[i]
    cx = head_cx(i)
    rect(ax, cx - SDPA_W/2, SDPA_Y, SDPA_W, SDPA_H, fc,
         alpha=0.65, zorder=3, radius=0.06)
    label(ax, cx, SDPA_CY, 'Attn', fontsize=14, color='#111111',
          fontweight='bold', zorder=10)

# ── Dashed group box for heads ────────────────────────────────────────────────
GRP_PAD = 0.12
grp_x = H_X0 - GRP_PAD
grp_y = LIN_Y - GRP_PAD
grp_w = TOTAL_H + GRP_PAD * 2
grp_h = (SDPA_Y + SDPA_H) - LIN_Y + GRP_PAD * 2
box_grp = FancyBboxPatch(
    (grp_x, grp_y), grp_w, grp_h,
    boxstyle='round,pad=0,rounding_size=0.10',
    facecolor='none', edgecolor='#888888',
    linewidth=0.9, linestyle='--', zorder=4
)
ax.add_patch(box_grp)
# Label inside top of group box
ax.text(grp_x + grp_w / 2, grp_y + grp_h + 0.04,
        'head$_1$, head$_2$, ..., head$_h$',
        fontsize=14, color='#444444', ha='center', va='bottom', zorder=10)

# ── Concat ────────────────────────────────────────────────────────────────────
CONCAT_W = TOTAL_H * 0.90
CONCAT_H = 0.30
CONCAT_Y = 2.50
CONCAT_CY = CONCAT_Y + CONCAT_H / 2
CONCAT_X  = R_MID - CONCAT_W / 2

rect(ax, CONCAT_X, CONCAT_Y, CONCAT_W, CONCAT_H, C_PROC, zorder=3)
label(ax, R_MID, CONCAT_CY, 'Concat', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# ── Final Linear ──────────────────────────────────────────────────────────────
FLIN_W = 1.40
FLIN_H = 0.30
FLIN_Y = 3.12
FLIN_CY = FLIN_Y + FLIN_H / 2
FLIN_X  = R_MID - FLIN_W / 2

rect(ax, FLIN_X, FLIN_Y, FLIN_W, FLIN_H, C_PROC, zorder=3)
label(ax, R_MID, FLIN_CY, 'Linear  ($W^O$)', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# ── Multi-Head Output ─────────────────────────────────────────────────────────
MOUT_W = 1.55
MOUT_H = 0.33
MOUT_Y = 3.90
MOUT_CY = MOUT_Y + MOUT_H / 2
MOUT_X  = R_MID - MOUT_W / 2

rect(ax, MOUT_X, MOUT_Y, MOUT_W, MOUT_H, C_OUT, zorder=3)
label(ax, R_MID, MOUT_CY, 'Multi-Head Output', fontsize=14, color=WHITE,
      fontweight='bold', zorder=10)

# ── Arrows  (right panel) ─────────────────────────────────────────────────────
# Input Q/K/V → Linear boxes (fan-out, orthogonal)
for i in range(N_HEADS):
    cx = head_cx(i)
    for (xb, lbl, fc) in [(X_RQ, 'Q', C_Q), (X_RK, 'K', C_K), (X_RV, 'V', C_V)]:
        src_x = xb + IN_W / 2
        ax.annotate('', xy=(cx, LIN_Y),
                    xytext=(src_x, IN_Y + IN_H),
                    arrowprops=dict(arrowstyle='->', color='#888888', lw=0.6,
                                    connectionstyle='angle,angleA=0,angleB=90'),
                    zorder=5)

# Linear → Attn (per head)
for i in range(N_HEADS):
    cx = head_cx(i)
    arrow(ax, cx, LIN_Y + LIN_H, cx, SDPA_Y, lw=1.5)

# Attn → Concat (orthogonal)
for i in range(N_HEADS):
    cx = head_cx(i)
    ax.annotate('', xy=(CONCAT_X + CONCAT_W * (i + 0.5) / N_HEADS, CONCAT_Y),
                xytext=(cx, SDPA_Y + SDPA_H),
                arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5,
                                connectionstyle='angle,angleA=0,angleB=90'),
                zorder=5)

# Concat → Linear
arrow(ax, R_MID, CONCAT_Y + CONCAT_H, R_MID, FLIN_Y, lw=1.5)

# Linear → Output
arrow(ax, R_MID, FLIN_Y + FLIN_H, R_MID, MOUT_Y, lw=1.5)

# ── Formula annotation (right) ────────────────────────────────────────────────
ax.text(R_MID, 0.10,
        r'$\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O$',
        fontsize=14, color='#333333', ha='center', va='bottom', zorder=10)

# ═══════════════════════════════════════════════════════════════════════════════
# Vertical separator
# ═══════════════════════════════════════════════════════════════════════════════
ax.plot([4.05, 4.05], [0.22, 5.16], color='#BBBBBB', lw=1.2, zorder=1, ls='--')

# ═══════════════════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════════════════
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_attn_mhsa.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
