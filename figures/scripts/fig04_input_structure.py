"""
fig04_input_structure.py
多层级遥感标注输入数据结构示意图
"""
import matplotlib
matplotlib.rcParams['font.family'] = ['Heiti TC', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUTPUT = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_input_structure.png"

fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7.5)
ax.axis('off')

# Colors
RED     = '#E15759'   # image input
BLUE    = '#4E79A7'   # detection
GREEN   = '#59A14F'   # segmentation
ORANGE  = '#F28E2B'   # scene classification
PURPLE  = '#B07AA1'   # query construction
TEAL    = '#76B7B2'   # prompt assembly
GRAY    = '#888888'

def draw_box(ax, cx, cy, w, h, lines, color, fontsize=8.8, textcolor='white', zorder=5):
    box = mpatches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.08", linewidth=0, facecolor=color, zorder=zorder)
    ax.add_patch(box)
    text = '\n'.join(lines) if isinstance(lines, list) else lines
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize,
            color=textcolor, fontweight='bold', zorder=zorder+1, multialignment='center',
            linespacing=1.4)

def code_box(ax, cx, cy, w, h, lines, color, fontsize=7.5, zorder=5):
    """Light-background code snippet box."""
    bg = mpatches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.06", linewidth=1.2,
        edgecolor=color, facecolor='#FAFAFA', zorder=zorder)
    ax.add_patch(bg)
    text = '\n'.join(lines)
    ax.text(cx - w/2 + 0.12, cy, text, ha='left', va='center', fontsize=fontsize,
            color='#333333', family='monospace', zorder=zorder+1,
            multialignment='left', linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, color='#555555', lw=1.5, rad=0.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle=f'arc3,rad={rad}'), zorder=3)

# ══════════════════════════════════════════════════════════════════════════════
# Left column: four RSCoTr outputs (+ raw image)
# ══════════════════════════════════════════════════════════════════════════════

# 0. Raw image input
draw_box(ax, 2.2, 6.9, 3.5, 0.65, ['原始遥感影像（PNG/JPG/TIF）'], RED, fontsize=9.5, zorder=5)

# 1. Object detection
draw_box(ax, 2.2, 5.5, 3.5, 0.65, ['目标检测结果（RSCoTr 检测头）'], BLUE, fontsize=9.0, zorder=5)
code_box(ax, 2.2, 4.5, 3.9, 1.3, [
    '[{"category": "plane",',
    '  "confidence": 0.93,',
    '  "bbox": [120, 45, 380, 95]},',
    ' {"category": "helicopter",',
    '  "confidence": 0.87, ...}]'
], BLUE, fontsize=7.2, zorder=5)

# 2. Segmentation
draw_box(ax, 2.2, 3.3, 3.5, 0.65, ['语义分割覆盖率（RSCoTr 分割头）'], GREEN, fontsize=9.0, zorder=5)
code_box(ax, 2.2, 2.45, 3.9, 1.2, [
    '{"Building": 8.2,',
    ' "Road": 15.6,',
    ' "Water": 0.0,',
    ' "Forest": 2.1, ...}'
], GREEN, fontsize=7.5, zorder=5)

# 3. Scene classification
draw_box(ax, 2.2, 1.5, 3.5, 0.65, ['场景分类标签（RSCoTr 分类头）'], ORANGE, fontsize=9.0, zorder=5)
code_box(ax, 2.2, 0.8, 3.9, 0.9, [
    '{"label": "Airport",',
    ' "confidence": 0.98}'
], ORANGE, fontsize=7.5, zorder=5)

# ══════════════════════════════════════════════════════════════════════════════
# Center: Unified JSON
# ══════════════════════════════════════════════════════════════════════════════
draw_box(ax, 7.0, 3.7, 3.6, 0.7, ['结构化多模态输入 JSON'], GRAY, fontsize=10.0, zorder=5)

# Arrows from three RSCoTr branches to JSON
arrow(ax, 4.15, 5.17, 5.7,  4.08, color=BLUE,   lw=1.8, rad=-0.15)
arrow(ax, 4.15, 3.3,  5.7,  3.75, color=GREEN,  lw=1.8, rad=0.0)
arrow(ax, 4.15, 1.5,  5.7,  3.38, color=ORANGE, lw=1.8, rad=0.15)

# ══════════════════════════════════════════════════════════════════════════════
# Right column: two downstream uses
# ══════════════════════════════════════════════════════════════════════════════

# Query construction
draw_box(ax, 11.5, 5.6, 4.0, 0.7, ['检索查询构造', '（场景标签 + 目标类别 + 分割主导类）'],
         PURPLE, fontsize=9.0, zorder=5)
arrow(ax, 8.8, 4.05, 9.5, 5.6, color=PURPLE, lw=1.8, rad=-0.1)

# Prompt assembly
draw_box(ax, 11.5, 2.4, 4.0, 0.7, ['提示词组装', '（标注 JSON + 检索条文 + 影像）'],
         TEAL, fontsize=9.0, zorder=5)
arrow(ax, 8.8, 3.35, 9.5, 2.4, color=TEAL, lw=1.8, rad=0.1)

# Raw image also goes directly to prompt assembly
arrow(ax, 4.15, 6.9, 9.5, 2.7, color=RED, lw=1.5, rad=-0.2)

# Downstream connections
arrow(ax, 11.5, 5.25, 11.5, 4.85, color=PURPLE, lw=1.4)
draw_box(ax, 11.5, 4.5, 4.0, 0.6, ['混合检索（BM25 + 稠密，RRF）→ Top-5 法律条文'],
         PURPLE, fontsize=8.8, zorder=5)
arrow(ax, 11.5, 4.2, 11.5, 3.8, color=TEAL, lw=1.4)

# Legend
legend_items = [
    mpatches.Patch(facecolor=RED,    label='原始影像'),
    mpatches.Patch(facecolor=BLUE,   label='目标检测'),
    mpatches.Patch(facecolor=GREEN,  label='语义分割'),
    mpatches.Patch(facecolor=ORANGE, label='场景分类'),
    mpatches.Patch(facecolor=PURPLE, label='查询与检索'),
    mpatches.Patch(facecolor=TEAL,   label='提示词组装'),
]
ax.legend(handles=legend_items, loc='upper right', fontsize=8.5,
          framealpha=0.9, ncol=2, bbox_to_anchor=(0.99, 0.99))

plt.tight_layout()
plt.savefig(OUTPUT, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTPUT}")
