import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import numpy as np

# Global style
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 300,
})

# --------------------------------------------------------------------------
# Canvas setup
# --------------------------------------------------------------------------
fig_width_px = 3000
fig_height_px = 1200
dpi = 300
fig, ax = plt.subplots(figsize=(fig_width_px / dpi, fig_height_px / dpi), dpi=dpi)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# --------------------------------------------------------------------------
# Layout constants
# --------------------------------------------------------------------------
# Rows (bottom-up in data coords): row 0 = bottom row (Semantic), row 3 = top row (Fixed)
# We define in top-down order for clarity
n_rows = 4
row_h = 0.18          # height of each row band
row_gap = 0.02        # gap between rows
total_h = n_rows * (row_h + row_gap) - row_gap  # ~0.74

# Vertical positions (top of each row, counting from top of figure content)
top_margin = 0.92     # where title sits
content_top = 0.85    # top of first row band

row_tops = [content_top - i * (row_h + row_gap) for i in range(n_rows)]
# row_tops[0] = Fixed-Size, [1] = Sentence, [2] = Recursive, [3] = Semantic

# Horizontal zones
label_x0 = 0.01
label_x1 = 0.22      # right edge of label zone
viz_x0 = 0.24        # left edge of visualisation zone
viz_x1 = 0.74        # right edge of visualisation zone
note_x0 = 0.76       # left edge of note zone
note_x1 = 0.99

viz_w = viz_x1 - viz_x0
bar_h = 0.07          # height of chunk bars

# --------------------------------------------------------------------------
# Fonts (using matplotlib font with CJK fallback)
# --------------------------------------------------------------------------
# For CJK we rely on system fonts via font_properties; if unavailable we
# fall back to English-only labels.
import matplotlib.font_manager as fm

def get_cjk_font():
    """Return a FontProperties that supports CJK if available."""
    candidates = [
        'PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei',
        'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'Noto Sans SC',
        'Microsoft YaHei', 'Arial Unicode MS',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            return fm.FontProperties(family=c, size=10)
    return fm.FontProperties(size=10)  # fallback

cjk_fp = get_cjk_font()
cjk_fp_sm = fm.FontProperties(family=cjk_fp.get_family()[0], size=8.5)
cjk_fp_title = fm.FontProperties(family=cjk_fp.get_family()[0], size=13, weight='bold')

# --------------------------------------------------------------------------
# Row data
# --------------------------------------------------------------------------
rows = [
    {
        'label_cn': '固定大小分块',
        'label_en': 'Fixed-Size Chunking',
        'color': '#BBDEFB',
        'edge':  '#1565C0',
        'star': False,
        'note': '简单高效，但可能切断语义单元',
        'type': 'fixed',
    },
    {
        'label_cn': '句子级分块',
        'label_en': 'Sentence-Based Chunking',
        'color': '#C8E6C9',
        'edge':  '#2E7D32',
        'star': False,
        'note': '语义完整，短句效果差',
        'type': 'sentence',
    },
    {
        'label_cn': '递归字符分块',
        'label_en': 'Recursive Character Splitting',
        'color': '#FFE0B2',
        'edge':  '#E65100',
        'star': True,
        'note': '保留跨块上下文，本文采用',
        'type': 'recursive',
    },
    {
        'label_cn': '语义分块',
        'label_en': 'Semantic Chunking',
        'color': '#E1BEE7',
        'edge':  '#6A1B9A',
        'star': False,
        'note': '边界最优，计算开销大',
        'type': 'semantic',
    },
]

# --------------------------------------------------------------------------
# Helper: draw a single row background band
# --------------------------------------------------------------------------
def draw_row_bg(ax, row_top, color='#F9F9F9'):
    bg = mpatches.FancyBboxPatch(
        (0.005, row_top - row_h - 0.005),
        0.99, row_h + 0.01,
        boxstyle='round,pad=0.005',
        linewidth=0,
        facecolor=color,
        zorder=0,
    )
    ax.add_patch(bg)

# --------------------------------------------------------------------------
# Helper: draw the grey "source text" bar
# --------------------------------------------------------------------------
def draw_source_bar(ax, cx, cy, w, h=0.022):
    bar = mpatches.FancyBboxPatch(
        (cx, cy - h / 2), w, h,
        boxstyle='round,pad=0.003',
        linewidth=0.8,
        edgecolor='#9E9E9E',
        facecolor='#E0E0E0',
        zorder=1,
    )
    ax.add_patch(bar)

# --------------------------------------------------------------------------
# Visualisation per type
# --------------------------------------------------------------------------

def draw_fixed(ax, row_top, color, edge_color):
    cy = row_top - row_h / 2
    # Source bar (background)
    draw_source_bar(ax, viz_x0, cy + 0.02, viz_w)
    # 5 equal chunks
    n = 5
    chunk_gap = 0.008
    total_gap = chunk_gap * (n - 1)
    chunk_w = (viz_w - total_gap) / n
    for i in range(n):
        x = viz_x0 + i * (chunk_w + chunk_gap)
        rect = mpatches.FancyBboxPatch(
            (x, cy - bar_h / 2), chunk_w, bar_h,
            boxstyle='round,pad=0.003',
            linewidth=1,
            edgecolor=edge_color,
            facecolor=color,
            zorder=2,
        )
        ax.add_patch(rect)
        # chunk label
        ax.text(x + chunk_w / 2, cy, f'块{i+1}',
                ha='center', va='center', fontsize=14,
                fontproperties=cjk_fp_sm, color='#1A237E', zorder=3)


def draw_sentence(ax, row_top, color, edge_color):
    cy = row_top - row_h / 2
    draw_source_bar(ax, viz_x0, cy + 0.02, viz_w)
    # Variable-width chunks simulating sentence lengths
    ratios = [0.12, 0.22, 0.16, 0.28, 0.14, 0.08]
    chunk_gap = 0.006
    total_gap = chunk_gap * (len(ratios) - 1)
    usable = viz_w - total_gap
    labels = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']
    x = viz_x0
    for i, r in enumerate(ratios):
        w = r * usable
        rect = mpatches.FancyBboxPatch(
            (x, cy - bar_h / 2), w, bar_h,
            boxstyle='round,pad=0.003',
            linewidth=1,
            edgecolor=edge_color,
            facecolor=color,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, cy, labels[i],
                ha='center', va='center', fontsize=14,
                color='#1B5E20', zorder=3)
        x += w + chunk_gap


def draw_recursive(ax, row_top, color, edge_color):
    cy = row_top - row_h / 2
    draw_source_bar(ax, viz_x0, cy + 0.02, viz_w)
    n = 4
    overlap_ratio = 0.20
    chunk_gap = -0.0  # overlapping, so no positive gap
    base_w = viz_w / (n - overlap_ratio * (n - 1))  # so that total = viz_w accounting overlaps
    step = base_w * (1 - overlap_ratio)
    for i in range(n):
        x = viz_x0 + i * step
        # Draw main rect
        rect = mpatches.FancyBboxPatch(
            (x, cy - bar_h / 2), base_w, bar_h,
            boxstyle='round,pad=0.002',
            linewidth=1,
            edgecolor=edge_color,
            facecolor=color,
            alpha=0.85,
            zorder=2 + i,
        )
        ax.add_patch(rect)
        ax.text(x + base_w / 2, cy, f'块{i+1}',
                ha='center', va='center', fontsize=14,
                fontproperties=cjk_fp_sm, color='#BF360C', zorder=10)

    # Overlap highlight patches between consecutive chunks
    for i in range(n - 1):
        ox = viz_x0 + (i + 1) * step
        ow = base_w - step  # overlap width
        overlap_patch = mpatches.FancyBboxPatch(
            (ox, cy - bar_h / 2 - 0.002), ow, bar_h + 0.004,
            boxstyle='round,pad=0.001',
            linewidth=1.2,
            edgecolor='#FF6D00',
            facecolor='#FFCC80',
            alpha=0.6,
            zorder=20,
        )
        ax.add_patch(overlap_patch)
        # Label overlap
        ax.text(ox + ow / 2, cy - bar_h / 2 - 0.012, '重叠',
                ha='center', va='top', fontsize=14,
                fontproperties=cjk_fp_sm, color='#E65100', zorder=21)


def draw_semantic(ax, row_top, color, edge_color):
    cy = row_top - row_h / 2
    draw_source_bar(ax, viz_x0, cy + 0.02, viz_w)
    # Semantically-determined variable sizes
    ratios = [0.18, 0.32, 0.12, 0.26, 0.12]
    chunk_gap = 0.007
    total_gap = chunk_gap * (len(ratios) - 1)
    usable = viz_w - total_gap
    labels = ['语义块1', '语义块2', '语义块3', '语义块4', '语义块5']
    x = viz_x0
    for i, r in enumerate(ratios):
        w = r * usable
        rect = mpatches.FancyBboxPatch(
            (x, cy - bar_h / 2), w, bar_h,
            boxstyle='round,pad=0.003',
            linewidth=1,
            edgecolor=edge_color,
            facecolor=color,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, cy, labels[i],
                ha='center', va='center', fontsize=14,
                fontproperties=cjk_fp_sm, color='#4A148C', zorder=3)
        # Triangle marker at right boundary (except last)
        if i < len(ratios) - 1:
            tx = x + w + chunk_gap / 2
            triangle = plt.Polygon(
                [[tx - 0.005, cy + bar_h / 2 + 0.012],
                 [tx + 0.005, cy + bar_h / 2 + 0.012],
                 [tx, cy + bar_h / 2 + 0.002]],
                closed=True,
                facecolor='#7B1FA2',
                edgecolor='#4A148C',
                linewidth=0.7,
                zorder=4,
            )
            ax.add_patch(triangle)
        x += w + chunk_gap


draw_funcs = {
    'fixed': draw_fixed,
    'sentence': draw_sentence,
    'recursive': draw_recursive,
    'semantic': draw_semantic,
}

# --------------------------------------------------------------------------
# Draw all rows
# --------------------------------------------------------------------------
bg_colors = ['#F5F9FF', '#F5FFF6', '#FFF8F0', '#FAF5FF']

for i, (row, row_top, bg_c) in enumerate(zip(rows, row_tops, bg_colors)):
    # Background band
    draw_row_bg(ax, row_top, color=bg_c)

    cy = row_top - row_h / 2

    # --- Label zone ---
    # Method name in Chinese
    star_str = ' ★' if row['star'] else ''
    ax.text(label_x0 + 0.005, cy + 0.025,
            row['label_cn'] + star_str,
            ha='left', va='center', fontsize=14, fontweight='bold',
            fontproperties=fm.FontProperties(
                family=cjk_fp.get_family()[0], size=10, weight='bold'),
            color='#212121', zorder=5)
    ax.text(label_x0 + 0.005, cy - 0.008,
            row['label_en'],
            ha='left', va='center', fontsize=14,
            color='#616161', zorder=5)

    # --- Visualisation ---
    draw_funcs[row['type']](ax, row_top, row['color'], row['edge'])

    # --- Note zone ---
    # Highlight "本文采用" in the recursive row
    if row['star']:
        # Split note to bold the key part
        main_note = '保留跨块上下文，'
        highlight = '本文采用'
        ax.text(note_x0, cy + 0.01, main_note,
                ha='left', va='center', fontsize=14,
                fontproperties=cjk_fp_sm, color='#424242', zorder=5)
        ax.text(note_x0, cy - 0.018, highlight,
                ha='left', va='center', fontsize=14, fontweight='bold',
                fontproperties=fm.FontProperties(
                    family=cjk_fp.get_family()[0], size=9.5, weight='bold'),
                color='#E65100', zorder=5)
    else:
        # Wrap note if long
        ax.text(note_x0, cy, row['note'],
                ha='left', va='center', fontsize=14,
                fontproperties=cjk_fp_sm, color='#424242',
                wrap=True, zorder=5)

    # Separator line (except after last row)
    if i < n_rows - 1:
        sep_y = row_top - row_h - row_gap / 2
        ax.axhline(sep_y, xmin=0.01, xmax=0.99,
                   color='#BDBDBD', linewidth=0.7, zorder=1)

# --------------------------------------------------------------------------
# Column headers
# --------------------------------------------------------------------------
header_y = content_top + 0.025
ax.text((label_x0 + label_x1) / 2, header_y, '方法',
        ha='center', va='bottom', fontsize=14, fontweight='bold',
        fontproperties=fm.FontProperties(
            family=cjk_fp.get_family()[0], size=9, weight='bold'),
        color='#757575')
ax.text((viz_x0 + viz_x1) / 2, header_y, '分块示意',
        ha='center', va='bottom', fontsize=14, fontweight='bold',
        fontproperties=fm.FontProperties(
            family=cjk_fp.get_family()[0], size=9, weight='bold'),
        color='#757575')
ax.text((note_x0 + note_x1) / 2, header_y, '特点',
        ha='center', va='bottom', fontsize=14, fontweight='bold',
        fontproperties=fm.FontProperties(
            family=cjk_fp.get_family()[0], size=9, weight='bold'),
        color='#757575')

# Thin horizontal line under headers
ax.axhline(content_top + 0.008, xmin=0.01, xmax=0.99,
           color='#9E9E9E', linewidth=1.0, zorder=1)

# Vertical dividers
for xv in [label_x1 + 0.01, viz_x1 + 0.01]:
    ax.axvline(xv, ymin=0.06, ymax=0.92,
               color='#BDBDBD', linewidth=0.8, linestyle='--', zorder=1)

# --------------------------------------------------------------------------
# Title
# --------------------------------------------------------------------------
ax.text(0.5, top_margin, '主流文本分块策略对比',
        ha='center', va='center', fontsize=14, fontweight='bold',
        fontproperties=fm.FontProperties(
            family=cjk_fp.get_family()[0], size=14, weight='bold'),
        color='#1A237E', zorder=5)

# --------------------------------------------------------------------------
# Outer border
# --------------------------------------------------------------------------
border = mpatches.FancyBboxPatch(
    (0.005, 0.02), 0.99, 0.96,
    boxstyle='round,pad=0.005',
    linewidth=1.2,
    edgecolor='#90A4AE',
    facecolor='none',
    zorder=0,
)
ax.add_patch(border)

# --------------------------------------------------------------------------
# Save
# --------------------------------------------------------------------------
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_chunking_strategy.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
