import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': ['Heiti TC', 'Arial Unicode MS', 'Arial', 'sans-serif'],
    'font.size': 10,
    'figure.dpi': 150,
    'axes.unicode_minus': False,
})

# 颜色常量
C_BLUE   = '#1E88E5'   # 查询文本 / 主色
C_ORANGE = '#FF8F00'   # 嵌入模型
C_GREEN  = '#43A047'   # Top-K 结果
C_DB     = '#5C6BC0'   # 向量数据库（靛蓝）
C_LIGHT_BLUE = '#BBDEFB'  # 查询向量背景
C_ARROW  = '#546E7A'   # 箭头

fig, ax = plt.subplots(figsize=(1400/150, 600/150))  # 1400×600 px @ 150dpi
ax.set_xlim(0, 14)
ax.set_ylim(0, 6)
ax.axis('off')

# ── 辅助函数 ──────────────────────────────────────────────────
def rounded_box(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.25):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f'round,pad=0,rounding_size={radius}',
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    return box

def draw_arrow(ax, x1, y1, x2, y2, label='', label_y_offset=0.22):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=C_ARROW,
                                lw=1.8, connectionstyle='arc3,rad=0'))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + label_y_offset, label,
                ha='center', va='bottom', fontsize=8,
                color=C_ARROW, style='italic')

# ══════════════════════════════════════════════════════════════
# 列 1：查询文本
# ══════════════════════════════════════════════════════════════
col1_cx = 1.1
box_w, box_h = 1.6, 1.2
box_x = col1_cx - box_w/2
box_y = 2.4
rounded_box(ax, box_x, box_y, box_w, box_h,
            fc='#E3F2FD', ec=C_BLUE, lw=2)
ax.text(col1_cx, box_y + box_h/2,
        '机场跑道附近\n禁止飞行？',
        ha='center', va='center', fontsize=10,
        color='#0D47A1', fontweight='bold', zorder=4,
        linespacing=1.5)
# 标签
ax.text(col1_cx, box_y - 0.38, '用户查询',
        ha='center', va='top', fontsize=9, color='#555555')

# ══════════════════════════════════════════════════════════════
# 列 2：嵌入模型
# ══════════════════════════════════════════════════════════════
col2_cx = 3.5
emb_w, emb_h = 1.9, 1.8
emb_x = col2_cx - emb_w/2
emb_y = 2.1
rounded_box(ax, emb_x, emb_y, emb_w, emb_h,
            fc='#FFF3E0', ec=C_ORANGE, lw=2)
ax.text(col2_cx, emb_y + emb_h/2 + 0.05,
        'paraphrase-\nmultilingual-\nMiniLM-L12-v2',
        ha='center', va='center', fontsize=9,
        color='#E65100', fontweight='bold', zorder=4,
        linespacing=1.5)
ax.text(col2_cx, emb_y + 0.18, '384维输出',
        ha='center', va='center', fontsize=8,
        color='#BF360C', style='italic', zorder=4)
# 标签
ax.text(col2_cx, emb_y - 0.38, '嵌入模型',
        ha='center', va='top', fontsize=9, color='#555555')

# ══════════════════════════════════════════════════════════════
# 列 3：查询向量（色块模拟 384 维）
# ══════════════════════════════════════════════════════════════
col3_cx = 6.1
vec_w_total = 1.4   # 整体宽度
vec_h = 1.6
vec_x0 = col3_cx - vec_w_total/2
vec_y0 = 2.2

# 背景底框
rounded_box(ax, vec_x0 - 0.05, vec_y0 - 0.05, vec_w_total + 0.1, vec_h + 0.1,
            fc=C_LIGHT_BLUE, ec=C_BLUE, lw=1.5, radius=0.15)

# 竖向色块：用 384 个极细条带模拟
np.random.seed(42)
n_bars = 80  # 视觉上代表384维，取80条便于清晰显示
bar_w = vec_w_total / n_bars
vals = np.random.rand(n_bars)
cmap = plt.cm.RdYlBu_r
for i, v in enumerate(vals):
    color = cmap(v)
    bx = vec_x0 + i * bar_w
    bar_h_i = 0.3 + v * (vec_h - 0.5)
    by = vec_y0 + (vec_h - bar_h_i) / 2
    rect = plt.Rectangle((bx, by), bar_w * 0.92, bar_h_i,
                          facecolor=color, edgecolor='none', zorder=4)
    ax.add_patch(rect)

# 标签
ax.text(col3_cx, vec_y0 - 0.38, '查询向量（384维）',
        ha='center', va='top', fontsize=9, color='#555555')

# ══════════════════════════════════════════════════════════════
# 列 4：向量数据库 ChromaDB
# ══════════════════════════════════════════════════════════════
col4_cx = 9.1
db_w, db_h = 2.0, 2.4
db_x = col4_cx - db_w/2
db_y = 1.8
rounded_box(ax, db_x, db_y, db_w, db_h,
            fc='#EDE7F6', ec=C_DB, lw=2, radius=0.3)

# 标题行
ax.text(col4_cx, db_y + db_h - 0.28, 'ChromaDB',
        ha='center', va='center', fontsize=10,
        color='#311B92', fontweight='bold', zorder=4)

# 内部横条（模拟文档向量）
np.random.seed(7)
n_rows = 6
row_h = 0.22
row_gap = 0.08
inner_w = db_w - 0.4
inner_x = db_x + 0.2
start_y = db_y + db_h - 0.62
for i in range(n_rows):
    ry = start_y - i * (row_h + row_gap)
    vals_row = np.random.rand(20)
    seg_w = inner_w / len(vals_row)
    for j, v in enumerate(vals_row):
        color = cmap(v)
        rx = inner_x + j * seg_w
        rect = plt.Rectangle((rx, ry), seg_w * 0.9, row_h,
                              facecolor=color, edgecolor='none',
                              alpha=0.85, zorder=4)
        ax.add_patch(rect)

# 文档数标注
ax.text(col4_cx, db_y + 0.22, '420 个文本块',
        ha='center', va='center', fontsize=8.5,
        color=C_DB, style='italic', zorder=5)

# 标签
ax.text(col4_cx, db_y - 0.38, '向量数据库',
        ha='center', va='top', fontsize=9, color='#555555')

# ══════════════════════════════════════════════════════════════
# 列 5：Top-K 结果
# ══════════════════════════════════════════════════════════════
col5_cx = 12.3
topk_items = [
    ('第15条：机场净空保护区…', '相似度 0.87'),
    ('第8条：禁止低空飞行区域…', '相似度 0.82'),
    ('第23条：军事管制区划定…', '相似度 0.79'),
]
item_w = 2.2
item_h = 0.58
item_gap = 0.22
total_h = len(topk_items) * item_h + (len(topk_items)-1) * item_gap
start_y5 = 3.0 - total_h/2 + total_h  # 顶部起始

for i, (title, score) in enumerate(topk_items):
    iy = start_y5 - i * (item_h + item_gap) - item_h
    ix = col5_cx - item_w/2
    # 背景
    alpha_val = 1.0 - i * 0.12
    fc_green = f'#{"".join([hex(int(c * alpha_val + 255*(1-alpha_val)))[2:].zfill(2) for c in [67, 160, 71]])}'
    rounded_box(ax, ix, iy, item_w, item_h,
                fc='#E8F5E9', ec=C_GREEN, lw=1.8, radius=0.15)
    ax.text(col5_cx, iy + item_h * 0.65, title,
            ha='center', va='center', fontsize=7.8,
            color='#1B5E20', fontweight='bold', zorder=4,
            wrap=True)
    ax.text(col5_cx, iy + item_h * 0.22, score,
            ha='center', va='center', fontsize=7.5,
            color='#2E7D32', style='italic', zorder=4)

# 标签
label_y5 = start_y5 - len(topk_items)*(item_h+item_gap) + item_gap - 0.38
ax.text(col5_cx, 1.62, 'Top-3 法律条文',
        ha='center', va='top', fontsize=9, color='#555555')

# ══════════════════════════════════════════════════════════════
# 箭头与操作标注
# ══════════════════════════════════════════════════════════════
arrow_y = 3.0

# 列1 → 列2
draw_arrow(ax, col1_cx + box_w/2, arrow_y,
               col2_cx - emb_w/2, arrow_y,
               label='编码')

# 列2 → 列3
draw_arrow(ax, col2_cx + emb_w/2, arrow_y,
               col3_cx - vec_w_total/2 - 0.05, arrow_y,
               label='')

# 列3 → 列4
draw_arrow(ax, col3_cx + vec_w_total/2 + 0.05, arrow_y,
               col4_cx - db_w/2, arrow_y,
               label='计算余弦相似度')

# 列4 → 列5
draw_arrow(ax, col4_cx + db_w/2, arrow_y,
               col5_cx - item_w/2, arrow_y,
               label='排序取 Top-K')

# ══════════════════════════════════════════════════════════════
# 图题（顶部）
# ══════════════════════════════════════════════════════════════
ax.text(7.0, 5.6, '文本嵌入与向量语义检索流水线',
        ha='center', va='center', fontsize=12,
        color='#212121', fontweight='bold')

plt.tight_layout(pad=0.3)
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_embedding_retrieval.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'OK: {out_path}')
