"""
fig04_hybrid_retrieval.py
稀疏-稠密混合检索策略流程图
"""
import matplotlib
matplotlib.rcParams['font.family'] = ['Heiti TC', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUTPUT = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_hybrid_retrieval.png"

fig, ax = plt.subplots(figsize=(13, 7))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7)
ax.axis('off')

# Colors
BLUE    = '#4E79A7'   # BM25 branch
ORANGE  = '#F28E2B'   # Dense branch
GREEN   = '#59A14F'   # RRF merge
TEAL    = '#76B7B2'   # Output
GRAY    = '#888888'   # Input/arrows
DARKGRAY = '#333333'

def draw_box(ax, cx, cy, w, h, text, color, fontsize=9.5, textcolor='white', zorder=5):
    box = mpatches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.08", linewidth=0, facecolor=color, zorder=zorder)
    ax.add_patch(box)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize,
            color=textcolor, fontweight='bold', zorder=zorder+1, multialignment='center')

def arrow(ax, x1, y1, x2, y2, color='#555555', lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle='arc3,rad=0.0'), zorder=3)

# ── Query Input (top center) ─────────────────────────────────────────────────
draw_box(ax, 6.5, 6.3, 4.0, 0.65, '查询文本（场景关键词 + 目标类别）',
         GRAY, fontsize=10.0, zorder=5)

# Split arrow to two branches
ax.annotate('', xy=(3.0, 5.55), xytext=(5.0, 5.98),
            arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.8,
                            connectionstyle='arc3,rad=0.0'), zorder=3)
ax.annotate('', xy=(10.0, 5.55), xytext=(8.0, 5.98),
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.8,
                            connectionstyle='arc3,rad=0.0'), zorder=3)

# ── BM25 Branch (left) ───────────────────────────────────────────────────────
# Blue background panel
bm25_bg = mpatches.FancyBboxPatch((0.3, 1.5), 5.4, 4.2,
    boxstyle="round,pad=0.1", linewidth=1.5, edgecolor=BLUE,
    facecolor='#DDE8F5', zorder=1)
ax.add_patch(bm25_bg)
ax.text(3.0, 5.55, 'BM25 稀疏检索', ha='center', va='center',
        fontsize=10.5, fontweight='bold', color=BLUE, zorder=6)

draw_box(ax, 3.0, 5.0, 4.5, 0.65, '中文分词（jieba）', BLUE, fontsize=9.5, zorder=5)
arrow(ax, 3.0, 4.67, 3.0, 4.13, color=BLUE)
draw_box(ax, 3.0, 3.8, 4.5, 0.65, 'BM25 倒排索引查询\n词频-逆文档频率加权评分', BLUE, fontsize=9.0, zorder=5)
arrow(ax, 3.0, 3.47, 3.0, 2.93, color=BLUE)
draw_box(ax, 3.0, 2.6, 4.5, 0.65, '稀疏排名列表 Rank_BM25\n（精确匹配法律术语）', BLUE, fontsize=9.0, zorder=5)

# BM25 formula annotation
ax.text(3.0, 1.9,
        r'$\mathrm{BM25}(d,q)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{f(t,d)\cdot(k_1+1)}{f(t,d)+k_1(1-b+b\frac{|d|}{avgdl})}$',
        ha='center', va='center', fontsize=7.5, color=BLUE, style='italic', zorder=6)

# ── Dense Branch (right) ─────────────────────────────────────────────────────
dense_bg = mpatches.FancyBboxPatch((7.3, 1.5), 5.4, 4.2,
    boxstyle="round,pad=0.1", linewidth=1.5, edgecolor=ORANGE,
    facecolor='#FEF3E2', zorder=1)
ax.add_patch(dense_bg)
ax.text(10.0, 5.55, '稠密向量检索', ha='center', va='center',
        fontsize=10.5, fontweight='bold', color=ORANGE, zorder=6)

draw_box(ax, 10.0, 5.0, 4.5, 0.65, 'bge-large-zh-v1.5 嵌入编码\n（1024 维稠密向量）', ORANGE, fontsize=9.0, zorder=5)
arrow(ax, 10.0, 4.67, 10.0, 4.13, color=ORANGE)
draw_box(ax, 10.0, 3.8, 4.5, 0.65, 'ChromaDB HNSW 向量索引\n余弦相似度最近邻搜索', ORANGE, fontsize=9.0, zorder=5)
arrow(ax, 10.0, 3.47, 10.0, 2.93, color=ORANGE)
draw_box(ax, 10.0, 2.6, 4.5, 0.65, '稠密排名列表 Rank_Dense\n（语义等价匹配）', ORANGE, fontsize=9.0, zorder=5)

ax.text(10.0, 1.9,
        r'$\mathrm{sim}(\mathbf{q},\mathbf{d})=\frac{\mathbf{q}\cdot\mathbf{d}}{\|\mathbf{q}\|\|\mathbf{d}\|}$',
        ha='center', va='center', fontsize=8.5, color=ORANGE, style='italic', zorder=6)

# ── RRF Merge ────────────────────────────────────────────────────────────────
# Arrows from both branches to RRF
ax.annotate('', xy=(5.5, 1.0), xytext=(3.0, 2.27),
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.8,
                            connectionstyle='arc3,rad=0.1'), zorder=4)
ax.annotate('', xy=(7.5, 1.0), xytext=(10.0, 2.27),
            arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.8,
                            connectionstyle='arc3,rad=-0.1'), zorder=4)

draw_box(ax, 6.5, 0.78, 3.8, 0.7,
         'RRF 融合\n' + r'$\mathrm{RRF}(d)=\sum_{r}\frac{1}{k+\mathrm{rank}_r(d)},\ k=60$',
         GREEN, fontsize=9.0, zorder=5)

arrow(ax, 6.5, 0.43, 6.5, 0.12, color=GREEN)

# Output
draw_box(ax, 6.5, -0.15, 5.5, 0.55,
         'Top-K 融合排名 → 法律条文片段（Top-5）',
         TEAL, fontsize=9.5, zorder=5)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTPUT}")
