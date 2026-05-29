"""
fig04_framework_overview.py
方法整体框架图：离线构建 + 在线推理两阶段
"""
import matplotlib
matplotlib.rcParams['font.family'] = ['Heiti TC', 'Times New Roman']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

OUTPUT = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_framework_overview.png"

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis('off')

# Color palette
OFFLINE_BG = '#DDE8F5'   # light blue for offline stage background
ONLINE_BG  = '#FEF3E2'   # light orange for online stage background
OFFLINE_BOX = '#4E79A7'  # blue
ONLINE_BOX  = '#F28E2B'  # orange
MID_BOX     = '#59A14F'  # green (shared knowledge base)
OUT_BOX     = '#76B7B2'  # teal for output
TEXT_COL    = 'white'
ARROW_COL   = '#555555'

# ── Background panels ────────────────────────────────────────────────────────
offline_bg = mpatches.FancyBboxPatch((0.3, 3.8), 6.0, 4.8,
    boxstyle="round,pad=0.1", linewidth=1.5,
    edgecolor='#4E79A7', facecolor=OFFLINE_BG, zorder=1)
online_bg = mpatches.FancyBboxPatch((7.2, 0.4), 6.2, 8.2,
    boxstyle="round,pad=0.1", linewidth=1.5,
    edgecolor='#F28E2B', facecolor=ONLINE_BG, zorder=1)
ax.add_patch(offline_bg)
ax.add_patch(online_bg)

ax.text(3.3, 8.45, '离线构建阶段', ha='center', va='center',
        fontsize=12, fontweight='bold', color='#4E79A7', zorder=6)
ax.text(10.3, 8.45, '在线推理阶段', ha='center', va='center',
        fontsize=12, fontweight='bold', color='#F28E2B', zorder=6)

# Helper function to draw rounded box
def draw_box(ax, cx, cy, w, h, text, color, fontsize=9.5, zorder=5, textcolor='white'):
    box = mpatches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.08", linewidth=0,
        facecolor=color, zorder=zorder)
    ax.add_patch(box)
    ax.text(cx, cy, text, ha='center', va='center',
            fontsize=fontsize, color=textcolor, fontweight='bold', zorder=zorder+1,
            wrap=True, multialignment='center')

def draw_arrow(ax, x1, y1, x2, y2, zorder=3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=ARROW_COL,
                                lw=1.5, connectionstyle='arc3,rad=0.0'),
                zorder=zorder)

# ── OFFLINE stage boxes (left column) ────────────────────────────────────────
# Input: 法规PDF文档
draw_box(ax, 3.3, 8.0, 4.5, 0.55, '无人机管制法规 PDF（8部）',
         '#6A8EAE', fontsize=9.5, zorder=5)

draw_arrow(ax, 3.3, 7.72, 3.3, 7.18)

draw_box(ax, 3.3, 6.9, 4.5, 0.55, '文档解析与清洗\n(PyPDFLoader + 正则过滤)',
         OFFLINE_BOX, fontsize=9.0, zorder=5)

draw_arrow(ax, 3.3, 6.62, 3.3, 6.08)

draw_box(ax, 3.3, 5.8, 4.5, 0.55, '递归字符分块\n(chunk_size=1000, overlap=200)',
         OFFLINE_BOX, fontsize=9.0, zorder=5)

draw_arrow(ax, 3.3, 5.52, 3.3, 4.98)

draw_box(ax, 3.3, 4.7, 4.5, 0.55, 'bge-large-zh-v1.5 嵌入编码（1024 维）',
         OFFLINE_BOX, fontsize=9.0, zorder=5)

# Two index branches after embedding
draw_arrow(ax, 2.3, 4.42, 2.3, 3.98)
draw_arrow(ax, 4.3, 4.42, 4.3, 3.98)

draw_box(ax, 2.3, 3.7, 2.1, 0.55, 'BM25\n倒排索引', OFFLINE_BOX, fontsize=9.0, zorder=5)
draw_box(ax, 4.3, 3.7, 2.1, 0.55, 'ChromaDB\n向量索引(HNSW)', OFFLINE_BOX, fontsize=9.0, zorder=5)

# Arrow connecting offline to online (horizontal, center)
ax.annotate('', xy=(7.2, 3.3), xytext=(5.4, 3.3),
            arrowprops=dict(arrowstyle='->', color='#59A14F', lw=2.0,
                            connectionstyle='arc3,rad=0.0'), zorder=4)
ax.text(6.3, 3.45, '混合检索库', ha='center', va='bottom',
        fontsize=8.5, color='#59A14F', fontweight='bold', zorder=6)

# ── ONLINE stage boxes (right column) ────────────────────────────────────────
# Top: Two inputs
draw_box(ax, 8.5, 8.0, 2.3, 0.6, '遥感影像', '#E15759', fontsize=9.5, zorder=5)
draw_box(ax, 11.5, 8.0, 3.0, 0.6, 'RSCoTr 三类标注\n(检测/分割/场景分类)', '#E15759', fontsize=9.0, zorder=5)

# Both inputs converge to query construction
draw_arrow(ax, 11.5, 7.70, 11.5, 7.16)
draw_arrow(ax, 8.5,  7.70, 10.3, 7.16)

draw_box(ax, 10.3, 6.9, 5.5, 0.55, '查询构造（场景标签 + 检测类别 + 分割主导类）',
         ONLINE_BOX, fontsize=9.0, zorder=5)

draw_arrow(ax, 10.3, 6.62, 10.3, 6.08)

# Hybrid retrieval (receives arrow from offline)
draw_box(ax, 10.3, 5.8, 5.5, 0.55,
         'BM25 + 稠密向量混合检索（RRF 融合）→ Top-5 法律条文',
         MID_BOX, fontsize=9.0, zorder=5)

# Connect the offline knowledge base arrow to here
ax.annotate('', xy=(7.55, 5.8), xytext=(7.2, 3.3),
            arrowprops=dict(arrowstyle='->', color='#59A14F', lw=1.5,
                            connectionstyle='arc3,rad=0.3'), zorder=4)

draw_arrow(ax, 10.3, 5.52, 10.3, 4.98)

draw_box(ax, 10.3, 4.7, 5.5, 0.55,
         '多模态提示词组装（影像 + 标注 + 法律条文）',
         ONLINE_BOX, fontsize=9.0, zorder=5)

draw_arrow(ax, 10.3, 4.42, 10.3, 3.88)

draw_box(ax, 10.3, 3.6, 5.5, 0.70,
         '多模态大模型推理\nGPT-4o / Claude 3.5 Sonnet / Gemini Pro Vision',
         ONLINE_BOX, fontsize=9.0, zorder=5)

draw_arrow(ax, 10.3, 3.25, 10.3, 2.71)

draw_box(ax, 10.3, 2.42, 5.5, 0.55,
         '结构化 JSON 输出（is_nfz / risk_type / evidence / confidence）',
         OUT_BOX, fontsize=9.0, zorder=5)

# ── Legend ───────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=OFFLINE_BOX, label='离线处理模块'),
    mpatches.Patch(facecolor='#6A8EAE', label='知识输入'),
    mpatches.Patch(facecolor=MID_BOX,    label='混合检索'),
    mpatches.Patch(facecolor='#E15759',  label='在线输入'),
    mpatches.Patch(facecolor=ONLINE_BOX, label='在线处理模块'),
    mpatches.Patch(facecolor=OUT_BOX,    label='输出结果'),
]
ax.legend(handles=legend_items, loc='lower left', fontsize=8.5,
          framealpha=0.9, ncol=3, bbox_to_anchor=(0.02, 0.01))

plt.tight_layout()
plt.savefig(OUTPUT, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTPUT}")
