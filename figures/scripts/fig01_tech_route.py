"""
fig01_tech_route.py — 本文技术路线总体框架图
三层架构：数据层（第二章）/ 感知层（第三章）/ 推理层（第四章）
全局约束：所有字体 ≥ 14pt
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import matplotlib.font_manager as fm

# ── CJK 字体检测 ──────────────────────────────────────────────────────────────
_candidates = ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei',
               'Noto Sans CJK SC', 'Microsoft YaHei', 'Arial Unicode MS']
_available  = {f.name for f in fm.fontManager.ttflist}
_cjk        = next((c for c in _candidates if c in _available), None)
if _cjk:
    mpl.rcParams['font.family'] = _cjk
    print(f"CJK font: {_cjk}")
else:
    print("No CJK font found, using system default")

def fp(size=14, bold=False):
    family = _cjk if _cjk else mpl.rcParams['font.family']
    w = 'bold' if bold else 'normal'
    return fm.FontProperties(family=family, size=size, weight=w)

# ── Canvas（加大画布以容纳 ≥14pt 字体）──────────────────────────────────────
DPI = 150
fig, ax = plt.subplots(figsize=(16, 11.5), dpi=DPI)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# ── Color palette ─────────────────────────────────────────────────────────────
C = {
    'input_bg':   '#F3E5F5',
    'input_edge': '#7B1FA2',
    'ch2_bg':     '#FFF3E0',
    'ch2_edge':   '#E65100',
    'ch2_title':  '#BF360C',
    'ch3_bg':     '#E3F2FD',
    'ch3_edge':   '#1565C0',
    'ch3_title':  '#0D47A1',
    'ch4_bg':     '#E8F5E9',
    'ch4_edge':   '#2E7D32',
    'ch4_title':  '#1B5E20',
    'out_bg':     '#FFF9C4',
    'out_edge':   '#F57F17',
    'sub_bg':     '#FAFAFA',
    'sub_edge':   '#B0BEC5',
}

# ── Helper: fancy box ─────────────────────────────────────────────────────────
def box(ax, x, y, w, h, fc, ec, lw=1.2, pad=0.008, alpha=1.0):
    p = mpatches.FancyBboxPatch((x, y), w, h,
                                 boxstyle=f'round,pad={pad}',
                                 facecolor=fc, edgecolor=ec,
                                 linewidth=lw, alpha=alpha, zorder=2)
    ax.add_patch(p)

def txt(ax, x, y, s, size=14, bold=False, color='#212121', ha='center', va='center'):
    ax.text(x, y, s, ha=ha, va=va, fontproperties=fp(size, bold),
            color=color, zorder=6)

def arrow(ax, x1, y1, x2, y2, color='#546E7A', lw=1.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=16), zorder=4)

# ─────────────────────────────────────────────────────────────────────────────
# Layout (y coords from top)
#   Title:     y ~ 0.965
#   Input row: y ~ 0.840 ~ 0.945
#   CH2 block: y ~ 0.610 ~ 0.820
#   CH3 block: y ~ 0.375 ~ 0.590
#   CH4 block: y ~ 0.100 ~ 0.350
# ─────────────────────────────────────────────────────────────────────────────

# ── Title ────────────────────────────────────────────────────────────────────
txt(ax, 0.5, 0.969, '本文技术路线总体框架', 18, bold=True, color='#1A237E')

# ── Input row ────────────────────────────────────────────────────────────────
box(ax, 0.04, 0.840, 0.38, 0.100, C['input_bg'], C['input_edge'], lw=1.8)
txt(ax, 0.23, 0.905, '遥感影像原始数据', 14, bold=True, color=C['input_edge'])
txt(ax, 0.23, 0.870, 'AID  /  DOTA  /  RSOD  /  LoveDA', 14, color='#4A148C')

box(ax, 0.58, 0.840, 0.38, 0.100, C['input_bg'], C['input_edge'], lw=1.8)
txt(ax, 0.77, 0.905, '无人机管制法律法规', 14, bold=True, color=C['input_edge'])
txt(ax, 0.77, 0.870, '空域条例 / 民航法 / 空域管理规定', 14, color='#4A148C')

# ── CH2 Block ────────────────────────────────────────────────────────────────
box(ax, 0.03, 0.610, 0.94, 0.210, C['ch2_bg'], C['ch2_edge'], lw=2.0, pad=0.006)
txt(ax, 0.50, 0.798, '第二章  ·  无人机禁飞区遥感影像数据集构建', 15,
    bold=True, color=C['ch2_title'])

sub_y = 0.643; sub_h = 0.100
sub_data = [
    (0.055, 0.195, '法规解析\n风险要素提炼'),
    (0.285, 0.195, '影像筛选\n类别映射'),
    (0.515, 0.195, '人工复核\n二分类标注'),
    (0.745, 0.195, '禁飞区\n基准数据集'),
]
for i, (sx, sw, label) in enumerate(sub_data):
    box(ax, sx, sub_y, sw, sub_h, C['sub_bg'], C['ch2_edge'], lw=1.0, pad=0.005)
    lines = label.split('\n')
    txt(ax, sx + sw/2, sub_y + sub_h*0.67, lines[0], 14, bold=True, color=C['ch2_title'])
    txt(ax, sx + sw/2, sub_y + sub_h*0.27, lines[1], 14, color=C['ch2_title'])
    if i < len(sub_data)-1:
        arrow(ax, sx+sw+0.005, sub_y+sub_h/2, sx+sw+0.026, sub_y+sub_h/2,
              color=C['ch2_edge'])

txt(ax, 0.5, 0.626, '5类风险要素 | 场景级 / 像素级 / 目标级三类标注 | 8,304张影像',
    14, color='#795548')

# ── CH3 Block ────────────────────────────────────────────────────────────────
box(ax, 0.03, 0.375, 0.94, 0.215, C['ch3_bg'], C['ch3_edge'], lw=2.0, pad=0.006)
txt(ax, 0.50, 0.567, '第三章  ·  RSCoTr 多任务标注模型', 15,
    bold=True, color=C['ch3_title'])

# Backbone
box(ax, 0.055, 0.403, 0.215, 0.110, C['sub_bg'], C['ch3_edge'], lw=1.2)
txt(ax, 0.163, 0.468, 'Swin Transformer', 14, bold=True, color=C['ch3_title'])
txt(ax, 0.163, 0.435, '共享骨干网络', 14, color=C['ch3_title'])

arrow(ax, 0.270, 0.458, 0.318, 0.458, color=C['ch3_edge'])

# Three task heads
head_items = [
    (0.318, 0.480, '目标检测头（DINO）'),
    (0.318, 0.445, '语义分割头（Mask2Former）'),
    (0.318, 0.410, '场景分类头（Global CLS）'),
]
for hx, hy, hl in head_items:
    box(ax, hx, hy, 0.215, 0.030, C['sub_bg'], C['ch3_edge'], lw=0.8, pad=0.003)
    txt(ax, hx+0.1075, hy+0.015, hl, 14, color=C['ch3_title'])
    arrow(ax, hx+0.215+0.003, hy+0.015, hx+0.215+0.035, hy+0.015, color=C['ch3_edge'])

# Output results
out3_items = [
    (0.573, 0.480, '检测框列表（类别+置信度+bbox）'),
    (0.573, 0.445, '语义分割掩码（像素级标注）'),
    (0.573, 0.410, '场景分类标签（场景类别）'),
]
for ox, oy, ol in out3_items:
    box(ax, ox, oy, 0.360, 0.030, '#E1F5FE', C['ch3_edge'], lw=0.8, pad=0.003)
    txt(ax, ox+0.18, oy+0.015, ol, 14, color=C['ch3_title'])

txt(ax, 0.50, 0.390, 'OA 94.50%   |   mAP 69.83%   |   mIoU 68.12%',
    14, color='#37474F')

# ── CH4 Block ────────────────────────────────────────────────────────────────
box(ax, 0.03, 0.100, 0.94, 0.250, C['ch4_bg'], C['ch4_edge'], lw=2.0, pad=0.006)
txt(ax, 0.50, 0.329, '第四章  ·  融合RAG的禁飞区智能判定方法', 15,
    bold=True, color=C['ch4_title'])

# Knowledge base
box(ax, 0.055, 0.153, 0.235, 0.145, C['sub_bg'], C['ch4_edge'], lw=1.0, pad=0.005)
txt(ax, 0.173, 0.280, '法律知识库', 14, bold=True, color=C['ch4_title'])
txt(ax, 0.173, 0.255, 'PDF解析与递归分块', 14, color='#33691E')
txt(ax, 0.173, 0.228, '嵌入向量化（384维）', 14, color='#33691E')
txt(ax, 0.173, 0.200, 'ChromaDB 向量索引', 14, color='#33691E')
txt(ax, 0.173, 0.172, 'Top-5 语义检索', 14, color='#33691E')

arrow(ax, 0.290, 0.226, 0.350, 0.226, color=C['ch4_edge'])

# Core inference box
box(ax, 0.350, 0.133, 0.305, 0.175, C['sub_bg'], C['ch4_edge'], lw=1.2, pad=0.005)
txt(ax, 0.503, 0.290, '多模态提示词组装', 14, bold=True, color=C['ch4_title'])
txt(ax, 0.503, 0.265, '法律条文 + 标注结果 + 遥感影像', 14, color='#1B5E20')
txt(ax, 0.503, 0.240, '▼', 14, color=C['ch4_edge'])
txt(ax, 0.503, 0.216, '多模态大语言模型推理', 14, bold=True, color=C['ch4_title'])
txt(ax, 0.503, 0.191, 'GPT-4o / Claude / Gemini', 14, color='#1B5E20')
txt(ax, 0.503, 0.165, '角色提示 + CoT + 结构化输出', 14, color='#1B5E20')

arrow(ax, 0.655, 0.220, 0.718, 0.220, color=C['ch4_edge'])

# Output box
box(ax, 0.718, 0.153, 0.225, 0.145, C['out_bg'], C['out_edge'], lw=1.8, pad=0.005)
txt(ax, 0.831, 0.282, '判定结论', 14, bold=True, color=C['out_edge'])
txt(ax, 0.831, 0.256, '存在/不存在禁飞区', 14, color='#E65100')
txt(ax, 0.831, 0.230, '法律依据引用', 14, color='#E65100')
txt(ax, 0.831, 0.204, '推理过程说明', 14, color='#E65100')
txt(ax, 0.831, 0.178, '置信度评估', 14, color='#E65100')

txt(ax, 0.50, 0.118, 'Accuracy 88.33%  |  F1 87.37%  |  RAG贡献 +7.91pp  |  标注贡献 +6.25pp',
    14, color='#37474F')

# ── Vertical arrows between blocks ───────────────────────────────────────────
arrow(ax, 0.23, 0.840, 0.23, 0.822, color='#7B1FA2', lw=2.2)
arrow(ax, 0.77, 0.840, 0.77, 0.822, color='#7B1FA2', lw=2.2)
arrow(ax, 0.38, 0.610, 0.38, 0.592, color=C['ch2_edge'], lw=2.2)
arrow(ax, 0.38, 0.375, 0.38, 0.358, color=C['ch3_edge'], lw=2.2)
# Law → CH4 direct (long vertical line)
ax.annotate('', xy=(0.77, 0.358), xytext=(0.77, 0.840),
            arrowprops=dict(arrowstyle='->', color='#7B1FA2',
                            lw=1.8, mutation_scale=16), zorder=4)
txt(ax, 0.797, 0.59, '法规文本\n直接入库', 14, color='#4A148C', ha='left')

# ── Outer border ──────────────────────────────────────────────────────────────
outer = mpatches.FancyBboxPatch((0.01, 0.01), 0.98, 0.968,
                                 boxstyle='round,pad=0.005',
                                 linewidth=1.5, edgecolor='#78909C',
                                 facecolor='none', zorder=0)
ax.add_patch(outer)

# ── Save ──────────────────────────────────────────────────────────────────────
out = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig01_tech_route.png'
plt.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out}")
