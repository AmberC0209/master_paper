"""
fig02_pipeline.py — 无人机禁飞区数据集构建流程图
三条并行数据处理流水线 → 汇聚 → 双层评测数据集
全局约束：所有字体 ≥ 14pt
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import matplotlib.font_manager as fm

# ── CJK 字体检测 ────────────────────────────────────────────────────────────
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
fig, ax = plt.subplots(figsize=(16, 15), dpi=DPI)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# ── Color palette ───────────────────────────────────────────────────────────
C = {
    'aid_bg':   '#E3F2FD',
    'aid_edge': '#1565C0',
    'aid_text': '#0D47A1',
    'dota_bg':  '#FFF3E0',
    'dota_edge':'#E65100',
    'dota_text':'#BF360C',
    'lda_bg':   '#E8F5E9',
    'lda_edge': '#2E7D32',
    'lda_text': '#1B5E20',
    'step_bg':  '#F5F5F5',
    'step_edge':'#9E9E9E',
    'step_text':'#424242',
    'merge_bg': '#1A237E',
    'merge_edge':'#0D1B6E',
    'merge_text':'#FFFFFF',
    'perceive_bg':  '#E8EAF6',
    'perceive_edge':'#3949AB',
    'perceive_text':'#1A237E',
    'reason_bg':    '#FCE4EC',
    'reason_edge':  '#C62828',
    'reason_text':  '#B71C1C',
    'arrow': '#546E7A',
}

# ── Helpers ─────────────────────────────────────────────────────────────────
def box(ax, x, y, w, h, fc, ec, lw=1.2, pad=0.008, alpha=1.0, zorder=2, ls='solid'):
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad={pad}',
        facecolor=fc, edgecolor=ec,
        linewidth=lw, alpha=alpha, zorder=zorder,
        linestyle=ls
    )
    ax.add_patch(p)

def txt(ax, x, y, s, size=14, bold=False, color='#212121', ha='center', va='center'):
    ax.text(x, y, s, ha=ha, va=va,
            fontproperties=fp(size, bold),
            color=color, zorder=6)

def arrow_v(ax, x, y1, y2, color='#546E7A', lw=1.5):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=14), zorder=5)

def arrow_h(ax, x1, x2, y, color='#546E7A', lw=1.5):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=14), zorder=5)

# ══════════════════════════════════════════════════════════════════════════════
# 布局规划（figsize=16×15，坐标 0-1）
#   顶部输入层:  y = 0.88 ~ 0.97
#   处理步骤层:  y = 0.42 ~ 0.87  (4步，每步高度 ~0.085, gap ~0.015)
#   汇聚层:      y = 0.24 ~ 0.36
#   评测层:      y = 0.05 ~ 0.21
#
#   三列 x 中心:  AID=0.18  DOTA=0.50  LoveDA=0.82
#   列宽: 0.26, 框宽 = 0.250
# ══════════════════════════════════════════════════════════════════════════════

COL_X  = [0.175, 0.500, 0.825]   # 三列中心 x
BW     = 0.245                    # 框宽
BH_SRC = 0.082                   # 数据源框高
BH_ST  = 0.082                   # 步骤框高（需容纳 2 行 14pt 文字）
GAP_ST = 0.018                   # 步骤间隙

# ── 标题 ──────────────────────────────────────────────────────────────────────
txt(ax, 0.50, 0.968, '无人机禁飞区数据集构建流程',
    17, bold=True, color='#1A237E')

# ── 顶部输入层 ────────────────────────────────────────────────────────────────
src_info = [
    ('AID 场景分类数据集\n10,000张 / 30类场景',       C['aid_bg'],  C['aid_edge'],  C['aid_text']),
    ('DOTA & RSOD\n目标检测数据集\n3,782张 / 15类目标', C['dota_bg'], C['dota_edge'], C['dota_text']),
    ('LoveDA 语义分割数据集\n5,987张 / 7类地物',       C['lda_bg'],  C['lda_edge'],  C['lda_text']),
]

SRC_TOP  = 0.958
SRC_H    = [0.082, 0.098, 0.082]   # DOTA 多一行，稍高

for i, (label, bg, ec, tc) in enumerate(src_info):
    cx = COL_X[i]
    h  = SRC_H[i]
    y  = SRC_TOP - h
    x  = cx - BW / 2
    box(ax, x, y, BW, h, bg, ec, lw=2.0, pad=0.008)
    lines = label.split('\n')
    if len(lines) == 2:
        txt(ax, cx, y + h*0.65, lines[0], 14, bold=True, color=tc)
        txt(ax, cx, y + h*0.28, lines[1], 14, color=tc)
    else:
        txt(ax, cx, y + h*0.72, lines[0], 14, bold=True, color=tc)
        txt(ax, cx, y + h*0.44, lines[1], 14, color=tc)
        txt(ax, cx, y + h*0.16, lines[2], 14, color=tc)

src_bot = [SRC_TOP - h for h in SRC_H]

# ── 处理步骤层（4步，三列各自独立）──────────────────────────────────────────
STEP_LABELS = [
    '风险要素映射\n（R1–R5风险分类体系）',
    '自动筛选\n（类别匹配 / 阈值判定）',
    '人工复核\n（模糊样本解歧）',
    '二分类标签生成\n（正类1 / 负类0）',
]
STEP_EDGE_COLORS = [C['aid_edge'], C['dota_edge'], C['lda_edge']]

ARROW_GAP = 0.018
ST_TOP    = min(src_bot) - ARROW_GAP

step_tops = []
for s_idx in range(4):
    step_top = ST_TOP - s_idx * (BH_ST + GAP_ST)
    step_tops.append(step_top)
    step_bot = step_top - BH_ST
    for c_idx in range(3):
        cx = COL_X[c_idx]
        x  = cx - BW / 2
        ec = STEP_EDGE_COLORS[c_idx]
        box(ax, x, step_bot, BW, BH_ST, C['step_bg'], ec, lw=1.0, pad=0.006)
        lines = STEP_LABELS[s_idx].split('\n')
        txt(ax, cx, step_bot + BH_ST * 0.65, lines[0], 14,
            bold=True, color=C['step_text'])
        txt(ax, cx, step_bot + BH_ST * 0.25, lines[1], 14,
            color=C['step_text'])

# ── 箭头：src → 第1步，步骤间 ────────────────────────────────────────────────
for c_idx in range(3):
    cx    = COL_X[c_idx]
    y_from = src_bot[c_idx]
    y_to   = step_tops[0]
    ec = STEP_EDGE_COLORS[c_idx]
    arrow_v(ax, cx, y_from, y_to, color=ec, lw=1.6)

for s_idx in range(3):
    step_bot_cur = step_tops[s_idx] - BH_ST
    step_top_nxt = step_tops[s_idx + 1]
    for c_idx in range(3):
        cx = COL_X[c_idx]
        ec = STEP_EDGE_COLORS[c_idx]
        arrow_v(ax, cx, step_bot_cur, step_top_nxt, color=ec, lw=1.4)

# ── 汇聚框 ─────────────────────────────────────────────────────────────────
MERGE_H = 0.100
MERGE_W = 0.82
MERGE_X = (1.0 - MERGE_W) / 2

last_step_bot = step_tops[3] - BH_ST
MERGE_TOP = last_step_bot - 0.055
MERGE_Y   = MERGE_TOP - MERGE_H

box(ax, MERGE_X, MERGE_Y, MERGE_W, MERGE_H,
    C['merge_bg'], C['merge_edge'], lw=2.5, pad=0.010)
txt(ax, 0.50, MERGE_Y + MERGE_H * 0.66,
    '无人机禁飞区遥感影像数据集',
    15, bold=True, color=C['merge_text'])
txt(ax, 0.50, MERGE_Y + MERGE_H * 0.28,
    '8,304张，含三类任务标注（检测 / 分割 / 场景）+ 统一二分类标签',
    14, color='#B3C1FF')

# 第4步 → 汇聚框（漏斗汇入）
FUNNEL_Y = MERGE_Y + MERGE_H

for c_idx in range(3):
    cx      = COL_X[c_idx]
    y_from  = last_step_bot
    ec      = STEP_EDGE_COLORS[c_idx]
    funnel_mid_y = FUNNEL_Y + 0.010
    ax.plot([cx, cx],  [y_from, funnel_mid_y],
            color=ec, lw=1.5, zorder=4, solid_capstyle='round')
    ax.plot([cx, 0.50], [funnel_mid_y, funnel_mid_y],
            color=ec, lw=1.5, zorder=4, solid_capstyle='round')

arrow_v(ax, 0.50, FUNNEL_Y + 0.010, FUNNEL_Y, color='#FFFFFF', lw=2.0)

# ── 评测层 ─────────────────────────────────────────────────────────────────
EVAL_H   = 0.140
EVAL_W   = 0.36
EVAL_GAP = 0.040
EVAL_TOP_Y = MERGE_Y - 0.055
EVAL_Y     = EVAL_TOP_Y - EVAL_H

L_X = 0.50 - EVAL_GAP/2 - EVAL_W
box(ax, L_X, EVAL_Y, EVAL_W, EVAL_H,
    C['perceive_bg'], C['perceive_edge'], lw=2.0, pad=0.008)
txt(ax, L_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.76,
    '感知层评测', 15, bold=True, color=C['perceive_text'])
txt(ax, L_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.51,
    'RSCoTr 多任务训练与评测', 14, color=C['perceive_text'])
txt(ax, L_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.26,
    '（测试集 830 张）', 14, color='#3949AB')

R_X = 0.50 + EVAL_GAP/2
box(ax, R_X, EVAL_Y, EVAL_W, EVAL_H,
    C['reason_bg'], C['reason_edge'], lw=2.0, pad=0.008)
txt(ax, R_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.76,
    '推理层评测', 15, bold=True, color=C['reason_text'])
txt(ax, R_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.51,
    'RAG 判定系统全量评测', 14, color=C['reason_text'])
txt(ax, R_X + EVAL_W/2, EVAL_Y + EVAL_H * 0.26,
    '（全集 8,304 张）', 14, color='#C62828')

# 汇聚框 → 两个评测框（Y形分叉）
FORK_Y = MERGE_Y - 0.010
ax.plot([0.50, 0.50], [MERGE_Y, FORK_Y],
        color='#546E7A', lw=1.8, zorder=4)
L_CX = L_X + EVAL_W / 2
R_CX = R_X + EVAL_W / 2
ax.plot([0.50, L_CX], [FORK_Y, EVAL_TOP_Y],
        color='#546E7A', lw=1.6, zorder=4)
ax.plot([0.50, R_CX], [FORK_Y, EVAL_TOP_Y],
        color='#546E7A', lw=1.6, zorder=4)
arrow_v(ax, L_CX, EVAL_TOP_Y, EVAL_TOP_Y - 0.002,
        color=C['perceive_edge'], lw=1.8)
arrow_v(ax, R_CX, EVAL_TOP_Y, EVAL_TOP_Y - 0.002,
        color=C['reason_edge'], lw=1.8)

# ── 外框 ───────────────────────────────────────────────────────────────────
outer = mpatches.FancyBboxPatch(
    (0.01, 0.005), 0.98, 0.985,
    boxstyle='round,pad=0.006',
    linewidth=1.5, edgecolor='#78909C',
    facecolor='none', zorder=0
)
ax.add_patch(outer)

# ── Save ───────────────────────────────────────────────────────────────────
OUT = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_pipeline.png'
plt.savefig(OUT, dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {OUT}")
