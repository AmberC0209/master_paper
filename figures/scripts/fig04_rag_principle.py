import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── 全局样式 ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': ['PingFang HK', 'Arial'],
    'font.size': 10,
    'figure.dpi': 150,
    'axes.unicode_minus': False,
})

fig, ax = plt.subplots(figsize=(1400/150, 900/150))  # 1400×900 px @ 150 dpi
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis('off')

# ── 颜色定义 ────────────────────────────────────────────────────────────────
C_BLUE      = '#1E88E5'   # 主色（蓝）
C_BLUE_DEEP = '#1565C0'   # 在线阶段深蓝
C_BLUE_PALE = '#90CAF9'   # 离线阶段灰蓝
C_GRAY      = '#9E9E9E'   # 纯 LLM 路径灰
C_GRAY_PALE = '#EEEEEE'   # 纯 LLM 节点背景
C_GRAY_DARK = '#616161'   # 纯 LLM 边框
C_ORANGE    = '#FB8C00'   # 警示色（幻觉）
C_GREEN     = '#43A047'   # 可信答案
C_WHITE     = '#FFFFFF'
C_TEXT      = '#212121'   # 正文黑
C_DIV       = '#BDBDBD'   # 分割线

# ── 辅助函数 ────────────────────────────────────────────────────────────────
def box(ax, x, y, w, h, label, sub=None,
        fc='#E3F2FD', ec=C_BLUE, fontsize=9.5,
        sub_fontsize=8, radius=0.15, bold=False, lw=1.4):
    """带圆角的标注框"""
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f'round,pad=0.05,rounding_size={radius}',
                          linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    yt = y + (0.12 if sub else 0)
    ax.text(x, yt, label, ha='center', va='center',
            fontsize=fontsize, color=C_TEXT, weight=weight, zorder=4)
    if sub:
        ax.text(x, y - 0.28, sub, ha='center', va='center',
                fontsize=sub_fontsize, color='#555555', style='italic', zorder=4)

def arrow(ax, x0, y0, x1, y1, color=C_BLUE, lw=1.6, style='->', head=8):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=f'->', color=color,
                                lw=lw, mutation_scale=head),
                zorder=5)

def dashed_arrow(ax, x0, y0, x1, y1, color=C_BLUE_DEEP, lw=1.4):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                linestyle='dashed', mutation_scale=8),
                zorder=5)

def label_tag(ax, x, y, text, fc='#1565C0', fontsize=8.5):
    """阶段标签胶囊"""
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, color=C_WHITE, weight='bold',
            bbox=dict(boxstyle='round,pad=0.35', fc=fc, ec='none', zorder=6),
            zorder=7)

# ════════════════════════════════════════════════════════════════════════════
# 背景色块
# ════════════════════════════════════════════════════════════════════════════

# 左侧（纯 LLM）背景
left_bg = FancyBboxPatch((0.25, 0.4), 3.5, 8.2,
                         boxstyle='round,pad=0.1,rounding_size=0.2',
                         linewidth=1.2, edgecolor=C_GRAY,
                         facecolor='#FAFAFA', zorder=0)
ax.add_patch(left_bg)

# 右侧（RAG）背景
right_bg = FancyBboxPatch((4.2, 0.4), 9.55, 8.2,
                          boxstyle='round,pad=0.1,rounding_size=0.2',
                          linewidth=1.4, edgecolor=C_BLUE,
                          facecolor='#F0F7FF', zorder=0)
ax.add_patch(right_bg)

# 右侧：离线阶段内部背景
offline_bg = FancyBboxPatch((4.45, 5.05), 9.05, 3.3,
                            boxstyle='round,pad=0.05,rounding_size=0.15',
                            linewidth=1.0, edgecolor=C_BLUE_PALE,
                            facecolor='#E3F2FD', zorder=1)
ax.add_patch(offline_bg)

# 右侧：在线阶段内部背景
online_bg = FancyBboxPatch((4.45, 0.85), 9.05, 3.9,
                           boxstyle='round,pad=0.05,rounding_size=0.15',
                           linewidth=1.0, edgecolor='#90CAF9',
                           facecolor='#E8F5E9', zorder=1)
ax.add_patch(online_bg)

# ── 水平虚线分割（右侧内部）
ax.plot([4.5, 13.4], [5.0, 5.0], '--', color=C_DIV, lw=1.2, zorder=2)

# ════════════════════════════════════════════════════════════════════════════
# 标题标签
# ════════════════════════════════════════════════════════════════════════════
ax.text(2.0, 8.82, '方案一：纯 LLM', ha='center', va='center',
        fontsize=11, color=C_GRAY_DARK, weight='bold')
ax.text(8.97, 8.82, '方案二：RAG（检索增强生成）', ha='center', va='center',
        fontsize=11, color=C_BLUE_DEEP, weight='bold')

label_tag(ax, 6.6, 8.1,  '离线索引阶段（一次性构建）', fc=C_BLUE_PALE[:-2] if len(C_BLUE_PALE)>7 else '#78B0D1')
label_tag(ax, 6.6, 4.65, '在线检索-生成阶段（每次推理）', fc=C_BLUE_DEEP)

# ── 阶段标签颜色修正
def stage_tag(ax, x, y, text, fc):
    ax.text(x, y, text, ha='center', va='center',
            fontsize=8.8, color=C_WHITE, weight='bold',
            bbox=dict(boxstyle='round,pad=0.35', fc=fc, ec='none'), zorder=7)

stage_tag(ax, 6.6, 8.1,  '  离线索引阶段（一次性构建）  ', '#5B9BD5')
stage_tag(ax, 6.6, 4.65, '  在线检索-生成阶段（每次推理）', C_BLUE_DEEP)

# ════════════════════════════════════════════════════════════════════════════
# 左侧：纯 LLM 路径
# ════════════════════════════════════════════════════════════════════════════
BW, BH = 2.6, 0.72   # box width / height（左侧）
LX = 2.0              # 左侧中心 x

# 节点 y 位置
LY_QUERY = 7.2
LY_LLM   = 5.4
LY_OUT   = 3.6

box(ax, LX, LY_QUERY, BW, BH, '用户查询',
    fc=C_GRAY_PALE, ec=C_GRAY_DARK, fontsize=9.5)

box(ax, LX, LY_LLM, BW, BH, '大语言模型',
    sub='（参数化知识）',
    fc='#E0E0E0', ec=C_GRAY_DARK, fontsize=9.5)

box(ax, LX, LY_OUT, BW, BH, '输出答案',
    sub='可能产生幻觉',
    fc='#FFEBEE', ec=C_ORANGE, fontsize=9.5)

# 限制说明框
box(ax, LX, 1.9, 2.9, 1.1,
    '知识截止日期限制',
    sub='长尾知识覆盖不足',
    fc='#FFF3E0', ec=C_ORANGE, fontsize=8.5, lw=1.0)

# 箭头
arrow(ax, LX, LY_QUERY - BH/2, LX, LY_LLM + BH/2, color=C_GRAY)
arrow(ax, LX, LY_LLM - BH/2,   LX, LY_OUT + BH/2,  color=C_GRAY)
# 虚线指向限制框
ax.annotate('', xy=(LX, 1.9 + 0.55), xytext=(LX, LY_OUT - BH/2),
            arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.2,
                            linestyle='dashed', mutation_scale=7), zorder=5)

# 幻觉标注
ax.text(LX + 1.5, LY_OUT, '[!]', fontsize=10, color=C_ORANGE,
        ha='center', va='center', zorder=6, weight='bold')

# ════════════════════════════════════════════════════════════════════════════
# 右侧：RAG 路径
# ════════════════════════════════════════════════════════════════════════════
# ── 离线索引阶段 ─────────────────────────────────────────────────────────
RBW, RBH = 2.0, 0.68   # 离线节点尺寸
OY = 7.0               # 离线阶段 y 基线（节点中心）

# 节点 x 位置（左→右）
OX1 = 5.4   # 法规PDF
OX2 = 7.2   # 文本分块
OX3 = 9.0   # 嵌入模型
OX4 = 11.1  # 向量数据库

box(ax, OX1, OY, RBW, RBH, '法规 PDF 文档',
    fc='#E3F2FD', ec=C_BLUE_PALE, fontsize=9)
box(ax, OX2, OY, RBW, RBH, '文本分块',
    sub='Chunk / Overlap',
    fc='#E3F2FD', ec=C_BLUE_PALE, fontsize=9)
box(ax, OX3, OY, RBW, RBH, '嵌入模型',
    sub='Embedding',
    fc='#E3F2FD', ec=C_BLUE_PALE, fontsize=9)
box(ax, OX4, OY, 2.2, RBH + 0.1, '向量数据库',
    sub='持久化存储',
    fc='#BBDEFB', ec=C_BLUE, bold=True, fontsize=9)

# 离线箭头
for xa, xb in [(OX1, OX2), (OX2, OX3), (OX3, OX4)]:
    arrow(ax, xa + RBW/2, OY, xb - RBW/2 + (0.1 if xb==OX4 else 0), OY,
          color=C_BLUE_PALE)

# 向量数据库"存储"图标（简单小矩形堆）
for i, dy in enumerate([-0.12, 0, 0.12]):
    r = FancyBboxPatch((OX4 + 1.22, OY + dy - 0.055), 0.22, 0.10,
                       boxstyle='square,pad=0', lw=0.8,
                       ec=C_BLUE, fc='#90CAF9', zorder=5)
    ax.add_patch(r)

# ── 在线检索-生成阶段 ────────────────────────────────────────────────────
# 节点 y 位置
RY1 = 3.9   # 用户查询（右）
RY2 = 3.9   # 嵌入模型（同行）
RY3 = 2.4   # 向量检索
RY4 = 2.4   # 上下文拼接（同行）
RY5 = 1.35  # 大语言模型
RY6 = 1.35  # 有据可查答案（右侧）

# 节点 x
RX1 = 5.4   # 用户查询
RX2 = 7.5   # 嵌入模型（在线）
RX3 = 7.5   # 向量检索（Top-K）
RX4 = 10.2  # 上下文拼接
RX5 = 7.5   # 大语言模型
RX6 = 10.6  # 有据可查答案

# 节点尺寸
NW, NH = 2.1, 0.68

box(ax, RX1, RY1, NW, NH, '用户查询',
    fc='#F1F8E9', ec='#81C784', fontsize=9)
box(ax, RX2, RY2, NW, NH, '嵌入模型',
    sub='Query Embedding',
    fc='#E8F5E9', ec='#66BB6A', fontsize=9)
box(ax, RX3, RY3, NW + 0.2, NH, '向量检索',
    sub='Top-K 相似片段',
    fc='#E8F5E9', ec=C_BLUE_DEEP, fontsize=9)
box(ax, RX4, RY4, NW + 0.2, NH, '检索结果 + 查询',
    sub='上下文拼接',
    fc='#E3F2FD', ec=C_BLUE_DEEP, fontsize=9)
box(ax, RX5, RY5, NW + 0.2, NH, '大语言模型',
    sub='（增强推理）',
    fc='#E3F2FD', ec=C_BLUE_DEEP, bold=True, fontsize=9)
box(ax, RX6, RY6, NW + 0.5, NH, '有据可查的答案',
    fc='#E8F5E9', ec=C_GREEN, bold=True, fontsize=9)

# 在线阶段箭头
# 用户查询 → 嵌入模型
arrow(ax, RX1 + NW/2, RY1, RX2 - NW/2, RY2, color='#43A047')
# 嵌入模型 → 向量检索
arrow(ax, RX2, RY2 - NH/2, RX3, RY3 + NH/2, color='#43A047')
# 向量数据库 → 向量检索（向下虚线）
dashed_arrow(ax, OX4, OY - RBH/2 - 0.05, RX3 + 0.1, RY3 + NH/2, color=C_BLUE)
# 向量检索 → 上下文拼接（水平）
arrow(ax, RX3 + (NW+0.2)/2, RY3, RX4 - (NW+0.2)/2, RY4, color=C_BLUE_DEEP)
# 用户查询 → 上下文拼接（斜线）
ax.annotate('', xy=(RX4 - (NW+0.2)/2, RY4 + 0.1), xytext=(RX1 + NW/2, RY1 - NH/2),
            arrowprops=dict(arrowstyle='->', color='#43A047', lw=1.3,
                            connectionstyle='arc3,rad=-0.25', mutation_scale=7), zorder=5)
# 上下文拼接 → 大语言模型
arrow(ax, RX4 - 0.15, RY4 - NH/2, RX5 + 0.4, RY5 + NH/2, color=C_BLUE_DEEP)
# 大语言模型 → 答案
arrow(ax, RX5 + (NW+0.2)/2, RY5, RX6 - (NW+0.5)/2, RY6, color=C_GREEN)

# 对勾标注
ax.text(RX6 + 1.4, RY6, '[OK]', fontsize=9, color=C_GREEN,
        ha='center', va='center', zorder=6, weight='bold')

# ════════════════════════════════════════════════════════════════════════════
# 左右大标题
# ════════════════════════════════════════════════════════════════════════════
# 竖向虚线分隔左右区域
ax.plot([3.9, 3.9], [0.5, 8.7], '--', color=C_DIV, lw=1.5, zorder=2)

# ════════════════════════════════════════════════════════════════════════════
# 图注
# ════════════════════════════════════════════════════════════════════════════
fig.text(0.5, 0.01,
         '注：虚线箭头表示跨阶段数据流；离线索引阶段仅需构建一次，在线推理阶段每次查询均执行',
         ha='center', va='bottom', fontsize=7.5, color='#757575', style='italic')

plt.tight_layout(rect=[0, 0.03, 1, 1])
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_rag_principle.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'OK: {out_path}')
