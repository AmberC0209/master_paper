import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.font_manager as fm
import matplotlib as mpl
import numpy as np

# ---------- 中文字体检测 ----------
candidates = [
    'PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei',
    'Noto Sans CJK SC', 'Microsoft YaHei', 'Arial Unicode MS',
]
available = {f.name for f in fm.fontManager.ttflist}
cjk_font = next((c for c in candidates if c in available), None)

USE_CJK = cjk_font is not None
if USE_CJK:
    mpl.rcParams['font.family'] = cjk_font
    print(f'CJK font found: {cjk_font}')
else:
    print('No CJK font found, falling back to English labels')

mpl.rcParams.update({
    'font.size': 10,
    'figure.dpi': 150,
    'axes.unicode_minus': False,
})

# ---------- 标签（中/英 fallback） ----------
if USE_CJK:
    TITLE       = '提示词工程关键技术示意'
    COL_TITLES  = ['角色提示\n(Role Prompting)', '思维链\n(Chain-of-Thought)', '结构化输出\n(Structured Output)']
    TAGLINES    = ['赋予身份定向推理', '显式中间推理步骤', '强制规范化输出格式']
    # 角色提示内容
    ROLE_BOXES = [
        ('System', '你是无人机禁飞区\n判别专家...'),
        ('User',   '任务输入'),
        ('Output', '模型输出'),
    ]
    # CoT 内容
    COT_INPUT  = '输入'
    COT_STEPS  = ['步骤1\n识别目标', '步骤2\n检索法条', '步骤3\n联合推理']
    COT_OUTPUT = '最终输出'
    # 结构化输出内容
    SO_INPUT   = '输入'
    SO_TEMPLATE_TITLE = '输出格式模板'
    SO_TEMPLATE_BODY  = '判别结果: [存在/不存在]\n判别理由: ...\n法律依据: ...'
    ARROW_LABEL = ''
else:
    TITLE       = 'Key Prompt Engineering Techniques'
    COL_TITLES  = ['Role Prompting', 'Chain-of-Thought (CoT)', 'Structured Output']
    TAGLINES    = ['Identity-directed reasoning', 'Explicit intermediate steps', 'Enforced output format']
    ROLE_BOXES = [
        ('System', 'You are a UAV\nno-fly zone expert...'),
        ('User',   'Task input'),
        ('Output', 'Model output'),
    ]
    COT_INPUT  = 'Input'
    COT_STEPS  = ['Step 1\nDetect objects', 'Step 2\nRetrieve laws', 'Step 3\nJoint reasoning']
    COT_OUTPUT = 'Final output'
    SO_INPUT   = 'Input'
    SO_TEMPLATE_TITLE = 'Output Template'
    SO_TEMPLATE_BODY  = 'Result: [Yes/No]\nReasoning: ...\nLegal basis: ...'
    ARROW_LABEL = ''

# ---------- 颜色方案 ----------
BLUE   = dict(col='#4C72B0', light='#D0E4F7', dark='#2C5F8A', text='#1A3A5C')
ORANGE = dict(col='#DD8452', light='#FAE8D8', dark='#A8542A', text='#5C2E00')
GREEN  = dict(col='#55A868', light='#D6EFD9', dark='#2E7D32', text='#1B4D22')

COLORS = [BLUE, ORANGE, GREEN]

# ---------- 画布 ----------
DPI = 150
FIG_W, FIG_H = 1400 / DPI, 600 / DPI   # ~9.33 x 4 inches

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor('white')

# ---------- helpers ----------
def rbox(ax, x, y, w, h, fc, ec, lw=1.4, radius=0.015, zorder=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={radius}',
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=zorder, alpha=alpha,
        clip_on=False,
    )
    ax.add_patch(patch)

def txt(ax, x, y, s, fs=9, color='black', weight='normal',
        ha='center', va='center', zorder=5, ls=1.35):
    ax.text(x, y, s, transform=ax.transAxes,
            fontsize=fs, color=color, fontweight=weight,
            ha=ha, va=va, zorder=zorder, linespacing=ls,
            clip_on=False)

def arrow_down(ax, x, y_top, y_bot, color='#555555'):
    ax.annotate(
        '', xy=(x, y_bot), xytext=(x, y_top),
        xycoords='axes fraction', textcoords='axes fraction',
        arrowprops=dict(arrowstyle='->', color=color, lw=1.4,
                        mutation_scale=12),
        zorder=6,
    )

# ---------- 全局标题 ----------
txt(ax, 0.5, 0.955, TITLE, fs=13, color='#1A237E', weight='bold')

# ---------- 三列布局参数 ----------
N_COLS   = 3
COL_W    = 0.28
GAP      = (1.0 - N_COLS * COL_W) / (N_COLS + 1)   # 约 0.04
COL_X    = [GAP + i * (COL_W + GAP) for i in range(N_COLS)]

CONTENT_Y_TOP = 0.87   # 内容区顶部
CONTENT_Y_BOT = 0.13   # 内容区底部（tagline 上方）
TAGLINE_Y     = 0.06

BOX_H_ROLE    = 0.13
BOX_H_STEP    = 0.11
BOX_H_INPUT   = 0.11
BOX_H_TMPL    = 0.23

ARROW_H       = 0.06   # 箭头占用的高度

# ================================================================
# 列标题 + 背景条
# ================================================================
for i, (cx, palette, ctitle) in enumerate(zip(COL_X, COLORS, COL_TITLES)):
    # 背景区域（浅色）
    rbox(ax, cx, CONTENT_Y_BOT - 0.02, COL_W, CONTENT_Y_TOP - CONTENT_Y_BOT + 0.02 + 0.03,
         fc=palette['light'], ec=palette['col'], lw=1.8, radius=0.018, zorder=1, alpha=0.45)
    # 列标题条
    rbox(ax, cx, CONTENT_Y_TOP - 0.09, COL_W, 0.09,
         fc=palette['col'], ec=palette['dark'], lw=1.5, radius=0.015, zorder=3)
    txt(ax, cx + COL_W / 2, CONTENT_Y_TOP - 0.045, ctitle,
        fs=10, color='white', weight='bold', zorder=4, ls=1.3)

# ---------- 竖线分隔符 ----------
for i in range(1, N_COLS):
    sep_x = COL_X[i] - GAP / 2
    ax.axvline(x=sep_x, ymin=0.05, ymax=0.95,
               color='#CCCCCC', linewidth=1.2, linestyle='--', zorder=0)

# ================================================================
# 列 0：角色提示 (Role Prompting) — 蓝色系
# ================================================================
cx = COL_X[0]
palette = COLORS[0]
cx_mid = cx + COL_W / 2

role_labels = ['System', 'User', 'Output']
role_texts  = [ROLE_BOXES[0][1], ROLE_BOXES[1][1], ROLE_BOXES[2][1]]
role_fcs    = [palette['col'], palette['light'], '#F0F0F0']
role_ecs    = [palette['dark'], palette['col'], '#888888']
role_tcs    = ['white', palette['text'], '#333333']

start_y = CONTENT_Y_TOP - 0.09 - 0.02  # 从列标题下方开始
cur_y = start_y

for j, (label, body, fc, ec, tc) in enumerate(
        zip(role_labels, role_texts, role_fcs, role_ecs, role_tcs)):
    box_top = cur_y
    box_bot = box_top - BOX_H_ROLE
    # 绘制方框
    rbox(ax, cx + 0.02, box_bot, COL_W - 0.04, BOX_H_ROLE,
         fc=fc, ec=ec, lw=1.3, radius=0.012, zorder=4)
    # 标签（左上角小字）
    txt(ax, cx + 0.03, box_top - 0.022, label,
        fs=7.5, color=tc if fc != palette['col'] else '#BBDEFB',
        weight='bold', ha='left', va='center', zorder=5)
    # 正文
    txt(ax, cx_mid, box_bot + BOX_H_ROLE * 0.42, body,
        fs=8.5, color=tc, ha='center', va='center', zorder=5, ls=1.3)
    # 箭头（非最后一个）
    if j < len(role_labels) - 1:
        arrow_down(ax, cx_mid, box_bot, box_bot - ARROW_H + 0.01,
                   color=palette['dark'])
    cur_y = box_bot - ARROW_H

# tagline
txt(ax, cx_mid, TAGLINE_Y, TAGLINES[0], fs=9,
    color=palette['dark'], weight='bold', ha='center')

# ================================================================
# 列 1：思维链 (CoT) — 橙色系
# ================================================================
cx = COL_X[1]
palette = COLORS[1]
cx_mid = cx + COL_W / 2

start_y = CONTENT_Y_TOP - 0.09 - 0.02
cur_y = start_y

# 输入框
box_bot = cur_y - BOX_H_INPUT
rbox(ax, cx + 0.02, box_bot, COL_W - 0.04, BOX_H_INPUT,
     fc=palette['light'], ec=palette['col'], lw=1.3, radius=0.012, zorder=4)
txt(ax, cx_mid, box_bot + BOX_H_INPUT / 2, COT_INPUT,
    fs=9, color=palette['text'], weight='bold', zorder=5)
arrow_down(ax, cx_mid, box_bot, box_bot - ARROW_H + 0.01, color=palette['dark'])
cur_y = box_bot - ARROW_H

# 推理步骤序列
for k, step in enumerate(COT_STEPS):
    box_bot = cur_y - BOX_H_STEP
    rbox(ax, cx + 0.02, box_bot, COL_W - 0.04, BOX_H_STEP,
         fc=palette['col'], ec=palette['dark'], lw=1.3, radius=0.012, zorder=4)
    txt(ax, cx_mid, box_bot + BOX_H_STEP / 2, step,
        fs=8.5, color='white', weight='bold', zorder=5, ls=1.3)
    if k < len(COT_STEPS) - 1:
        arrow_down(ax, cx_mid, box_bot, box_bot - ARROW_H + 0.01,
                   color=palette['dark'])
        cur_y = box_bot - ARROW_H
    else:
        cur_y = box_bot

# 最终输出框
arrow_down(ax, cx_mid, cur_y, cur_y - ARROW_H + 0.01, color=palette['dark'])
out_bot = cur_y - ARROW_H - BOX_H_INPUT + 0.01
# 确保输出框不低于内容区底部
out_bot = max(out_bot, CONTENT_Y_BOT + 0.01)
rbox(ax, cx + 0.02, out_bot, COL_W - 0.04, BOX_H_INPUT,
     fc=palette['light'], ec=palette['col'], lw=1.3, radius=0.012, zorder=4)
txt(ax, cx_mid, out_bot + BOX_H_INPUT / 2, COT_OUTPUT,
    fs=9, color=palette['text'], weight='bold', zorder=5)

# tagline
txt(ax, cx_mid, TAGLINE_Y, TAGLINES[1], fs=9,
    color=palette['dark'], weight='bold', ha='center')

# ================================================================
# 列 2：结构化输出 (Structured Output) — 绿色系
# ================================================================
cx = COL_X[2]
palette = COLORS[2]
cx_mid = cx + COL_W / 2

start_y = CONTENT_Y_TOP - 0.09 - 0.02
cur_y = start_y

# 输入框
box_bot = cur_y - BOX_H_INPUT
rbox(ax, cx + 0.02, box_bot, COL_W - 0.04, BOX_H_INPUT,
     fc=palette['light'], ec=palette['col'], lw=1.3, radius=0.012, zorder=4)
txt(ax, cx_mid, box_bot + BOX_H_INPUT / 2, SO_INPUT,
    fs=9, color=palette['text'], weight='bold', zorder=5)

arrow_down(ax, cx_mid, box_bot, box_bot - ARROW_H + 0.01, color=palette['dark'])
cur_y = box_bot - ARROW_H

# 输出格式模板框
tmpl_bot = cur_y - BOX_H_TMPL
tmpl_bot = max(tmpl_bot, CONTENT_Y_BOT + 0.01)
rbox(ax, cx + 0.02, tmpl_bot, COL_W - 0.04, BOX_H_TMPL,
     fc=palette['col'], ec=palette['dark'], lw=1.8, radius=0.014, zorder=4)
# 模板标题
txt(ax, cx_mid, tmpl_bot + BOX_H_TMPL - 0.035, SO_TEMPLATE_TITLE,
    fs=8.5, color='white', weight='bold', zorder=5)
# 分隔线（用虚线模拟）
ax.plot([cx + 0.025, cx + COL_W - 0.025],
        [tmpl_bot + BOX_H_TMPL - 0.058, tmpl_bot + BOX_H_TMPL - 0.058],
        color='white', linewidth=0.8, linestyle='--',
        transform=ax.transAxes, zorder=5)
# 模板正文（左对齐，等宽感）
txt(ax, cx + 0.05, tmpl_bot + BOX_H_TMPL * 0.42, SO_TEMPLATE_BODY,
    fs=8, color='#DCEDC8', ha='left', va='center', zorder=5, ls=1.5)

# tagline
txt(ax, cx_mid, TAGLINE_Y, TAGLINES[2], fs=9,
    color=palette['dark'], weight='bold', ha='center')

# ================================================================
# 保存
# ================================================================
plt.tight_layout(pad=0.3)
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_prompt_engineering.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f'OK: {out_path}')
