import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import numpy as np

# ── 全局样式 ────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'Arial Unicode MS',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 150,
})

# ── 画布 ─────────────────────────────────────────────────────
fig_w_px, fig_h_px, dpi = 1200, 1000, 150
fig, ax = plt.subplots(figsize=(fig_w_px / dpi, fig_h_px / dpi))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# ── 调色板 ───────────────────────────────────────────────────
C_BLUE   = '#1E88E5'   # 工具接口层
C_GREEN  = '#43A047'   # 消息结构化层
C_ORANGE = '#FF8F00'   # 统一模型接口层
C_LIGHT  = '#F5F5F5'   # 内容框背景
C_RED    = '#E53935'
C_PURPLE = '#8E24AA'
C_GBLUE  = '#1565C0'

ALPHA_BG = 0.12        # 大层块背景透明度


# ─────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────

def fancy_rect(ax, x, y, w, h, fc, ec, radius=0.3, lw=2.0, alpha=1.0, zorder=2):
    """绘制圆角矩形（FancyBboxPatch）"""
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        alpha=alpha, zorder=zorder
    )
    ax.add_patch(box)
    return box


def small_box(ax, x, y, w, h, text, fc='#E3F2FD', ec='#90CAF9',
              fontsize=7.5, color='#1A237E', zorder=4):
    """绘制小代码框"""
    fancy_rect(ax, x, y, w, h, fc=fc, ec=ec, radius=0.15, lw=1.2, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text,
            ha='center', va='center', fontsize=fontsize,
            color=color, fontfamily='Arial Unicode MS', zorder=zorder + 1,
            wrap=False)


def side_note(ax, x, y, text, color, fontsize=8):
    """右侧注解文字（带竖线）"""
    ax.plot([x, x], [y - 0.05, y + 0.05], color=color, lw=0, solid_capstyle='round')
    ax.text(x, y, text, ha='left', va='center', fontsize=fontsize,
            color=color, style='italic', zorder=5)


def bidirect_arrow(ax, x, y_top, y_bot, color='#757575'):
    """层间双向箭头"""
    ax.annotate('', xy=(x, y_bot), xytext=(x, y_top),
                arrowprops=dict(arrowstyle='<->', color=color, lw=1.6))


# ─────────────────────────────────────────────────────────────
# 顶部标题
# ─────────────────────────────────────────────────────────────
ax.text(6, 9.55, 'LangChain 统一抽象层',
        ha='center', va='center', fontsize=13, fontweight='bold',
        color='#212121', zorder=5)
ax.plot([1.2, 10.8], [9.25, 9.25], color='#BDBDBD', lw=1.0)


# ─────────────────────────────────────────────────────────────
# 第三层：工具接口层  (y: 7.5 ~ 9.0)
# ─────────────────────────────────────────────────────────────
LAYER3_Y0, LAYER3_Y1 = 7.35, 9.05
fancy_rect(ax, 0.5, LAYER3_Y0, 9.5, LAYER3_Y1 - LAYER3_Y0,
           fc=C_BLUE, ec=C_BLUE, radius=0.35, lw=0, alpha=ALPHA_BG, zorder=1)
fancy_rect(ax, 0.5, LAYER3_Y0, 9.5, LAYER3_Y1 - LAYER3_Y0,
           fc='none', ec=C_BLUE, radius=0.35, lw=2.0, alpha=1.0, zorder=2)

# 层标题
ax.text(1.15, (LAYER3_Y0 + LAYER3_Y1) / 2, '工具\n接口\n层',
        ha='center', va='center', fontsize=10, fontweight='bold',
        color=C_BLUE, zorder=5)

# 三个小框
tools = [
    '@tool search_legal_knowledge',
    '@tool format_annotation',
    '@tool classify_result',
]
box_w, box_h = 2.55, 0.55
box_y = (LAYER3_Y0 + LAYER3_Y1) / 2 - box_h / 2
starts_x = [1.65, 4.35, 7.05]
for sx, txt in zip(starts_x, tools):
    small_box(ax, sx, box_y, box_w, box_h, txt,
              fc='#E3F2FD', ec='#90CAF9', fontsize=8.0, color='#0D47A1')

# 右侧注解
ax.text(10.15, (LAYER3_Y0 + LAYER3_Y1) / 2,
        '@tool 装饰器\n→ 自动生成工具描述',
        ha='left', va='center', fontsize=8, color=C_BLUE,
        style='italic', zorder=5)

# ─────────────────────────────────────────────────────────────
# 层间箭头 (3 → 2)
# ─────────────────────────────────────────────────────────────
bidirect_arrow(ax, 5.75, LAYER3_Y0 - 0.02, 4.78, color='#9E9E9E')

# ─────────────────────────────────────────────────────────────
# 第二层：消息结构化层  (y: 3.8 ~ 7.1)
# ─────────────────────────────────────────────────────────────
LAYER2_Y0, LAYER2_Y1 = 4.65, 7.10
fancy_rect(ax, 0.5, LAYER2_Y0, 9.5, LAYER2_Y1 - LAYER2_Y0,
           fc=C_GREEN, ec=C_GREEN, radius=0.35, lw=0, alpha=ALPHA_BG, zorder=1)
fancy_rect(ax, 0.5, LAYER2_Y0, 9.5, LAYER2_Y1 - LAYER2_Y0,
           fc='none', ec=C_GREEN, radius=0.35, lw=2.0, alpha=1.0, zorder=2)

ax.text(1.15, (LAYER2_Y0 + LAYER2_Y1) / 2, '消息\n结构\n化层',
        ha='center', va='center', fontsize=10, fontweight='bold',
        color=C_GREEN, zorder=5)

# 两个消息框（竖排居中）
msg_w, msg_h = 6.0, 0.58
msg_cx = 5.75
msg2_y = (LAYER2_Y0 + LAYER2_Y1) / 2 + 0.05
msg1_y = msg2_y - msg_h - 0.28

small_box(ax, msg_cx - msg_w / 2, msg1_y, msg_w, msg_h,
          'SystemMessage("你是禁飞区判别专家…")',
          fc='#E8F5E9', ec='#A5D6A7', fontsize=8.5, color='#1B5E20')
small_box(ax, msg_cx - msg_w / 2, msg2_y, msg_w, msg_h,
          'HumanMessage([图像, 文字提示词])',
          fc='#E8F5E9', ec='#A5D6A7', fontsize=8.5, color='#1B5E20')

ax.text(10.15, (LAYER2_Y0 + LAYER2_Y1) / 2,
        '统一消息格式\n→ 自动转为各厂商 JSON',
        ha='left', va='center', fontsize=8, color=C_GREEN,
        style='italic', zorder=5)

# ─────────────────────────────────────────────────────────────
# 层间箭头 (2 → 1)
# ─────────────────────────────────────────────────────────────
bidirect_arrow(ax, 5.75, LAYER2_Y0 - 0.02, 3.73, color='#9E9E9E')

# ─────────────────────────────────────────────────────────────
# 第一层：统一模型接口层  (y: 0.4 ~ 3.55)
# ─────────────────────────────────────────────────────────────
LAYER1_Y0, LAYER1_Y1 = 0.35, 3.58
fancy_rect(ax, 0.5, LAYER1_Y0, 9.5, LAYER1_Y1 - LAYER1_Y0,
           fc=C_ORANGE, ec=C_ORANGE, radius=0.35, lw=0, alpha=ALPHA_BG, zorder=1)
fancy_rect(ax, 0.5, LAYER1_Y0, 9.5, LAYER1_Y1 - LAYER1_Y0,
           fc='none', ec=C_ORANGE, radius=0.35, lw=2.0, alpha=1.0, zorder=2)

ax.text(1.15, (LAYER1_Y0 + LAYER1_Y1) / 2, '统一\n模型\n接口\n层',
        ha='center', va='center', fontsize=10, fontweight='bold',
        color=C_ORANGE, zorder=5)

# 三列 wrapper 框
wrappers = [
    ('ChatOpenAI\n(model="gpt-4o")',              2.15),
    ('ChatAnthropic\n(model="claude-3-5-sonnet")', 5.20),
    ('ChatGoogleGenerativeAI\n(model="gemini-pro")', 8.25),
]
wrap_w, wrap_h = 2.55, 0.80
wrap_y = LAYER1_Y0 + (LAYER1_Y1 - LAYER1_Y0) * 0.55

for txt, cx in wrappers:
    small_box(ax, cx - wrap_w / 2, wrap_y, wrap_w, wrap_h, txt,
              fc='#FFF3E0', ec='#FFCC80', fontsize=8.0, color='#E65100')

# 向下小箭头
arrow_y_top = wrap_y - 0.06
arrow_y_bot = wrap_y - 0.42
for _, cx in wrappers:
    ax.annotate('', xy=(cx, arrow_y_bot), xytext=(cx, arrow_y_top),
                arrowprops=dict(arrowstyle='->', color='#757575', lw=1.4))

# API 小框
apis = [
    ('OpenAI API',    2.15, C_RED),
    ('Anthropic API', 5.20, C_PURPLE),
    ('Google API',    8.25, C_GBLUE),
]
api_w, api_h = 2.0, 0.50
api_y = LAYER1_Y0 + 0.22

for label, cx, color in apis:
    fancy_rect(ax, cx - api_w / 2, api_y, api_w, api_h,
               fc=color, ec=color, radius=0.2, lw=0, alpha=0.15, zorder=3)
    fancy_rect(ax, cx - api_w / 2, api_y, api_w, api_h,
               fc='none', ec=color, radius=0.2, lw=1.8, alpha=1.0, zorder=4)
    ax.text(cx, api_y + api_h / 2, label,
            ha='center', va='center', fontsize=9,
            fontweight='bold', color=color, zorder=5)

# 右侧注解
ax.text(10.15, (LAYER1_Y0 + LAYER1_Y1) / 2,
        '.invoke(messages)\n统一接口',
        ha='left', va='center', fontsize=8, color=C_ORANGE,
        style='italic', zorder=5)

# ─────────────────────────────────────────────────────────────
# 保存
# ─────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.3)
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_langchain_arch.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"OK: {out_path}")
