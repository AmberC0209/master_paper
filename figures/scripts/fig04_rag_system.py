import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': ['Arial Unicode MS', 'PingFang SC', 'SimHei', 'DejaVu Sans'],
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'figure.dpi': 150,
})

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.set_aspect('equal')
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# ─────────────────────────────────────────────
# 颜色定义
# ─────────────────────────────────────────────
COLOR_OFFLINE_BG  = '#E8F4FD'   # 离线阶段背景
COLOR_ONLINE_BG   = '#FFF8E1'   # 在线阶段背景
COLOR_BOX_FILL    = '#DDEEFF'   # 普通节点填充
COLOR_BOX_STROKE  = '#2C5F8A'   # 边框深蓝
COLOR_DB_FILL     = '#B3D9F7'   # 数据库节点
COLOR_LLM_FILL    = '#FF9800'   # 大模型节点（橙）
COLOR_LLM_STROKE  = '#E65100'
COLOR_OUT_FILL    = '#C8E6C9'   # 输出节点（绿）
COLOR_OUT_STROKE  = '#2E7D32'
COLOR_INPUT_FILL  = '#E3F2FD'   # 输入节点
COLOR_ARROW       = '#424242'   # 箭头颜色
COLOR_DASH_OFFLINE = '#1565C0'  # 离线虚线框颜色
COLOR_DASH_ONLINE  = '#F57F17'  # 在线虚线框颜色

# ─────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────
def draw_rect(ax, x, y, w, h, fc, ec, lw=1.2, radius=0.18, zorder=3):
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)

def draw_cylinder(ax, x, y, w, h, fc, ec, lw=1.2, zorder=3):
    """简化圆柱：矩形 + 顶部椭圆"""
    rx, ry = w/2, h/2
    ew = w
    eh = 0.22  # 椭圆高度
    body = FancyBboxPatch(
        (x - rx, y - ry), w, h - eh/2,
        boxstyle="round,pad=0.0,rounding_size=0.1",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(body)
    # 底部椭圆弧（半圆）
    bot_ell = mpatches.Ellipse((x, y - ry + eh/2), ew, eh,
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder+1)
    ax.add_patch(bot_ell)
    # 顶部椭圆
    top_ell = mpatches.Ellipse((x, y + ry - eh/2), ew, eh,
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder+1)
    ax.add_patch(top_ell)

def draw_doc_icon(ax, x, y, w, h, fc, ec, lw=1.2, zorder=3):
    """文档图标：右上角折角矩形"""
    fold = 0.22
    corners = np.array([
        [x - w/2, y - h/2],
        [x - w/2, y + h/2],
        [x + w/2 - fold, y + h/2],
        [x + w/2, y + h/2 - fold],
        [x + w/2, y - h/2],
        [x - w/2, y - h/2],
    ])
    poly = plt.Polygon(corners, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    # 折角三角
    fold_tri = plt.Polygon([
        [x + w/2 - fold, y + h/2],
        [x + w/2 - fold, y + h/2 - fold],
        [x + w/2, y + h/2 - fold],
    ], closed=True, facecolor='#BBCCDD', edgecolor=ec, linewidth=lw, zorder=zorder+1)
    ax.add_patch(fold_tri)
    # 横线装饰
    for i, ly in enumerate([y + 0.08, y - 0.08, y - 0.24]):
        ax.plot([x - w/2 + 0.1, x + w/2 - 0.15], [ly, ly],
                color=ec, linewidth=0.6, zorder=zorder+2)

def draw_hexagon(ax, x, y, w, h, fc, ec, lw=1.5, zorder=3):
    """六边形"""
    angles = np.linspace(0, 2*np.pi, 7)[:-1] + np.pi/6
    xs = x + (w/2) * np.cos(angles)
    ys = y + (h/2) * np.sin(angles)
    hex_patch = plt.Polygon(list(zip(xs, ys)), closed=True,
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(hex_patch)

def draw_image_icon(ax, x, y, w, h, fc, ec, lw=1.2, zorder=3):
    """图片图标：矩形 + 山峰线"""
    draw_rect(ax, x, y, w, h, fc, ec, lw=lw, radius=0.08, zorder=zorder)
    # 山峰
    mx = [x - w/2 + 0.08, x - w/2 + w*0.35, x - w/2 + w*0.6, x + w/2 - 0.08]
    my = [y - h/2 + 0.12, y + h/2 - 0.28, y - h/2 + 0.3, y - h/2 + 0.12]
    ax.plot(mx, my, color='#5C8FBD', linewidth=0.8, zorder=zorder+2)
    # 太阳点
    ax.plot([x + w/2 - 0.22], [y + h/2 - 0.22],
            'o', color='#F4A020', markersize=4, zorder=zorder+2)

def arrow(ax, x1, y1, x2, y2, label='', color=COLOR_ARROW, lw=1.2, zorder=5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='->', color=color,
                    lw=lw, connectionstyle='arc3,rad=0.0'
                ), zorder=zorder)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.08, my, label, fontsize=7.5, color='#555555',
                ha='left', va='center', zorder=10)

def label(ax, x, y, text, fs=8.5, color='#1A1A2E', ha='center', va='center',
          bold=False, wrap_width=None, zorder=10):
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va,
            fontweight=weight, zorder=zorder,
            wrap=True)

# ─────────────────────────────────────────────
# 阶段背景虚线框
# ─────────────────────────────────────────────
# 离线阶段背景
offline_bg = FancyBboxPatch(
    (0.25, 3.8), 5.1, 4.85,
    boxstyle="round,pad=0.0,rounding_size=0.3",
    facecolor=COLOR_OFFLINE_BG, edgecolor=COLOR_DASH_OFFLINE,
    linewidth=1.5, linestyle='dashed', zorder=1
)
ax.add_patch(offline_bg)

# 在线阶段背景
online_bg = FancyBboxPatch(
    (5.65, 0.25), 8.1, 8.4,
    boxstyle="round,pad=0.0,rounding_size=0.3",
    facecolor=COLOR_ONLINE_BG, edgecolor=COLOR_DASH_ONLINE,
    linewidth=1.5, linestyle='dashed', zorder=1
)
ax.add_patch(online_bg)

# 阶段标签（绘制在背景上）
ax.text(0.55, 8.5, '离线阶段', fontsize=9, color=COLOR_DASH_OFFLINE,
        fontweight='bold', zorder=6,
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                  edgecolor=COLOR_DASH_OFFLINE, linewidth=1))
ax.text(5.85, 8.5, '在线推理阶段', fontsize=9, color=COLOR_DASH_ONLINE,
        fontweight='bold', zorder=6,
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                  edgecolor=COLOR_DASH_ONLINE, linewidth=1))

# ─────────────────────────────────────────────
# 离线阶段节点（纵向排列，左侧）
# ─────────────────────────────────────────────
OX = 2.8   # 离线阶段 X 中心
node_ys = [8.0, 6.95, 6.0, 5.05, 4.1]
node_w, node_h = 4.2, 0.65

# 节点1：法规文档
draw_doc_icon(ax, OX, node_ys[0], node_w, node_h,
              COLOR_INPUT_FILL, COLOR_BOX_STROKE, zorder=3)

# 节点2：文本解析
draw_rect(ax, OX, node_ys[1], node_w, node_h,
          COLOR_BOX_FILL, COLOR_BOX_STROKE, zorder=3)

# 节点3：分块
draw_rect(ax, OX, node_ys[2], node_w, node_h,
          COLOR_BOX_FILL, COLOR_BOX_STROKE, zorder=3)

# 节点4：向量编码
draw_rect(ax, OX, node_ys[3], node_w, node_h,
          COLOR_BOX_FILL, COLOR_BOX_STROKE, zorder=3)

# 节点5：ChromaDB（圆柱）
draw_cylinder(ax, OX, node_ys[4], node_w, node_h + 0.1,
              COLOR_DB_FILL, COLOR_BOX_STROKE, zorder=3)

# 离线阶段箭头
for i in range(len(node_ys) - 1):
    arrow(ax, OX, node_ys[i] - node_h/2,
               OX, node_ys[i+1] + node_h/2 + 0.05)

# ─────────────────────────────────────────────
# 在线推理阶段节点
# ─────────────────────────────────────────────

# --- 三路输入（右侧区域顶部）---
INX_A = 7.3   # 遥感影像
INX_B = 9.7   # 元数据
INX_C = 12.1  # RSCoTr标注
IN_Y  = 8.0
IN_W, IN_H = 2.1, 0.65

draw_image_icon(ax, INX_A, IN_Y, IN_W, IN_H,
                '#E1F5FE', COLOR_BOX_STROKE, zorder=3)
draw_rect(ax, INX_B, IN_Y, IN_W, IN_H,
          COLOR_INPUT_FILL, COLOR_BOX_STROKE, zorder=3)
draw_rect(ax, INX_C, IN_Y, IN_W, IN_H,
          COLOR_INPUT_FILL, COLOR_BOX_STROKE, zorder=3)

# --- 节点6：检索查询构建 ---
N6X, N6Y = 9.7, 6.5
N6W, N6H = 3.6, 0.65
draw_rect(ax, N6X, N6Y, N6W, N6H, COLOR_BOX_FILL, COLOR_BOX_STROKE, zorder=3)

# --- 节点7：Prompt组装（宽节点）---
N7X, N7Y = 9.7, 5.1
N7W, N7H = 7.2, 0.75
draw_rect(ax, N7X, N7Y, N7W, N7H, COLOR_BOX_FILL, COLOR_BOX_STROKE,
          lw=1.5, zorder=3)

# --- 节点8：多模态大模型（六边形）---
N8X, N8Y = 9.7, 3.45
N8W, N8H = 4.2, 1.0
draw_hexagon(ax, N8X, N8Y, N8W, N8H,
             COLOR_LLM_FILL, COLOR_LLM_STROKE, lw=1.8, zorder=3)

# --- 节点9：结构化输出（圆角矩形）---
N9X, N9Y = 9.7, 1.65
N9W, N9H = 7.2, 1.0
draw_rect(ax, N9X, N9Y, N9W, N9H, COLOR_OUT_FILL, COLOR_OUT_STROKE,
          lw=1.8, radius=0.25, zorder=3)

# ─────────────────────────────────────────────
# 在线推理阶段箭头
# ─────────────────────────────────────────────

# 三路输入 → 节点6（检索查询构建）
arrow(ax, INX_C, IN_Y - IN_H/2, N6X + N6W/2 - 0.3, N6Y + N6H/2)
arrow(ax, INX_B, IN_Y - IN_H/2, N6X, N6Y + N6H/2)

# ChromaDB → 节点6（从左侧进入）
arrow(ax, OX + 4.2/2, node_ys[4], N6X - N6W/2, N6Y,
      label='Top-K法律条文', color='#1565C0', lw=1.3)

# 节点6 → 节点7
arrow(ax, N6X, N6Y - N6H/2, N7X, N7Y + N7H/2)

# 三路输入 → 节点7（直接连线）
arrow(ax, INX_A, IN_Y - IN_H/2, N7X - N7W/2 + 0.5, N7Y + N7H/2)
arrow(ax, INX_B, IN_Y - IN_H/2 - 0.05, N7X - 0.3, N7Y + N7H/2)
arrow(ax, INX_C, IN_Y - IN_H/2, N7X + N7W/2 - 0.5, N7Y + N7H/2)

# 节点7 → 节点8
arrow(ax, N7X, N7Y - N7H/2, N8X, N8Y + N8H/2)

# 节点8 → 节点9
arrow(ax, N8X, N8Y - N8H/2, N9X, N9Y + N9H/2)

# ─────────────────────────────────────────────
# 所有文字标签（最后绘制，确保置顶）
# ─────────────────────────────────────────────

# 离线阶段文字
label(ax, OX, node_ys[0] + 0.04,
      '法规PDF文档  ×  8', fs=8.5, bold=True, zorder=12)

label(ax, OX, node_ys[1] + 0.05,
      'PyPDFLoader  文本解析', fs=8.2, zorder=12)

label(ax, OX, node_ys[2] + 0.05,
      'RecursiveTextSplitter  分块  chunk=1000', fs=7.8, zorder=12)

label(ax, OX, node_ys[3] + 0.1,
      'paraphrase-multilingual-MiniLM', fs=7.8, zorder=12)
label(ax, OX, node_ys[3] - 0.12,
      '向量编码  384维', fs=7.8, zorder=12)

label(ax, OX, node_ys[4] + 0.1,
      'ChromaDB  向量索引', fs=8.2, bold=True, zorder=12)
label(ax, OX, node_ys[4] - 0.12,
      '~420 个文本块', fs=7.8, zorder=12)

# 在线阶段输入文字
label(ax, INX_A, IN_Y + 0.04, '遥感影像', fs=8.2, bold=True, zorder=12)
label(ax, INX_B, IN_Y + 0.1, '影像元数据', fs=8.2, bold=True, zorder=12)
label(ax, INX_B, IN_Y - 0.12, '(地理坐标/分辨率)', fs=7.2, zorder=12)
label(ax, INX_C, IN_Y + 0.1, 'RSCoTr 多层级标注', fs=8.2, bold=True, zorder=12)
label(ax, INX_C, IN_Y - 0.12, '(检测框/分割/场景类)', fs=7.2, zorder=12)

# 节点6
label(ax, N6X, N6Y + 0.05,
      '检索查询构建（目标类别关键词）', fs=8.2, zorder=12)

# 节点7
label(ax, N7X, N7Y + 0.12, '多模态 Prompt 组装', fs=8.5, bold=True, zorder=12)
label(ax, N7X, N7Y - 0.12,
      '输入：遥感影像 + 元数据 + 标注结果 + Top-K 法律条文', fs=7.5, zorder=12)

# 节点8（大模型）
label(ax, N8X, N8Y + 0.18, '多模态大语言模型', fs=9.0, bold=True,
      color='white', zorder=12)
label(ax, N8X, N8Y - 0.08, 'GPT-4o / Claude / Gemini', fs=7.8,
      color='white', zorder=12)
label(ax, N8X, N8Y - 0.32, '(在线推理)', fs=7.5,
      color='#FFF3E0', zorder=12)

# 节点9（输出）
label(ax, N9X, N9Y + 0.25, '结构化判定结果', fs=9.5, bold=True,
      color='#1B5E20', zorder=12)
label(ax, N9X, N9Y + 0.0,
      '存在 / 不存在禁飞区   +   法律依据', fs=8.2, color='#2E7D32', zorder=12)
label(ax, N9X, N9Y - 0.25,
      '+ 推理链与置信度说明', fs=8.0, color='#388E3C', zorder=12)

# ─────────────────────────────────────────────
# 整体标题
# ─────────────────────────────────────────────
ax.text(7.0, 8.82,
        '融合RAG的无人机禁飞区智能识别系统架构',
        fontsize=11.5, fontweight='bold', color='#1A237E',
        ha='center', va='center', zorder=12)

plt.tight_layout(pad=0.3)
plt.savefig('/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_rag_system.png',
            dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("OK: figures/fig04_rag_system.png")
