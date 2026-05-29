import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial Unicode MS', 'PingFang SC', 'Heiti TC', 'Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
})

# ── 画布 ─────────────────────────────────────────────────
fig_w_inch = 1400 / 150
fig_h_inch = 700 / 150
fig, ax = plt.subplots(figsize=(fig_w_inch, fig_h_inch))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis('off')
fig.patch.set_facecolor('#FAFAFA')

# ── 颜色定义 ─────────────────────────────────────────────
C_VISION  = '#1E88E5'   # 视觉编码器蓝
C_PROJ    = '#FF8F00'   # 投影层橙
C_LM      = '#1565C0'   # 语言模型深蓝
C_OUT     = '#43A047'   # 输出绿
C_IN_IMG  = '#1A237E'   # 输入遥感影像深蓝
C_IN_TXT  = '#546E7A'   # 输入文本灰
C_ARROW   = '#37474F'

# ── 工具函数 ─────────────────────────────────────────────
def fancy_rect(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.25, alpha=1.0, zorder=2):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={radius}',
        linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha, zorder=zorder
    )
    ax.add_patch(rect)
    return rect

def arrow(ax, x0, y0, x1, y1, label='', color=C_ARROW, lw=2.0, zorder=3):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=16),
                zorder=zorder)
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx, my + 0.18, label, ha='center', va='bottom',
                fontsize=8, color=color, style='italic', zorder=zorder+1)

def center_text(ax, x, y, text, color='white', fs=10, bold=False, va='center'):
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va=va, fontsize=fs,
            color=color, fontweight=weight, zorder=5,
            linespacing=1.5)

# ═══════════════════════════════════════════════════════════
# 布局参数
# ═══════════════════════════════════════════════════════════
TOP_Y   = 5.8    # 主模块顶部
BOT_Y   = 2.5    # 主模块底部
MID_Y   = (TOP_Y + BOT_Y) / 2
MOD_H   = TOP_Y - BOT_Y   # 3.3

# X 坐标（左边界）
X_INP   = 0.3    # 输入区
X_VIS   = 2.2    # 视觉编码器
X_PRJ   = 5.6    # 投影层
X_LM    = 7.8    # 语言模型
X_OUT   = 11.4   # 输出

W_VIS   = 3.1
W_PRJ   = 1.9
W_LM    = 3.3
W_OUT   = 1.9

# ───────────────────────────────────────────────────────────
# 0. 背景底板（轻描淡写）
# ───────────────────────────────────────────────────────────
bg = mpatches.FancyBboxPatch(
    (0.1, 1.0), 13.8, 5.5,
    boxstyle='round,pad=0,rounding_size=0.4',
    linewidth=1, edgecolor='#CFD8DC', facecolor='white', zorder=0
)
ax.add_patch(bg)

# ═══════════════════════════════════════════════════════════
# 1. 输入层
# ═══════════════════════════════════════════════════════════
# -- 遥感影像输入框 --
img_x, img_y, img_w, img_h = X_INP, MID_Y + 0.25, 1.55, 1.4
fancy_rect(ax, img_x, img_y, img_w, img_h,
           fc='#E3F2FD', ec=C_IN_IMG, lw=2, radius=0.15)

# 小方格模拟影像
n = 4
cell_w = img_w * 0.8 / n
cell_h = img_h * 0.55 / n
cx0 = img_x + img_w * 0.1
cy0 = img_y + img_h * 0.4
for i in range(n):
    for j in range(n):
        shade = 0.35 + 0.15 * ((i + j) % 3)
        col = (shade * 0.3, shade * 0.5, shade)
        r = plt.Rectangle((cx0 + i * cell_w, cy0 + j * cell_h),
                           cell_w * 0.9, cell_h * 0.9,
                           color=col, zorder=4)
        ax.add_patch(r)
ax.text(img_x + img_w / 2, img_y + 0.16, '遥感影像',
        ha='center', va='center', fontsize=8.5,
        color=C_IN_IMG, fontweight='bold', zorder=5)

# -- 文本提示框 --
txt_x, txt_y, txt_w, txt_h = X_INP, MID_Y - 1.8, 1.55, 1.35
fancy_rect(ax, txt_x, txt_y, txt_w, txt_h,
           fc='#ECEFF1', ec=C_IN_TXT, lw=1.8, radius=0.15)
ax.text(txt_x + txt_w / 2, txt_y + txt_h / 2 + 0.15,
        '文字提示词', ha='center', va='center',
        fontsize=8.5, color=C_IN_TXT, fontweight='bold', zorder=5)
ax.text(txt_x + txt_w / 2, txt_y + txt_h / 2 - 0.22,
        '（法律上下文）', ha='center', va='center',
        fontsize=7.5, color=C_IN_TXT, zorder=5)

# 输入区到视觉编码器的箭头（图像路径）
arrow(ax, img_x + img_w, img_y + img_h / 2,
      X_VIS, MID_Y + 0.6, color=C_IN_IMG, lw=1.8)
# 输入区到语言模型的箭头（文本路径，跨越多个模块，从下方穿过）
ax.annotate('', xy=(X_LM, MID_Y - 1.0), xytext=(txt_x + txt_w, txt_y + txt_h / 2),
            arrowprops=dict(arrowstyle='->', color=C_IN_TXT,
                            lw=1.8, mutation_scale=14,
                            connectionstyle='arc3,rad=-0.35'),
            zorder=3)
ax.text(5.4, 1.55, '文本词元', ha='center', va='center',
        fontsize=7.5, color=C_IN_TXT, style='italic', zorder=5)

# ═══════════════════════════════════════════════════════════
# 2. 视觉编码器
# ═══════════════════════════════════════════════════════════
fancy_rect(ax, X_VIS, BOT_Y, W_VIS, MOD_H,
           fc='#E3F2FD', ec=C_VISION, lw=2.5, radius=0.3, alpha=0.95)

# 内部 patch 网格（4×4）
GRID = 4
g_x0 = X_VIS + 0.35
g_y0 = BOT_Y + 1.0
g_sz = (W_VIS - 0.7) / GRID
for i in range(GRID):
    for j in range(GRID):
        shade = 0.55 + 0.12 * ((i + j) % 3)
        clr = (shade * 0.3, shade * 0.65, 1.0 * shade)
        r = plt.Rectangle((g_x0 + i * g_sz, g_y0 + j * g_sz),
                           g_sz * 0.87, g_sz * 0.87,
                           color=clr, zorder=4, linewidth=0.5,
                           edgecolor='white')
        ax.add_patch(r)

center_text(ax, X_VIS + W_VIS / 2, BOT_Y + MOD_H - 0.45,
            '视觉编码器', color=C_VISION, fs=11, bold=True)
center_text(ax, X_VIS + W_VIS / 2, BOT_Y + MOD_H - 0.82,
            '(ViT / CLIP)', color=C_VISION, fs=9)
center_text(ax, X_VIS + W_VIS / 2, BOT_Y + 0.52,
            '图像 → Patch 序列', color='#1565C0', fs=8.5)
center_text(ax, X_VIS + W_VIS / 2, BOT_Y + 0.22,
            '（N 个图像词元）', color='#546E7A', fs=8)

# ═══════════════════════════════════════════════════════════
# 3. 跨模态投影层
# ═══════════════════════════════════════════════════════════
fancy_rect(ax, X_PRJ, BOT_Y + 0.6, W_PRJ, MOD_H - 1.2,
           fc='#FFF8E1', ec=C_PROJ, lw=2.5, radius=0.25, alpha=0.95)

center_text(ax, X_PRJ + W_PRJ / 2, BOT_Y + 0.6 + (MOD_H - 1.2) / 2 + 0.35,
            '跨模态投影层', color=C_PROJ, fs=10, bold=True)
center_text(ax, X_PRJ + W_PRJ / 2, BOT_Y + 0.6 + (MOD_H - 1.2) / 2 - 0.05,
            'Cross-Modal', color=C_PROJ, fs=8.5)
center_text(ax, X_PRJ + W_PRJ / 2, BOT_Y + 0.6 + (MOD_H - 1.2) / 2 - 0.38,
            'Projection', color=C_PROJ, fs=8.5)

center_text(ax, X_PRJ + W_PRJ / 2, BOT_Y + 0.28,
            '维度对齐', color='#5D4037', fs=8.5)
center_text(ax, X_PRJ + W_PRJ / 2, BOT_Y + 0.0,
            '图像特征 → 语言空间', color='#795548', fs=7.8)

# ═══════════════════════════════════════════════════════════
# 4. 自回归语言模型
# ═══════════════════════════════════════════════════════════
fancy_rect(ax, X_LM, BOT_Y, W_LM, MOD_H,
           fc='#E8EAF6', ec=C_LM, lw=2.5, radius=0.3, alpha=0.95)

# 层叠横线
n_layers = 4
ly_x0 = X_LM + 0.35
ly_x1 = X_LM + W_LM - 0.35
ly_y_start = BOT_Y + 1.05
ly_gap = 0.48
for k in range(n_layers):
    yy = ly_y_start + k * ly_gap
    alpha_k = 0.45 + 0.15 * k
    ax.plot([ly_x0, ly_x1], [yy, yy],
            color=C_LM, lw=5, alpha=alpha_k,
            solid_capstyle='round', zorder=4)
# 小方块装饰
for k in range(n_layers):
    yy = ly_y_start + k * ly_gap
    r = mpatches.FancyBboxPatch(
        (ly_x0, yy - 0.12), ly_x1 - ly_x0, 0.24,
        boxstyle='round,pad=0,rounding_size=0.08',
        linewidth=0.8, edgecolor=C_LM,
        facecolor='#C5CAE9', alpha=0.6, zorder=4
    )
    ax.add_patch(r)
    ax.text(X_LM + W_LM / 2, yy, f'Transformer Layer {k+1}',
            ha='center', va='center', fontsize=7,
            color=C_LM, zorder=5)

center_text(ax, X_LM + W_LM / 2, BOT_Y + MOD_H - 0.42,
            'Transformer 解码器', color=C_LM, fs=11, bold=True)
center_text(ax, X_LM + W_LM / 2, BOT_Y + 0.52,
            '图像词元 + 文本词元', color='#283593', fs=8.5)
center_text(ax, X_LM + W_LM / 2, BOT_Y + 0.22,
            '统一自回归推理', color='#3949AB', fs=8.5)

# ═══════════════════════════════════════════════════════════
# 5. 输出层
# ═══════════════════════════════════════════════════════════
fancy_rect(ax, X_OUT, MID_Y - 0.8, W_OUT, 1.6,
           fc='#E8F5E9', ec=C_OUT, lw=2.5, radius=0.25, alpha=0.95)
center_text(ax, X_OUT + W_OUT / 2, MID_Y + 0.12,
            '判别结果', color=C_OUT, fs=10.5, bold=True)
center_text(ax, X_OUT + W_OUT / 2, MID_Y - 0.28,
            '+ 推理链', color=C_OUT, fs=9.5)

# ═══════════════════════════════════════════════════════════
# 6. 模块间箭头
# ═══════════════════════════════════════════════════════════
# 视觉编码器 → 投影层
arrow(ax, X_VIS + W_VIS, MID_Y + 0.3,
      X_PRJ, MID_Y + 0.3,
      label='Patch 词元序列', color=C_VISION, lw=2.2)

# 投影层 → 语言模型
arrow(ax, X_PRJ + W_PRJ, MID_Y + 0.3,
      X_LM, MID_Y + 0.3,
      label='对齐后的视觉特征', color=C_PROJ, lw=2.2)

# 语言模型 → 输出
arrow(ax, X_LM + W_LM, MID_Y,
      X_OUT, MID_Y,
      label='联合序列', color=C_LM, lw=2.2)

# ═══════════════════════════════════════════════════════════
# 7. 底部支持模型标注
# ═══════════════════════════════════════════════════════════
models = ['GPT-4o', 'Claude 3.5 Sonnet', 'Gemini Pro Vision']
model_colors = ['#1565C0', '#546E7A', '#2E7D32']
xs = [3.8, 6.6, 9.5]
for name, color, x in zip(models, model_colors, xs):
    r = mpatches.FancyBboxPatch(
        (x - 1.0, 1.15), 2.0, 0.52,
        boxstyle='round,pad=0,rounding_size=0.15',
        linewidth=1.2, edgecolor=color,
        facecolor='white', alpha=0.9, zorder=5
    )
    ax.add_patch(r)
    ax.text(x, 1.41, name, ha='center', va='center',
            fontsize=8.5, color=color, fontweight='bold', zorder=6)

ax.text(1.85, 1.41, '支持模型：', ha='center', va='center',
        fontsize=8.5, color='#546E7A', zorder=6)

# ═══════════════════════════════════════════════════════════
# 8. 顶部图题
# ═══════════════════════════════════════════════════════════
ax.text(7.0, 6.6,
        '多模态大语言模型（MLLM）三模块架构',
        ha='center', va='center', fontsize=13,
        color='#212121', fontweight='bold', zorder=6)

# ── 保存 ─────────────────────────────────────────────────
OUT = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_mllm_arch.png'
plt.tight_layout(pad=0.5)
plt.savefig(OUT, dpi=150, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print(f'OK: {OUT}')
