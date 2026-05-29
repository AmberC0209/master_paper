import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
})

# ── 配色 ─────────────────────────────────────────────────────
COL_DET   = '#DDEEFF'   # 浅蓝  —— 检测分支
COL_SEG   = '#DDFBE8'   # 浅绿  —— 分割分支
COL_CLS   = '#FFF0DC'   # 浅橙  —— 分类分支
COL_WGT   = '#EDE8F5'   # 浅紫  —— 动态加权
EDGE_DET  = '#4C72B0'
EDGE_SEG  = '#55A868'
EDGE_CLS  = '#DD8452'
EDGE_WGT  = '#5B3FA6'
EDGE_TOP  = '#333333'
ARROW_CLR = '#666666'

# ── 画布 ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20.8, 16.8))
ax.set_xlim(0, 13)
ax.set_ylim(0, 10.5)
ax.axis('off')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')


# ─────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────
def box(ax, x, y, w, h, text, fc='#F5F5F5', ec='#888888',
        fontsize=14, bold=False, text_color='#111111',
        corner_radius=0.12, ha='center', va='center',
        multiline_spacing=1.4):
    """绘制圆角矩形 + 居中文字（支持 \n 换行）"""
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={corner_radius}',
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3
    )
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize,
            fontweight=weight, color=text_color, zorder=6,
            linespacing=multiline_spacing,
            multialignment='center')


def arrow(ax, x0, y0, x1, y1, color=ARROW_CLR, lw=1.5,
          arrowstyle='->', mutation_scale=14):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=arrowstyle,
                                color=color, lw=lw,
                                mutation_scale=mutation_scale),
                zorder=5)


def brace_arrow(ax, x0, y0, x1, y1, xmid=None,
                color=ARROW_CLR, lw=1.5):
    """折线箭头：(x0,y0) → (xmid, y0) → (xmid, y1) → (x1, y1)"""
    if xmid is None:
        xmid = (x0 + x1) / 2
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle='->',
                    color=color, lw=lw,
                    mutation_scale=13,
                    connectionstyle=f'arc3,rad=0.0'
                ), zorder=5)


def orth_arrow(ax, x0, y0, x1, y1, color=ARROW_CLR, lw=1.5):
    """正交折线箭头（先横后竖）"""
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle='->',
                    color=color, lw=lw,
                    mutation_scale=13,
                    connectionstyle='angle,angleA=0,angleB=90,rad=4'
                ), zorder=5)


def section_bg(ax, x_center, y_top, y_bot, width, fc, ec, label,
               label_color, fontsize=14):
    """绘制列背景色块（含顶部标题栏）"""
    rx = x_center - width / 2
    # 主背景
    bg = FancyBboxPatch(
        (rx, y_bot), width, y_top - y_bot,
        boxstyle='round,pad=0.0,rounding_size=0.18',
        facecolor=fc, edgecolor=ec, linewidth=1.8,
        alpha=0.45, zorder=1
    )
    ax.add_patch(bg)
    # 顶部标题色带
    header = FancyBboxPatch(
        (rx, y_top - 0.45), width, 0.45,
        boxstyle='round,pad=0.0,rounding_size=0.15',
        facecolor=ec, edgecolor=ec, linewidth=0,
        alpha=0.85, zorder=2
    )
    ax.add_patch(header)
    ax.text(x_center, y_top - 0.225, label,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color='white', zorder=3)


# ─────────────────────────────────────────────────────────────
# 布局坐标
# ─────────────────────────────────────────────────────────────
# X 中心：三列
XD, XS, XC = 2.7, 6.5, 10.3   # det / seg / cls
BW = 3.4                        # 列宽

# Y 层级（从上到下）
Y_TOP_BAR   = 10.1   # 顶部"模型输出"标题条
Y_TOP_BOX   = 9.35   # 任务头预测框
Y_MATCH     = 7.85   # 匈牙利匹配
Y_LOSS1     = 6.45   # 第一个损失
Y_LOSS2     = 5.45   # 第二个损失（仅 det/seg）
Y_LOSS3     = 4.45   # 第三个损失（仅 det）
Y_MERGE     = 3.30   # 合并节点 L_xxx
Y_WGT       = 1.65   # 动态加权模块
Y_TOTAL     = 0.45   # 总损失

BOX_W  = 2.80   # 节点宽
BOX_H  = 0.52   # 节点高
LOSS_W = 2.20   # 损失节点宽（稍窄）
LOSS_H = 0.46

# ─────────────────────────────────────────────────────────────
# 列背景
# ─────────────────────────────────────────────────────────────
section_bg(ax, XD, Y_TOP_BAR - 0.02, Y_MERGE - 0.42, BW,
           COL_DET, EDGE_DET, 'Detection Branch', EDGE_DET)
section_bg(ax, XS, Y_TOP_BAR - 0.02, Y_MERGE - 0.42, BW,
           COL_SEG, EDGE_SEG, 'Segmentation Branch', EDGE_SEG)
section_bg(ax, XC, Y_TOP_BAR - 0.02, Y_MERGE - 0.42, BW,
           COL_CLS, EDGE_CLS, 'Classification Branch', EDGE_CLS)

# ─────────────────────────────────────────────────────────────
# 顶部：模型输出总标题
# ─────────────────────────────────────────────────────────────
box(ax, 6.5, Y_TOP_BAR, 9.2, 0.50,
    'Model Output  (Three Task Heads)',
    fc='#333333', ec='#111111',
    fontsize=14, bold=True, text_color='white',
    corner_radius=0.14)

# 分叉箭头：总标题 → 三列任务头
for xdst in [XD, XS, XC]:
    orth_arrow(ax, 6.5, Y_TOP_BAR - 0.26, xdst, Y_TOP_BOX + 0.27,
               color='#555555', lw=1.4)

# ─────────────────────────────────────────────────────────────
# 检测分支
# ─────────────────────────────────────────────────────────────
box(ax, XD, Y_TOP_BOX, BOX_W, BOX_H,
    'Detection Predictions\n(BBox + Class Logits)',
    fc='white', ec=EDGE_DET, fontsize=14)

arrow(ax, XD, Y_TOP_BOX - BOX_H/2, XD, Y_MATCH + BOX_H/2)

box(ax, XD, Y_MATCH, BOX_W, BOX_H,
    'Hungarian Matching\n(One-to-One Assignment)',
    fc='#C8DEFF', ec=EDGE_DET, fontsize=14)

arrow(ax, XD, Y_MATCH - BOX_H/2, XD, Y_LOSS1 + LOSS_H/2)

box(ax, XD, Y_LOSS1, LOSS_W, LOSS_H,
    'Focal Loss  (Classification)',
    fc='white', ec=EDGE_DET, fontsize=14)

arrow(ax, XD, Y_LOSS1 - LOSS_H/2, XD, Y_LOSS2 + LOSS_H/2)

box(ax, XD, Y_LOSS2, LOSS_W, LOSS_H,
    'L1 Loss  (Box Regression)',
    fc='white', ec=EDGE_DET, fontsize=14)

arrow(ax, XD, Y_LOSS2 - LOSS_H/2, XD, Y_LOSS3 + LOSS_H/2)

box(ax, XD, Y_LOSS3, LOSS_W, LOSS_H,
    'GIoU Loss  (Shape Constraint)',
    fc='white', ec=EDGE_DET, fontsize=14)

arrow(ax, XD, Y_LOSS3 - LOSS_H/2, XD, Y_MERGE + BOX_H/2)

box(ax, XD, Y_MERGE, BOX_W * 0.85, BOX_H,
    r'$\mathcal{L}_\mathrm{det}$',
    fc=COL_DET, ec=EDGE_DET, fontsize=14, bold=True)

# ─────────────────────────────────────────────────────────────
# 分割分支
# ─────────────────────────────────────────────────────────────
box(ax, XS, Y_TOP_BOX, BOX_W, BOX_H,
    'Segmentation Predictions\n(Mask Logits)',
    fc='white', ec=EDGE_SEG, fontsize=14)

arrow(ax, XS, Y_TOP_BOX - BOX_H/2, XS, Y_MATCH + BOX_H/2)

box(ax, XS, Y_MATCH, BOX_W, BOX_H,
    'Hungarian Matching\n(One-to-One Assignment)',
    fc='#C2F0D5', ec=EDGE_SEG, fontsize=14)

arrow(ax, XS, Y_MATCH - BOX_H/2, XS, Y_LOSS1 + LOSS_H/2)

box(ax, XS, Y_LOSS1, LOSS_W, LOSS_H,
    'Cross-Entropy Loss',
    fc='white', ec=EDGE_SEG, fontsize=14)

arrow(ax, XS, Y_LOSS1 - LOSS_H/2, XS, Y_LOSS2 + LOSS_H/2)

box(ax, XS, Y_LOSS2, LOSS_W, LOSS_H,
    'Dice Loss',
    fc='white', ec=EDGE_SEG, fontsize=14)

# 虚线占位（对齐用）
ax.plot([XS - 0.6, XS + 0.6], [Y_LOSS3, Y_LOSS3],
        color='#CCCCCC', lw=1.0, linestyle='--', zorder=2)

arrow(ax, XS, Y_LOSS2 - LOSS_H/2, XS, Y_MERGE + BOX_H/2)

box(ax, XS, Y_MERGE, BOX_W * 0.85, BOX_H,
    r'$\mathcal{L}_\mathrm{seg}$',
    fc=COL_SEG, ec=EDGE_SEG, fontsize=14, bold=True)

# ─────────────────────────────────────────────────────────────
# 分类分支
# ─────────────────────────────────────────────────────────────
box(ax, XC, Y_TOP_BOX, BOX_W, BOX_H,
    'Classification Predictions\n(Class Probabilities)',
    fc='white', ec=EDGE_CLS, fontsize=14)

arrow(ax, XC, Y_TOP_BOX - BOX_H/2, XC, Y_LOSS1 + LOSS_H/2 + 0.05)

# 无匈牙利匹配，直接一个损失
box(ax, XC, Y_LOSS1, LOSS_W, LOSS_H,
    'Label-Smoothed\nCross-Entropy Loss',
    fc='white', ec=EDGE_CLS, fontsize=14)

# 占位虚线（对齐）
for yp in [Y_MATCH, Y_LOSS2, Y_LOSS3]:
    ax.plot([XC - 0.5, XC + 0.5], [yp, yp],
            color='#DDDDDD', lw=1.0, linestyle='--', zorder=2)

arrow(ax, XC, Y_LOSS1 - LOSS_H/2, XC, Y_MERGE + BOX_H/2)

box(ax, XC, Y_MERGE, BOX_W * 0.85, BOX_H,
    r'$\mathcal{L}_\mathrm{cls}$',
    fc=COL_CLS, ec=EDGE_CLS, fontsize=14, bold=True)

# ─────────────────────────────────────────────────────────────
# 底部：动态加权模块
# ─────────────────────────────────────────────────────────────
# 三路合并箭头 → 动态加权
for xsrc in [XD, XS, XC]:
    orth_arrow(ax, xsrc, Y_MERGE - BOX_H/2, 6.5, Y_WGT + 0.52,
               color='#555555', lw=1.5)

# 动态加权大框
wgt_box = FancyBboxPatch(
    (1.2, Y_WGT - 0.60), 10.6, 1.20,
    boxstyle='round,pad=0.0,rounding_size=0.18',
    facecolor=COL_WGT, edgecolor=EDGE_WGT, linewidth=2.2, zorder=3
)
ax.add_patch(wgt_box)

# 标题
ax.text(6.5, Y_WGT + 0.45, 'Uncertainty-based Dynamic Weighting',
        ha='center', va='center', fontsize=14, fontweight='bold',
        color=EDGE_WGT, zorder=4)

# 三个 sigma 参数
for xi, (sigma, clr) in enumerate(
        zip([r'$\sigma_\mathrm{det}$',
             r'$\sigma_\mathrm{seg}$',
             r'$\sigma_\mathrm{cls}$'],
            [EDGE_DET, EDGE_SEG, EDGE_CLS])):
    xpos = 3.0 + xi * 3.5
    box(ax, xpos, Y_WGT + 0.05, 2.60, 0.40,
        f'Learnable Parameter  {sigma}',
        fc='white', ec=clr, fontsize=14)

# 公式行
formula = (r'$\mathcal{L} = \frac{1}{2\sigma_\mathrm{det}^2}\mathcal{L}_\mathrm{det}'
           r'+ \frac{1}{2\sigma_\mathrm{seg}^2}\mathcal{L}_\mathrm{seg}'
           r'+ \frac{1}{2\sigma_\mathrm{cls}^2}\mathcal{L}_\mathrm{cls}'
           r'+ \log(\sigma_\mathrm{det}\,\sigma_\mathrm{seg}\,\sigma_\mathrm{cls})$')
ax.text(6.5, Y_WGT - 0.32, formula,
        ha='center', va='center', fontsize=14, color='#1A1A1A',
        zorder=4)

# 动态加权 → 总损失
arrow(ax, 6.5, Y_WGT - 0.60, 6.5, Y_TOTAL + 0.27, lw=2.0)

# 总损失节点
box(ax, 6.5, Y_TOTAL, 4.0, 0.52,
    r'Total Loss  $\mathcal{L}$',
    fc='#333333', ec='#111111',
    fontsize=14, bold=True, text_color='white',
    corner_radius=0.15)

# ─────────────────────────────────────────────────────────────
# 保存
# ─────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.3)
plt.savefig(
    '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_loss_design.png',
    dpi=300, bbox_inches='tight', facecolor='white'
)
plt.close()
print("OK: figures/fig03_loss_design.png")
