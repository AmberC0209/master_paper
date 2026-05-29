import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── 全局样式 ──────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Heiti TC', 'PingFang SC', 'STHeiti', 'Arial Unicode MS',
                        'Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
})

# 配色
C_INPUT   = '#1E88E5'   # 输入蓝
C_DEC     = '#1565C0'   # 解码器深蓝
C_PRED    = '#FF8F00'   # 预测词元橙
C_OUT     = '#43A047'   # 输出绿
C_LIMIT   = '#E53935'   # 限制红
C_ANNOT   = '#F5F5F5'   # 注释灰背景
C_WHITE   = '#FFFFFF'
C_DARK    = '#212121'

fig, ax = plt.subplots(figsize=(1400/94, 650/94))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.5)
ax.axis('off')

# ── 辅助函数 ──────────────────────────────────────────────
def rounded_rect(ax, x, y, w, h, color, alpha=1.0, lw=1.5,
                 edgecolor=None, radius=0.25, zorder=2):
    ec = edgecolor if edgecolor else color
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         facecolor=color, edgecolor=ec,
                         linewidth=lw, alpha=alpha, zorder=zorder)
    ax.add_patch(box)
    return box

def text(ax, x, y, s, fs=14, color='white', ha='center', va='center',
         bold=False, zorder=5, wrap=False):
    fw = 'bold' if bold else 'normal'
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va,
            fontweight=fw, zorder=zorder,
            multialignment='center')

def arrow(ax, x1, y1, x2, y2, color='#666666', lw=1.5,
          style='->', zorder=3, linestyle='solid'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style,
                                color=color,
                                lw=lw,
                                linestyle=linestyle,
                                connectionstyle='arc3,rad=0'))

# ═══════════════════════════════════════════════════════════
# 1. 输入词元序列（左侧三个蓝色圆角矩形）
# ═══════════════════════════════════════════════════════════
tokens = ['机场', '跑道', '附近']
tok_x0 = 0.5
tok_y  = 3.4
tok_w  = 1.0
tok_h  = 0.65
tok_gap = 0.25

for i, tok in enumerate(tokens):
    tx = tok_x0 + i * (tok_w + tok_gap)
    # 深蓝底
    rounded_rect(ax, tx, tok_y, tok_w, tok_h,
                 color=C_INPUT, edgecolor='#1565C0', lw=2, radius=0.18)
    text(ax, tx + tok_w/2, tok_y + tok_h/2, tok, fs=14, bold=True)

# 标签
text(ax, tok_x0 + (3*tok_w + 2*tok_gap)/2, tok_y - 0.55,
     '输入词元序列（tokens）', fs=14, color='#424242', bold=False)

# 上方小连接箭头（三个框之间）→ 装饰性
for i in range(len(tokens) - 1):
    ax_mid = tok_x0 + (i+1)*(tok_w + tok_gap) - tok_gap/2
    arrow(ax, tok_x0 + (i+1)*tok_w + i*tok_gap + tok_w,
          tok_y + tok_h/2,
          tok_x0 + (i+1)*(tok_w + tok_gap),
          tok_y + tok_h/2,
          color='#90CAF9', lw=1.2)

# 从最后一个词元到解码器的箭头（水平）
last_tok_right = tok_x0 + 3*(tok_w + tok_gap) - tok_gap
dec_left = 4.2
arrow(ax, last_tok_right, tok_y + tok_h/2,
      dec_left, tok_y + tok_h/2,
      color='#666666', lw=2)

# ═══════════════════════════════════════════════════════════
# 2. Transformer 解码器（中间大框）
# ═══════════════════════════════════════════════════════════
dec_x = 4.2
dec_y = 1.8
dec_w = 4.2
dec_h = 3.6

# 外框
rounded_rect(ax, dec_x, dec_y, dec_w, dec_h,
             color='#1A237E', edgecolor=C_DEC, lw=2.5, radius=0.35, zorder=2)

# 标题栏
rounded_rect(ax, dec_x, dec_y + dec_h - 0.7, dec_w, 0.7,
             color=C_DEC, edgecolor=C_DEC, lw=0, radius=0.2, zorder=3)
text(ax, dec_x + dec_w/2, dec_y + dec_h - 0.35,
     'Transformer 解码器', fs=14, bold=True, color=C_WHITE, zorder=4)

# 内部层叠示意：3条横线框
layer_colors = ['#283593', '#303F9F', '#3949AB']
for k in range(3):
    lx = dec_x + 0.3
    ly = dec_y + 0.95 + k * 0.62
    lw2 = dec_w - 0.6
    lh2 = 0.52
    rounded_rect(ax, lx, ly, lw2, lh2,
                 color=layer_colors[k],
                 edgecolor='#5C6BC0', lw=1.2, radius=0.15, zorder=3)
    text(ax, lx + lw2/2, ly + lh2/2,
         'Self-Attn  +  FFN', fs=14, color='#C5CAE9', zorder=4)

# 中央标注
text(ax, dec_x + dec_w/2, dec_y + 2.75,
     '自注意力机制\n+ 前馈网络', fs=14, color='#E8EAF6', bold=True, zorder=4)

# × N 层
text(ax, dec_x + dec_w/2, dec_y + 0.45,
     '× N 层', fs=14, color='#9FA8DA', zorder=4)

# 从解码器到预测词元的箭头
pred_left = dec_x + dec_w
pred_box_x = pred_left + 0.45
arrow(ax, pred_left, dec_y + dec_h/2,
      pred_box_x, dec_y + dec_h/2,
      color='#666666', lw=2)

# ═══════════════════════════════════════════════════════════
# 3. 预测词元（橙色框）
# ═══════════════════════════════════════════════════════════
pb_x = pred_box_x
pb_y = tok_y - 0.12
pb_w = 1.1
pb_h = 0.85

rounded_rect(ax, pb_x, pb_y, pb_w, pb_h,
             color=C_PRED, edgecolor='#E65100', lw=2.2, radius=0.2)
text(ax, pb_x + pb_w/2, pb_y + pb_h/2 + 0.05,
     '禁', fs=16, bold=True, color=C_WHITE)

# 标签
text(ax, pb_x + pb_w/2, pb_y - 0.45,
     '概率最大词元', fs=14, color='#424242')

# ── 自回归反馈虚线箭头 ──
# 从橙色框底部向下，再向左，再向上到第一个词元序列后方（弯折线）
ax.annotate('',
            xy=(tok_x0 + 3*(tok_w+tok_gap) - tok_gap, tok_y - 0.0),
            xytext=(pb_x + pb_w/2, pb_y),
            arrowprops=dict(
                arrowstyle='->',
                color='#FF6F00',
                lw=1.6,
                linestyle='dashed',
                connectionstyle='arc3,rad=-0.4'
            ))

# 箭头旁标注
ax.text(7.55, tok_y - 1.25,
        '追加到输入，继续预测',
        fontsize=14, color='#BF360C', ha='center', style='italic', zorder=5)

# 从预测框到最终输出的箭头
out_left = pb_x + pb_w
out_box_x = out_left + 0.45
arrow(ax, out_left, pb_y + pb_h/2,
      out_box_x, pb_y + pb_h/2,
      color='#666666', lw=2)

# ═══════════════════════════════════════════════════════════
# 4. 最终输出（绿色框）
# ═══════════════════════════════════════════════════════════
ob_x = out_box_x
ob_y = tok_y - 0.42
ob_w = 1.65
ob_h = 1.5

rounded_rect(ax, ob_x, ob_y, ob_w, ob_h,
             color=C_OUT, edgecolor='#2E7D32', lw=2.2, radius=0.2)
text(ax, ob_x + ob_w/2, ob_y + ob_h/2,
     '机场跑道附近\n禁止飞行区域', fs=14, bold=True, color=C_WHITE)

# 标签
text(ax, ob_x + ob_w/2, ob_y - 0.45,
     '生成的完整文本', fs=14, color='#424242')

# ═══════════════════════════════════════════════════════════
# 5. 底部注释区（浅灰色背景框）
# ═══════════════════════════════════════════════════════════
ann_x = 0.35
ann_y = 0.12
ann_w = 13.3
ann_h = 1.3

rounded_rect(ax, ann_x, ann_y, ann_w, ann_h,
             color=C_ANNOT, edgecolor='#BDBDBD', lw=1.2, radius=0.2, alpha=1.0)

# 主注释
ax.text(ann_x + ann_w/2, ann_y + ann_h - 0.42,
        '预训练阶段：在万亿词元语料上学习语言模式，将知识压缩至模型权重',
        fontsize=14, color='#424242', ha='center', va='center',
        fontweight='normal', zorder=5)

# 红色限制标注
limit_y = ann_y + 0.32
gap = 2.5
cx = ann_x + ann_w/2
ax.text(cx - gap/2, limit_y,
        '✗  知识截止日期',
        fontsize=14, color=C_LIMIT, ha='center', va='center',
        fontweight='bold', zorder=5)
ax.text(cx + gap/2, limit_y,
        '✗  长尾专业知识不足',
        fontsize=14, color=C_LIMIT, ha='center', va='center',
        fontweight='bold', zorder=5)

# ═══════════════════════════════════════════════════════════
# 6. 整体标题
# ═══════════════════════════════════════════════════════════
ax.text(7.0, 6.2,
        '大语言模型自回归生成过程',
        fontsize=14, color='#212121', ha='center', va='center',
        fontweight='bold', zorder=5)

plt.tight_layout(pad=0.3)
out_path = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig04_llm_arch.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f"OK: {out_path}")
