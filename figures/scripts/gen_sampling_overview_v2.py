#!/usr/bin/env python3
"""
fig02_sampling_overview.png — 更新版（AID 全量纳入，总计 16,304）
分组柱状图：左柱=原始规模（浅灰），右柱=纳入量（堆叠：蓝=正，橙=负）
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    'font.family': ['Heiti TC', 'PingFang SC', 'Arial'],
    'axes.unicode_minus': False,
    'font.size': 13,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ── 数据 ──────────────────────────────────────────────────────────────────────
datasets    = ['AID\n（场景分类）', 'DOTA&RSOD\n（目标检测）', 'LoveDA\n（语义分割）']
raw_sizes   = [10000, 3782, 5987]
pos_counts  = [4840,  2800,  899]
neg_counts  = [5160,   982, 1623]
pos_rates   = ['48.4%', '74.0%', '35.7%']   # 正样本率标注

selected    = [p + n for p, n in zip(pos_counts, neg_counts)]  # [10000, 3782, 2522]

# ── 颜色方案（学术 muted） ────────────────────────────────────────────────────
COLOR_RAW  = '#C8C8C8'   # 浅灰：原始规模
COLOR_POS  = '#4E79A7'   # 蓝：正样本
COLOR_NEG  = '#F28E2B'   # 橙：负样本

# ── 布局：每组两根柱子，间距适中 ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
x       = np.arange(len(datasets))
w       = 0.32          # 单柱宽度
gap     = 0.04          # 两柱之间间距

x_raw  = x - (w / 2 + gap / 2)   # 左柱（原始规模）
x_sel  = x + (w / 2 + gap / 2)   # 右柱（纳入量堆叠）

# ── 绘制柱子 ──────────────────────────────────────────────────────────────────
ax.bar(x_raw, raw_sizes, w, color=COLOR_RAW, label='原始规模',
       edgecolor='#999999', linewidth=0.6)

bars_pos = ax.bar(x_sel, pos_counts, w, color=COLOR_POS, label='纳入正样本',
                  edgecolor='white', linewidth=0.5)
bars_neg = ax.bar(x_sel, neg_counts, w, bottom=pos_counts, color=COLOR_NEG,
                  label='纳入负样本', edgecolor='white', linewidth=0.5)

# ── 原始规模柱顶数值 ──────────────────────────────────────────────────────────
for i, r in enumerate(raw_sizes):
    ax.text(x_raw[i], r + 120, f'{r:,}',
            ha='center', va='bottom', fontsize=11, color='#555555')

# ── 纳入量柱顶：总纳入数 + 正样本率 ──────────────────────────────────────────
for i, (s, rate) in enumerate(zip(selected, pos_rates)):
    ax.text(x_sel[i], s + 120, f'{s:,}',
            ha='center', va='bottom', fontsize=11, color='#333333', fontweight='bold')
    ax.text(x_sel[i], s + 440, f'正样本率 {rate}',
            ha='center', va='bottom', fontsize=10, color='#555555',
            style='italic')

# ── 堆叠柱内部数值（正/负各段中心） ──────────────────────────────────────────
for i, (p, n) in enumerate(zip(pos_counts, neg_counts)):
    # 正样本段（下段）
    if p > 300:
        ax.text(x_sel[i], p / 2, f'{p:,}',
                ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    # 负样本段（上段）
    if n > 300:
        ax.text(x_sel[i], p + n / 2, f'{n:,}',
                ha='center', va='center', fontsize=10, color='white', fontweight='bold')

# ── 坐标轴 ────────────────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylabel('样本数量（张）')
ax.set_ylim(0, max(raw_sizes) * 1.22)
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))

# ── 图例 ──────────────────────────────────────────────────────────────────────
ax.legend(loc='upper right', framealpha=0.9, edgecolor='#cccccc',
          handlelength=1.4, handleheight=0.9)

plt.tight_layout()
out = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_sampling_overview.png'
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print(f'Done: {out}')
