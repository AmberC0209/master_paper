#!/usr/bin/env python3
"""
fig02_risk_distribution.png — 更新版（正样本总计 8,539）
水平堆叠柱状图：每行=一个风险要素（R1~R5），颜色段=数据来源贡献
行末标注占比百分比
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
risk_labels = [
    'R1 机场与净空区',
    'R2 核化设施',
    'R3 油气储运',
    'R4 人员密集区',
    'R5 交通/工业枢纽',
]

aid_vals    = [360,   17,  360, 2310, 1420]
dotarsod_vals = [836,  0,  494,  207, 1636]
loveda_vals = [  0,    0,    0,  899,    0]

totals  = [a + d + l for a, d, l in zip(aid_vals, dotarsod_vals, loveda_vals)]
# R1=1196, R2=17, R3=854, R4=3416, R5=3056  → sum=8539
grand   = sum(totals)
pcts    = [t / grand * 100 for t in totals]

# ── 颜色方案 ──────────────────────────────────────────────────────────────────
COLOR_AID     = '#4E79A7'   # 蓝
COLOR_DOTARSOD= '#F28E2B'   # 橙
COLOR_LOVEDA  = '#59A14F'   # 绿

# ── 绘图 ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5.5))
y       = np.arange(len(risk_labels))
h       = 0.5

# 水平堆叠条
b_aid = ax.barh(y, aid_vals, h, color=COLOR_AID,      label='AID',
                edgecolor='white', linewidth=0.5)
b_dota = ax.barh(y, dotarsod_vals, h, left=aid_vals,  color=COLOR_DOTARSOD,
                 label='DOTA&RSOD', edgecolor='white', linewidth=0.5)
left3 = [a + d for a, d in zip(aid_vals, dotarsod_vals)]
b_love = ax.barh(y, loveda_vals, h, left=left3,       color=COLOR_LOVEDA,
                 label='LoveDA', edgecolor='white', linewidth=0.5)

# ── 段内数值标注（仅段宽 > 200 时显示，避免拥挤） ────────────────────────────
MIN_LABEL = 200
for i in range(len(risk_labels)):
    # AID 段
    if aid_vals[i] >= MIN_LABEL:
        ax.text(aid_vals[i] / 2, y[i], f'{aid_vals[i]:,}',
                ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    # DOTA&RSOD 段
    if dotarsod_vals[i] >= MIN_LABEL:
        ax.text(aid_vals[i] + dotarsod_vals[i] / 2, y[i],
                f'{dotarsod_vals[i]:,}',
                ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    # LoveDA 段
    if loveda_vals[i] >= MIN_LABEL:
        ax.text(left3[i] + loveda_vals[i] / 2, y[i],
                f'{loveda_vals[i]:,}',
                ha='center', va='center', fontsize=10, color='white', fontweight='bold')

# ── 行末：合计数 + 占比 ───────────────────────────────────────────────────────
max_total = max(totals)
for i, (t, pct) in enumerate(zip(totals, pcts)):
    ax.text(t + max_total * 0.015, y[i],
            f'{t:,}  ({pct:.1f}%)',
            ha='left', va='center', fontsize=11, color='#333333')

# ── 坐标轴 ────────────────────────────────────────────────────────────────────
ax.set_yticks(y)
ax.set_yticklabels(risk_labels)
ax.set_xlabel('正样本数量（张）')
ax.set_xlim(0, max_total * 1.38)   # 留出右侧标注空间
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))
ax.invert_yaxis()   # R1 在上

# ── 图例（右下） ──────────────────────────────────────────────────────────────
ax.legend(loc='lower right', framealpha=0.9, edgecolor='#cccccc',
          handlelength=1.4, handleheight=0.9)

# ── 副标题：总正样本数 ────────────────────────────────────────────────────────
ax.set_title(f'正样本风险要素来源分布（共 {grand:,} 张）', pad=10)

plt.tight_layout()
out = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig02_risk_distribution.png'
plt.savefig(out, dpi=300, bbox_inches='tight')
plt.close()
print(f'Done: {out}')
