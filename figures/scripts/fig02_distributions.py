"""
fig02_distributions.py
生成第二章三张数据集分布图表：
  1. fig02_dota_selection.png   — DOTA各类别原始实例数与风险要素分类
  2. fig02_loveda_selection.png — LoveDA城乡域Building覆盖率分布
  3. fig02_risk_distribution.png — 最终数据集风险要素分布及各数据来源贡献
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import numpy as np
import os

# ============ 全局样式 ============
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams.update({
    'font.family': ['PingFang HK', 'Heiti TC', 'Hiragino Sans GB', 'STHeiti', 'SimHei', 'Arial Unicode MS'],
    'font.size': 14,
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

OUT = '/Users/chenghong/Documents/硕士毕设/master_paper/figures/'
os.makedirs(OUT, exist_ok=True)

# ================================================================
# 图表1：DOTA各类别原始实例数与风险要素分类柱状图
# ================================================================

# 数据（按实例数降序排列）
dota_data = [
    ('small-vehicle',    62048, False),
    ('ship',             46217, False),
    ('large-vehicle',    21806, False),
    ('plane',            12584, True),
    ('storage-tank',     10673, True),
    ('swimming-pool',     7789, False),
    ('tennis-court',      6825, False),
    ('harbor',            6599, True),
    ('bridge',            4725, True),
    ('baseball-diamond',  2467, False),
    ('helicopter',        1289, True),
    ('basketball-court',  1817, False),
    ('roundabout',        1119, False),
    ('soccer-ball-field', 1009, False),
    ('ground-track-field',  985, False),
]
# 按数量降序排序
dota_data.sort(key=lambda x: x[1], reverse=True)

labels  = [d[0] for d in dota_data]
values  = [d[1] for d in dota_data]
is_risk = [d[2] for d in dota_data]

COLOR_RISK = '#E74C3C'
COLOR_NEG  = '#3498DB'
colors = [COLOR_RISK if r else COLOR_NEG for r in is_risk]

fig1, ax1 = plt.subplots(figsize=(16.0, 11.2))
bars = ax1.barh(range(len(labels)), values, color=colors, edgecolor='white', linewidth=0.6, height=0.7)

# 每条右侧标注实例数
for i, (bar, val, risk) in enumerate(zip(bars, values, is_risk)):
    ax1.text(val + 500, i, f'{val:,}', va='center', ha='left', fontsize=14, color='#333333')
    # 正/负类标注
    tag = '→ 正类' if risk else '→ 负类'
    ax1.text(-1500, i, tag, va='center', ha='right', fontsize=14, color=COLOR_RISK if risk else COLOR_NEG, fontweight='bold')

ax1.set_yticks(range(len(labels)))
ax1.set_yticklabels(labels, fontsize=14)
ax1.set_xlabel('标注实例数', fontsize=14)
ax1.set_xlim(-3000, max(values) * 1.15)
ax1.set_title('DOTA各类别标注实例数分布及风险要素映射', fontsize=14, fontweight='bold', pad=12)
ax1.invert_yaxis()
ax1.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f'{int(x):,}' if x >= 0 else ''))
ax1.grid(axis='x', linestyle='--', alpha=0.5)
ax1.spines['left'].set_visible(True)
ax1.spines['left'].set_color('#cccccc')

patch_risk = mpatches.Patch(color=COLOR_RISK, label='风险要素相关类别（正类贡献）')
patch_neg  = mpatches.Patch(color=COLOR_NEG,  label='非风险要素类别（负类贡献）')
ax1.legend(handles=[patch_risk, patch_neg], loc='lower right', framealpha=0.9, edgecolor='#cccccc', fontsize=14)

plt.tight_layout()
out1 = os.path.join(OUT, 'fig02_dota_selection.png')
fig1.savefig(out1)
plt.close(fig1)
print(f'[OK] {out1}')


# ================================================================
# 图表2：LoveDA城乡域Building覆盖率分布与正负样本筛选
# ================================================================

# 堆叠柱状图数据
domains   = ['城市域 (Urban)', '农村域 (Rural)']
pos_count = [694, 205]
neg_count = [462, 1161]
totals    = [p + n for p, n in zip(pos_count, neg_count)]

x = np.arange(len(domains))
bar_w = 0.45

fig2, axes2 = plt.subplots(1, 2, figsize=(19.2, 9.6),
                            gridspec_kw={'width_ratios': [2, 1]})

ax_bar, ax_pie = axes2

# -- 堆叠柱状图 --
b1 = ax_bar.bar(x, pos_count, width=bar_w, color=COLOR_RISK, label='Building≥30%（正样本）',
                edgecolor='white', linewidth=0.8)
b2 = ax_bar.bar(x, neg_count, width=bar_w, bottom=pos_count, color=COLOR_NEG,
                label='Building<30%（负样本）', edgecolor='white', linewidth=0.8)

# 标注百分比和数量
for i, (p, n, tot) in enumerate(zip(pos_count, neg_count, totals)):
    pct_p = p / tot * 100
    pct_n = n / tot * 100
    ax_bar.text(i, p / 2,        f'{p:,}\n({pct_p:.0f}%)', ha='center', va='center',
                fontsize=14, color='white', fontweight='bold')
    ax_bar.text(i, p + n / 2,    f'{n:,}\n({pct_n:.0f}%)', ha='center', va='center',
                fontsize=14, color='white', fontweight='bold')
    ax_bar.text(i, tot + 30, f'总计 {tot:,}', ha='center', va='bottom', fontsize=14, color='#333333')

ax_bar.set_xticks(x)
ax_bar.set_xticklabels(domains, fontsize=14)
ax_bar.set_ylabel('图像数量', fontsize=14)
ax_bar.set_ylim(0, max(totals) * 1.12)
ax_bar.set_title('LoveDA训练集城乡域Building覆盖率分布\n（阈值30%筛选正样本）', fontsize=14, fontweight='bold', pad=10)
ax_bar.legend(loc='upper right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')
ax_bar.grid(axis='y', linestyle='--', alpha=0.5)
ax_bar.spines['top'].set_visible(False)
ax_bar.spines['right'].set_visible(False)

# 阈值虚线注释
ax_bar.axhline(y=0, color='#aaaaaa', linewidth=0.8)

# -- 饼图（LoveDA 7类地物像素占比）--
pie_labels  = ['Building', 'Forest', 'Road', 'Water', 'Agricultural', 'Barren', 'Background']
pie_sizes   = [35, 20, 15, 12, 10, 5, 3]
pie_colors  = ['#E74C3C', '#2ECC71', '#95A5A6', '#3498DB', '#F39C12', '#BDC3C7', '#7F8C8D']
explode     = (0.05, 0, 0, 0, 0, 0, 0)

wedges, texts, autotexts = ax_pie.pie(
    pie_sizes, labels=pie_labels, autopct='%1.0f%%',
    colors=pie_colors, explode=explode,
    startangle=140, textprops={'fontsize': 8.5},
    wedgeprops={'edgecolor': 'white', 'linewidth': 0.8}
)
for at in autotexts:
    at.set_fontsize(7.5)
    at.set_color('white')
    at.set_fontweight('bold')

ax_pie.set_title('LoveDA 7类地物\n像素占比（模拟）', fontsize=14, fontweight='bold', pad=8)

plt.tight_layout()
out2 = os.path.join(OUT, 'fig02_loveda_selection.png')
fig2.savefig(out2)
plt.close(fig2)
print(f'[OK] {out2}')


# ================================================================
# 图表3：最终数据集风险要素分布（人工复核后）
# ================================================================

risk_labels = ['R1\n机场与净空区', 'R2\n军事设施区', 'R3\n核电与危化设施',
               'R4\n油气储运设施', 'R5\n人员密集区', 'R6\n交通与工业枢纽']
risk_short  = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']
risk_counts = [1013, 68, 42, 766, 1437, 1303]
risk_pcts   = [c / sum(risk_counts) * 100 for c in risk_counts]

# 饼图颜色（R1-R6，与后面柱状图一致）
PIE_COLORS = ['#E74C3C', '#8E44AD', '#2ECC71', '#E67E22', '#3498DB', '#1ABC9C']

# 数据来源贡献
sources = ['AID', 'DOTA', 'RSOD', 'LoveDA']
src_colors = {'AID': '#3498DB', 'DOTA': '#E67E22', 'RSOD': '#E74C3C', 'LoveDA': '#2ECC71'}
contribution = {
    'AID':    [67,  20, 12,  81, 469, 281],
    'DOTA':   [500, 48, 30, 400,   0, 846],
    'RSOD':   [446,  0,  0, 285,  69, 176],
    'LoveDA': [0,    0,  0,   0, 899,   0],
}

fig3, axes3 = plt.subplots(1, 2, figsize=(22.4, 9.6),
                            gridspec_kw={'width_ratios': [1, 1.4]})
ax_pie3, ax_bar3 = axes3

# -- 饼图 --
def make_autopct(pcts):
    def inner(pct):
        idx = np.argmin(np.abs(np.array(pcts) - pct))
        return f'{pct:.1f}%\n({risk_counts[idx]:,})'
    return inner

wedges3, texts3, auto3 = ax_pie3.pie(
    risk_counts,
    labels=[f'R{i+1}' for i in range(6)],
    autopct=make_autopct(risk_pcts),
    colors=PIE_COLORS,
    startangle=140,
    textprops={'fontsize': 9},
    wedgeprops={'edgecolor': 'white', 'linewidth': 1},
    pctdistance=0.72,
    labeldistance=1.08,
)
for at in auto3:
    at.set_fontsize(7.5)
    at.set_fontweight('bold')

# 图例
legend_patches = [mpatches.Patch(color=PIE_COLORS[i], label=f'R{i+1} {risk_labels[i].replace(chr(10), " ")}')
                  for i in range(6)]
ax_pie3.legend(handles=legend_patches, loc='lower left', fontsize=14,
               framealpha=0.9, edgecolor='#cccccc', bbox_to_anchor=(-0.05, -0.12))
ax_pie3.set_title('正样本风险要素占比', fontsize=14, fontweight='bold', pad=10)

# -- 堆叠柱状图 --
x3 = np.arange(len(risk_short))
bar_w3 = 0.55
bottoms = np.zeros(6)
for src in sources:
    vals = np.array(contribution[src])
    bars3 = ax_bar3.bar(x3, vals, width=bar_w3, bottom=bottoms,
                        color=src_colors[src], label=src,
                        edgecolor='white', linewidth=0.6)
    # 只在贡献 > 0 的格子标注数量
    for i, (val, bot) in enumerate(zip(vals, bottoms)):
        if val > 0:
            ax_bar3.text(i, bot + val / 2, str(val), ha='center', va='center',
                         fontsize=14, color='white', fontweight='bold')
    bottoms += vals

# 顶部标注总数
for i, total in enumerate(risk_counts):
    ax_bar3.text(i, total + 15, f'{total:,}', ha='center', va='bottom', fontsize=14, color='#333333')

ax_bar3.set_xticks(x3)
ax_bar3.set_xticklabels(risk_labels, fontsize=14)
ax_bar3.set_ylabel('图像数量', fontsize=14)
ax_bar3.set_ylim(0, max(risk_counts) * 1.12)
ax_bar3.set_title('各数据来源对各风险要素的贡献', fontsize=14, fontweight='bold', pad=10)
ax_bar3.legend(loc='upper right', fontsize=14, framealpha=0.9, edgecolor='#cccccc')
ax_bar3.grid(axis='y', linestyle='--', alpha=0.5)
ax_bar3.spines['top'].set_visible(False)
ax_bar3.spines['right'].set_visible(False)

fig3.suptitle('最终数据集正样本风险要素分布及各数据来源贡献（人工复核后）',
              fontsize=14, fontweight='bold', y=1.01)

plt.tight_layout()
out3 = os.path.join(OUT, 'fig02_risk_distribution.png')
fig3.savefig(out3)
plt.close(fig3)
print(f'[OK] {out3}')

print('\n全部图表生成完成。')
