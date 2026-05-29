---
name: write-thesis
description: 论文写作与审校一体化流程，支持 LaTeX（ctexbook）和 Word 两条路径。当用户要求撰写、扩写、修改、优化、审查、审阅、检查论文章节时触发。LaTeX 路径直接编辑 .tex 源文件并自动编译；Word 路径通过 python-docx 辅助编辑 thesis/word/thesis.docx。内置写作→审校→修改循环，最多自动返修一次。即使用户只说"帮我写第X章"、"扩写这段"、"检查一下论文"也应触发。
allowed-tools: Read, Write, Edit, Glob, Grep, Bash, Agent, Skill
---

# 论文写作与审校（双路径：LaTeX + Word）

## 第零步：路径选择

**优先判断用户使用哪条写作路径：**

| 判断依据 | 路径 |
|---------|------|
| 用户提到 `.tex`、编译、PDF、LaTeX | **LaTeX 路径**（见下方 LaTeX 工作流） |
| 用户提到 Word、`.docx`、直接编辑文档 | **Word 路径**（见下方 Word 工作流） |
| 用户未明确说明 | 默认 **LaTeX 路径** |

---

## 支持文件（LaTeX 路径专用）

开始 LaTeX 写作任务前按需读取以下文件：

| 文件 | 何时读取 |
|------|---------|
| `references/论文写作规范.md` | 撰写或审校任何正文内容时 |
| `references/latex编译要求.md` | 插入图表、表格、公式，或遇到编译问题时 |
| `references/论文格式要求.md` | 涉及页面布局、字体、行距等格式要求时 |
| `references/绘图规范.md` | 使用 matplotlib 直接生成图表时（中文字体、配色、降级方案） |

---

## 项目文件结构

```
whu_master_paper/
├── compile.sh                   # 一键编译脚本 → output/thesis.pdf
├── to_word.sh                   # LaTeX → Word 导出脚本 → output/thesis.docx
├── figures/                     # ★ 所有图片放这里（两条路径共用）
│   ├── figXX_name.png
│   └── scripts/                 # matplotlib 绘图脚本
├── thesis/
│   ├── latex/                   # LaTeX 源（ctexbook）
│   │   ├── main.tex             # 主文件（graphicspath 已指向 ../../figures/）
│   │   ├── pages/               # 章节文件
│   │   │   ├── abstract.tex
│   │   │   ├── enabstract.tex
│   │   │   ├── ch01_intro.tex
│   │   │   ├── ch02_dataset.tex
│   │   │   ├── ch03_model.tex
│   │   │   ├── ch04_system.tex
│   │   │   └── ch05_conclusion.tex
│   │   └── ref/refs.bib         # BibTeX 参考文献库
│   └── word/                    # Word 原生写作目录
│       └── thesis.docx          # 主 Word 文档
└── output/                      # 最终生成物（不在此手动编辑）
    ├── thesis.pdf               # LaTeX 编译结果
    └── thesis.docx              # Word 导出结果
```

---

## LaTeX 写作工作流

### 第一步：数据表确认（首次写正文时执行）

若尚未生成《全局预期实验数据表》，**必须先输出该表并等待用户确认，再进入后续步骤**。
表格应涵盖所有章节可能用到的核心指标（如各模型 mAP、mIoU、OA，消融实验各变体性能等）。
一旦用户确认，后续所有章节的数字必须严格基于此表，不得临时改动。

> 若用户已确认过数据表，直接跳过此步。

### 第二步：定位章节

读取 `thesis/latex/pages/` 中对应章节文件，理解已有内容和大纲结构。

### 第三步：按需调用辅助能力

- **文献支撑** → Agent tool 调用 `search-papers` subagent 搜索文献，
  将结果整理为 BibTeX 条目追加到 `thesis/latex/ref/refs.bib`
- **图表** → Agent tool 调用 `chart-generator` subagent，prompt 中必须包含：

  ```
  工作目录：/Users/chenghong/Documents/硕士毕设/whu_master_paper

  ## 任务
  图表描述：[具体描述和数据]
  目标 tex 文件：[路径，如 thesis/latex/pages/ch03_model.tex]
  图片文件名：[figXX_描述]
  figure label：[fig:xxx]
  caption：[不超过一行的简短标题]
  插入位置：[section名称 或 % TODO 占位符]

  ## 图表类型判断
  - 数据分析图（精度曲线/柱状图/热力图）→ matplotlib，读取 references/matplotlib-数据分析图.md
  - 机制级架构图（注意力/特征图变换）→ matplotlib，读取 references/matplotlib-数据分析图.md
  - 流程图/技术路线图 → draw.io，读取 references/drawio-架构流程图.md
  - 模块级架构图（模型总体结构）→ draw.io，读取 references/drawio-架构流程图.md
  任何绘图前先读取 references/视觉设计规范.md

  ## 硬性约束（必须全部满足）
  - 每行最多 6 个图块，超出须拆分多行
  - 图块之间无重叠（图形/文字/连接线三者均不得重叠）
  - 连接线只允许水平/垂直/直角折线，禁止斜线或曲线
  - 图块间距 ≥ 该图块尺寸的 1/3
  - 文字 zorder 最高（≥6），连接线最低
  - 导出 PNG 使用 bbox_inches='tight' 或 --border 10，不留大面积空白
  - draw.io 导出命令：/Applications/draw.io.app/Contents/MacOS/draw.io --export --format png --scale 2 --border 10 --output figures/figXX.png figures/figXX.drawio
  - matplotlib 脚本保存到 figures/scripts/，PNG 输出到 figures/

  ## 插入 tex 文件
  PNG 生成后插入目标 tex，figure 环境格式：
  \begin{figure}[ht]
    \centering
    \includegraphics[width=0.85\linewidth]{figXX_描述.png}
    \caption{简短标题}
    \label{fig:xxx}
  \end{figure}
  插入后用 grep -n "includegraphics.*figXX" 验证行存在且未被注释。
  ```

  subagent 完成后，验证 PNG 文件存在，并确认 tex 中 `\includegraphics` 行未注释。
- **代码/实验细节** → 直接读取 `experiment/code/` 相关文件

### 第四步：写作

直接编辑 `thesis/latex/pages/` 中对应章节文件。写作前读取 `references/论文写作规范.md` 了解写作准则；涉及图片/表格/公式/编译时读取 `references/latex编译要求.md`；涉及页面格式时读取 `references/论文格式要求.md`。

### 第五步：自动审校

读取 `references/论文写作规范.md` 的审校维度表，**同时**读取 `references/论文格式要求.md`，对新增或修改内容从以下两个维度逐项检查，发现问题直接修改，**最多两轮**。

**写作维度**（见 `论文写作规范.md` 审校维度表）：学术规范、去 AI 味、前向逻辑、逻辑结构、术语一致性、参考文献、图表规范、原创性。

**格式维度**（见 `论文格式要求.md`）：
- 标题层级是否使用 `\chapter`/`\section`/`\subsection`/`\subsubsection`，且每个标题均有序号（不得出现无序号标题）；四级及以下层次禁止使用独立标题行，改用 **(1)(2)(3)** 行内编号形式在正文段落中呈现
- 正文中是否存在"其一…其二…其三…"等文言式列举，若有，统一替换为 **(1)…(2)…(3)…** 形式
- 全文字数（中文字符）不得少于 40,000 字；审校时用 `wc -m` 粗略估计各章字数，若明显不足须扩写至达标
- 图表浮动符是否为 `[ht]`，路径是否不含 `figures/` 前缀，caption 是否不超过一行
- 表格是否使用 booktabs 风格（`\toprule`/`\midrule`/`\bottomrule`），禁止 `[H]` 和 `tabularx`
- 表格是否超出页面范围（列宽总和是否合理）；并排 minipage 表格宽度之和是否 ≤ 0.96\linewidth；`p{}` 列宽是否 ≥ 2cm
- 正文中英文混排时，英文单词与中文字符之间是否有半角空格
- 参考文献章节是否已用 `\setstretch{1.0}` 包裹（仅首次写作时检查 `main.tex`）
- 空白页：正文 tex 文件中是否有 `\cleardoublepage`（应改为 `\clearpage`）

### 第六步：自动编译

```bash
cd /Users/chenghong/Documents/硕士毕设/whu_master_paper
bash compile.sh
```

- **成功**（输出 `✅ 编译成功`）：进入第七步
- **失败**：从日志定位错误，修复后重试：
  ```bash
  grep -n "^!" thesis/latex/main.log | head -10
  ```

### 第七步：编译后校验

运行以下命令检查无遗留的 undefined reference 或 citation：

```bash
grep "undefined" thesis/latex/main.log | grep -v "Font\|newfloat\|algocf"
```

- **无输出**：校验通过，告知用户完成
- **有输出**：按 `references/latex编译要求.md` 的"常见问题与修复"表处理，修复后重新编译

### 第八步（按需）：导出 Word

当用户要求导出 Word 文档时，运行：

```bash
cd /Users/chenghong/Documents/硕士毕设/whu_master_paper
bash to_word.sh
```

输出到 `output/thesis.docx`。

---

## Word 原生写作工作流

适用场景：用户直接在 `thesis/word/thesis.docx` 中写作，不使用 LaTeX。

### 第一步：读取当前文档结构

```python
from docx import Document
doc = Document('thesis/word/thesis.docx')
for p in doc.paragraphs:
    if p.style.name.startswith('Heading'):
        print(p.style.name, '|', p.text)
```

### 第二步：写作或编辑

通过 python-docx 或 Bash 的 `python3 -c` 直接操作文档：
- 添加/替换段落内容
- 插入图片（`doc.add_picture('figures/figXX.png', width=Cm(14))`）
- 添加表格（三线表：设置顶部/中部/底部边框）

写作准则与 LaTeX 路径相同（读取 `references/论文写作规范.md`）。

### 第三步：保存并通知用户

```python
doc.save('thesis/word/thesis.docx')
```

通知用户文档已更新，可用 Word/WPS 打开查看。

---

## 通用注意事项

- 图片文件名规范：`figXX_描述.png`（XX 为章节+序号，如 `fig03_rscotr_arch.png`）
- 图表 subagent 的 PNG 输出到 `figures/`（根目录），脚本保存在 `figures/scripts/`
- Word 路径中嵌入的图片需确认 `figures/` 目录下存在对应 PNG
- 不要修改 `thesis/latex/main.tex` 的封面信息区域（除非用户明确要求）
