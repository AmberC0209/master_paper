#!/bin/bash
# to_word.sh — 将 thesis/latex/ 各章节转换为 Word 文档并合并
# 输出：output/thesis.docx
# 依赖：pandoc, python3, python-docx
# 用法：bash to_word.sh

set -e
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
THESIS_DIR="$REPO_ROOT/thesis/latex"
FIGURES_DIR="$REPO_ROOT/figures"
OUTPUT="$REPO_ROOT/output/thesis.docx"
TMPDIR_WORK="/tmp/thesis_word_$$"

mkdir -p "$TMPDIR_WORK" "$REPO_ROOT/output"

if ! command -v pandoc &> /dev/null; then
    echo "❌ 未找到 pandoc，请先安装：brew install pandoc"
    exit 1
fi

if ! python3 -c "import docx" 2>/dev/null; then
    echo "❌ 未找到 python-docx，请先安装：pip install python-docx"
    exit 1
fi

echo "=== 导出 Word：$OUTPUT ==="

# 各章节 tex 文件（按顺序）
CHAPTERS=(
    "pages/abstract.tex"
    "pages/enabstract.tex"
    "pages/ch01_intro.tex"
    "pages/ch02_dataset.tex"
    "pages/ch03_model.tex"
    "pages/ch04_system.tex"
    "pages/ch05_conclusion.tex"
)

DOCX_FILES=()

for TEX in "${CHAPTERS[@]}"; do
    BASENAME=$(basename "$TEX" .tex)
    SRC="$THESIS_DIR/$TEX"
    DEST="$TMPDIR_WORK/${BASENAME}.docx"

    if [ ! -f "$SRC" ]; then
        echo "  ⚠️  跳过（不存在）：$TEX"
        continue
    fi

    echo "  → 转换 $TEX ..."
    pandoc "$SRC" \
        --from latex \
        --to docx \
        --resource-path="$FIGURES_DIR:$THESIS_DIR" \
        --output "$DEST" \
        --standalone \
        2>"/tmp/pandoc_err_${BASENAME}.txt" || {
        echo "  ❌ 转换失败：$TEX（错误见 /tmp/pandoc_err_${BASENAME}.txt）"
        exit 1
    }
    DOCX_FILES+=("$DEST")
done

echo "→ 合并 ${#DOCX_FILES[@]} 个章节..."

python3 - <<PYEOF
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os, glob

files = [$(printf '"%s", ' "${DOCX_FILES[@]}")]
merged = Document()

# 页面设置（A4）
section = merged.sections[0]
section.page_width  = Cm(21.0)
section.page_height = Cm(29.7)
section.left_margin   = Cm(3.17)
section.right_margin  = Cm(3.17)
section.top_margin    = Cm(2.54)
section.bottom_margin = Cm(2.54)

for i, f in enumerate(files):
    if not os.path.exists(f):
        continue
    src = Document(f)
    for elem in src.element.body:
        merged.element.body.append(elem)
    if i < len(files) - 1:
        merged.add_page_break()

merged.save("$OUTPUT")
print(f"✅ 已保存：$OUTPUT")
PYEOF

rm -rf "$TMPDIR_WORK"
echo "→ 临时文件已清理"
