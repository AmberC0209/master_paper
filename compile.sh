#!/bin/bash
# compile.sh — 编译 thesis/latex/main.tex → output/thesis.pdf
# 用法：bash compile.sh

set -o pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
THESIS_DIR="$REPO_ROOT/thesis/latex"
MAIN="main"

# 确保 TeX 二进制在 PATH 中（BasicTeX on macOS）
eval "$(/usr/libexec/path_helper)" 2>/dev/null || true

if ! command -v xelatex &> /dev/null; then
    echo "❌ 未找到 xelatex，请先安装 BasicTeX："
    echo "   brew install --cask basictex"
    exit 1
fi

cd "$THESIS_DIR"
echo "=== 编译目录：$THESIS_DIR ==="
echo "→ 完整编译（xelatex + bibtex + xelatex × 2）"
xelatex -interaction=nonstopmode "$MAIN.tex"
bibtex "$MAIN" || true
xelatex -interaction=nonstopmode "$MAIN.tex"
xelatex -interaction=nonstopmode "$MAIN.tex"

if [ -f "${MAIN}.pdf" ]; then
    # 复制到 output/ 目录
    cp "${MAIN}.pdf" "$REPO_ROOT/output/thesis.pdf"
    echo ""
    echo "✅ 编译成功：output/thesis.pdf（$(date '+%H:%M:%S')）"
    command -v open &> /dev/null && open "$REPO_ROOT/output/thesis.pdf"
else
    echo ""
    echo "❌ 编译失败，请查看 thesis/latex/${MAIN}.log"
    grep -n "^!" "${MAIN}.log" | head -10 || tail -30 "${MAIN}.log"
    exit 1
fi

# 清理临时文件
rm -f ${MAIN}.aux ${MAIN}.bbl ${MAIN}.blg ${MAIN}.out \
       ${MAIN}.toc ${MAIN}.lof ${MAIN}.lot \
       ${MAIN}.fls ${MAIN}.fdb_latexmk pages/*.aux
echo "→ 临时文件已清理"
