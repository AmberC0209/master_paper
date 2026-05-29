"""
法律文件关键词检索工具。
用法：python search_law.py <查询关键词> [--k N]
示例：python search_law.py 机场禁飞区
      python search_law.py 无人机飞行限制 --k 8
"""

import sys
import argparse
from pathlib import Path

# 确保能找到项目模块
sys.path.insert(0, str(Path(__file__).parent))

import config
from legal_knowledge_base import LegalKnowledgeBase


def main():
    parser = argparse.ArgumentParser(description="检索无人机相关法律条文")
    parser.add_argument("query", help="检索关键词，例如：机场禁飞区")
    parser.add_argument("--k", type=int, default=5, help="返回结果数量（默认5）")
    parser.add_argument("--rebuild", action="store_true", help="重新构建向量数据库")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"检索关键词：{args.query}")
    print(f"{'='*60}\n")

    kb = LegalKnowledgeBase(rebuild=args.rebuild)
    results = kb.search(args.query, k=args.k)

    if not results:
        print("未检索到相关条文。")
        print("提示：若首次使用，知识库需要初始化；若 PDF 为扫描版，需先进行 OCR 处理。")
        return

    for i, r in enumerate(results, 1):
        page_info = f"第 {r['page']+1} 页" if r['page'] != 'unknown' else ""
        score_info = f"相关度：{1 - r['relevance_score']:.3f}" if r['relevance_score'] <= 1 else ""
        header_parts = [p for p in [r['source'], page_info, score_info] if p]
        print(f"【结果 {i}】{'  |  '.join(header_parts)}")
        print("-" * 60)
        print(r['content'].strip())
        print()


if __name__ == "__main__":
    main()
