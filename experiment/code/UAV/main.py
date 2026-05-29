"""
主入口文件
用于运行无人机禁飞区判别Agent
"""
import argparse
import json
from pathlib import Path
from agent import NoFlyZoneAgent


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='无人机禁飞区判别Agent')
    parser.add_argument(
        '--image_id',
        type=str,
        required=True,
        help='图像ID（不含扩展名），例如: P2912'
    )
    parser.add_argument(
        '--rebuild_kb',
        action='store_true',
        help='重新构建法律条文知识库'
    )
    parser.add_argument(
        '--use_custom_detection',
        action='store_true',
        help='使用自研目标检测模型（如果已实现）'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出结果保存路径（JSON格式）'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("无人机禁飞区判别Agent")
    print("=" * 60)
    print(f"\n图像ID: {args.image_id}")
    print(f"重新构建知识库: {args.rebuild_kb}")
    print(f"使用自研检测模型: {args.use_custom_detection}\n")
    
    # 初始化Agent
    print("正在初始化Agent...")
    try:
        agent = NoFlyZoneAgent(rebuild_knowledge_base=args.rebuild_kb)
        print("Agent初始化完成！\n")
    except Exception as e:
        print(f"Agent初始化失败: {e}")
        return
    
    # 执行判别
    print("正在执行禁飞区判别...")
    print("-" * 60)
    
    result = agent.predict(
        image_id=args.image_id,
        use_custom_detection=args.use_custom_detection
    )
    
    # 输出结果
    print("\n判别结果:")
    print("=" * 60)
    print(f"结果: {result['result']}")
    print(f"\n判别理由:\n{result['reason']}")
    
    if result['detected_objects']:
        print(f"\n检测到的关键对象: {', '.join(result['detected_objects'])}")
    
    print("=" * 60)
    
    # 保存结果
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

