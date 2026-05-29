"""
使用示例
演示如何使用无人机禁飞区判别Agent
"""
from agent import NoFlyZoneAgent


def example_basic_usage():
    """基本使用示例"""
    print("=" * 60)
    print("示例1: 基本使用")
    print("=" * 60)
    
    # 初始化Agent（首次运行会自动构建知识库）
    agent = NoFlyZoneAgent(rebuild_knowledge_base=False)
    
    # 执行判别
    result = agent.predict(image_id="P2912")
    
    # 输出结果
    print(f"\n判别结果: {result['result']}")
    print(f"\n判别理由:\n{result['reason']}")
    if result['detected_objects']:
        print(f"\n检测到的关键对象: {', '.join(result['detected_objects'])}")


def example_with_custom_detection():
    """使用自研检测模型的示例"""
    print("\n" + "=" * 60)
    print("示例2: 使用自研检测模型")
    print("=" * 60)
    
    agent = NoFlyZoneAgent()
    
    # 使用自研检测模型（需要在object_detection_interface.py中实现）
    result = agent.predict(
        image_id="P2912",
        use_custom_detection=True
    )
    
    print(f"\n判别结果: {result['result']}")
    print(f"\n判别理由:\n{result['reason']}")


def example_rebuild_knowledge_base():
    """重新构建知识库的示例"""
    print("\n" + "=" * 60)
    print("示例3: 重新构建知识库")
    print("=" * 60)
    
    # 重新构建知识库（当法律文档更新时使用）
    agent = NoFlyZoneAgent(rebuild_knowledge_base=True)
    
    result = agent.predict(image_id="P2912")
    print(f"\n判别结果: {result['result']}")


if __name__ == "__main__":
    # 运行示例
    try:
        example_basic_usage()
        # example_with_custom_detection()  # 需要先实现检测模型
        # example_rebuild_knowledge_base()  # 需要重新构建知识库时使用
    except Exception as e:
        print(f"运行示例时出错: {e}")
        print("\n请确保：")
        print("1. 已安装所有依赖: pip install -r requirements.txt")
        print("2. 已配置API密钥: 创建.env文件并设置OPENAI_API_KEY等")
        print("3. 数据文件已准备: 影像、元数据、标注数据文件已就绪")

