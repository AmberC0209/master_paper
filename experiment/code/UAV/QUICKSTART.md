# 快速开始指南

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 配置环境变量

复制 `env.example` 为 `.env`，并填入你的API密钥：

```bash
cp env.example .env
```

编辑 `.env` 文件，设置：
- `MODEL_PROVIDER`: 选择模型提供商（openai/anthropic/google）
- `MULTIMODAL_MODEL`: 选择模型名称
- 对应的API密钥

## 3. 准备数据

确保以下文件存在：

- **影像文件**: `RS_data/objct_detection/images/P2912.png`（或其他格式）
- **元数据文件**: `RS_data/objct_detection/metadata/P2912.json`
- **标注文件**: `RS_data/objct_detection/anotation/P2912.json`
- **法律文档**: `law/*.pdf`

## 4. 运行示例

### 方式1: 使用命令行

```bash
python main.py --image_id P2912
```

### 方式2: 使用Python脚本

```bash
python example_usage.py
```

## 5. 输出结果

系统会输出：
- **判别结果**: "存在" 或 "不存在"
- **判别理由**: 详细的分析说明
- **检测到的关键对象**: 如机场、跑道等

## 常见问题

### Q: 首次运行很慢？
A: 首次运行需要构建法律条文知识库，可能需要几分钟时间。后续运行会直接加载已构建的知识库。

### Q: 如何更新法律文档？
A: 将新的PDF文件放入 `law/` 目录，然后使用 `--rebuild_kb` 参数重新构建知识库。

### Q: 如何集成自研目标检测模型？
A: 在 `object_detection_interface.py` 中实现 `_load_model()` 和 `detect()` 方法，然后使用 `--use_custom_detection` 参数。

### Q: 支持哪些模型？
A: 支持OpenAI GPT-4o、Anthropic Claude 3.5 Sonnet、Google Gemini Pro Vision等支持多模态的模型。

## 下一步

- 查看 `README.md` 了解详细文档
- 查看 `example_usage.py` 了解更多使用示例
- 根据需要自定义 `object_detection_interface.py` 集成你的检测模型

