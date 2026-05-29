# 无人机禁飞区判别Agent框架

基于LangChain构建的无人机禁飞区智能判别系统，整合多模态大模型、法律条文知识库检索和目标检测技术。

## 功能特性

- 🖼️ **多模态分析**: 支持遥感影像、元数据和标注数据的综合分析
- 📚 **法律知识库**: 自动检索相关法律条文，提供判别依据
- 🔍 **目标检测**: 预留自研目标检测模型接口，支持自定义检测算法
- 🤖 **智能推理**: 使用LangChain Agent框架，结合多模态大模型进行智能推理
- 📊 **结构化输出**: 输出明确的判别结果（"存在"或"不存在"）和详细理由

## 项目结构

```
UAV/
├── RS_data/
│   └── objct_detection/
│       ├── images/          # 遥感影像
│       ├── metadata/         # 元数据（JSON格式）
│       └── anotation/        # 标注数据（JSON格式，包含目标检测结果）
├── law/                      # 法律条文PDF文档
├── knowledge_base/           # 向量数据库（自动生成）
│   └── vector_db/
├── config.py                 # 配置文件
├── data_loader.py            # 数据加载模块
├── legal_knowledge_base.py   # 法律条文知识库模块
├── object_detection_interface.py  # 目标检测接口（预留）
├── agent.py                  # 主Agent框架
├── main.py                   # 主入口文件
├── requirements.txt          # 依赖包
└── README.md                 # 说明文档
```

## 安装步骤

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件，配置API密钥：

```env
# 多模态模型配置（选择其中一个）
MODEL_PROVIDER=openai  # 或 anthropic, google
MULTIMODAL_MODEL=gpt-4o  # 或 claude-3-5-sonnet-20241022, gemini-pro-vision

# API密钥（根据选择的提供商配置）
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
GOOGLE_API_KEY=your_google_api_key
```

### 3. 准备数据

- **影像数据**: 将遥感影像放在 `RS_data/objct_detection/images/` 目录下
- **元数据**: 在 `RS_data/objct_detection/metadata/` 目录下创建对应的JSON元数据文件
- **标注数据**: 在 `RS_data/objct_detection/anotation/` 目录下创建对应的JSON标注文件
- **法律文档**: 将PDF格式的法律条文放在 `law/` 目录下

## 数据格式

### 元数据格式 (metadata/{image_id}.json)

```json
{
  "image_id": "P2912",
  "capture_date": "2024-01-15",
  "sensor_type": "Satellite",
  "resolution_meters_per_pixel": 0.5,
  "geographic_coordinates": {
    "latitude": 39.9042,
    "longitude": 116.4074,
    "coordinate_system": "WGS84"
  },
  "altitude_meters": 500,
  "cloud_cover_percentage": 0.05,
  "image_dimensions": {
    "width": 2000,
    "height": 2000
  }
}
```

### 标注数据格式 (anotation/{image_id}.json)

```json
{
  "image_id": "P2912",
  "annotations": [
    {
      "object_id": "obj_001",
      "category": "airport_runway",
      "bbox": [1200, 800, 1800, 950],
      "polygon": [[1200, 800], [1800, 800], [1800, 950], [1200, 950]],
      "confidence": 0.95,
      "attributes": {
        "length_meters": 1500
      },
      "no_fly_zone_status": "potential",
      "no_fly_zone_reason": "proximity_to_airport"
    }
  ]
}
```

## 使用方法

### 基本使用

```bash
python main.py --image_id P2912
```

### 重新构建知识库

```bash
python main.py --image_id P2912 --rebuild_kb
```

### 使用自研目标检测模型

```bash
python main.py --image_id P2912 --use_custom_detection
```

### 保存结果到文件

```bash
python main.py --image_id P2912 --output result.json
```

## 自研目标检测模型接口

系统预留了自研目标检测模型的接口。要实现自定义检测模型，需要：

1. 在 `object_detection_interface.py` 中的 `ObjectDetectionInterface` 类中实现：
   - `_load_model()`: 加载模型
   - `detect()`: 执行检测
   - `_format_results()`: 格式化输出

2. 检测结果格式：
```python
[
    {
        'category': 'airport_runway',
        'bbox': [x_min, y_min, x_max, y_max],
        'confidence': 0.95,
        'polygon': [[x1, y1], [x2, y2], ...]  # 可选
    }
]
```

3. 在配置文件中设置模型路径：
```env
OBJECT_DETECTION_MODEL_PATH=path/to/your/model
```

## 工作流程

1. **数据加载**: 加载影像、元数据和标注数据
2. **目标检测**: 使用标注数据或自研模型进行目标检测
3. **知识检索**: 根据检测结果检索相关法律条文
4. **多模态推理**: 使用多模态大模型综合分析影像、检测结果和法律条文
5. **结果输出**: 输出判别结果和详细理由

## 支持的模型提供商

- **OpenAI**: GPT-4o, GPT-4 Vision
- **Anthropic**: Claude 3.5 Sonnet
- **Google**: Gemini Pro Vision

## 注意事项

1. 首次运行时会自动构建法律条文知识库，可能需要一些时间
2. 确保有足够的API配额和网络连接
3. 元数据和标注数据文件需要与影像文件同名（不含扩展名）
4. 法律文档需要是PDF格式

## 开发计划

- [ ] 支持更多目标检测模型框架（YOLO、Detectron2等）
- [ ] 添加批量处理功能
- [ ] 优化知识库检索精度
- [ ] 支持更多法律文档格式
- [ ] 添加Web界面

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue。

