# 项目运行指南

## 前置要求

1. **Python环境**: Python 3.8+
2. **Xcode命令行工具** (macOS): 如果系统提示需要安装，请运行：
   ```bash
   xcode-select --install
   ```

## 安装步骤

### 1. 安装依赖

```bash
cd /Users/chenghong/Documents/硕士毕设/UAV
pip install -r requirements.txt
```

如果遇到权限问题，可以使用：
```bash
pip install --user -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件（如果还没有）：

```bash
cp env.example .env
```

编辑 `.env` 文件，填入你的API密钥：

```env
# 多模态模型配置（选择其中一个）
MODEL_PROVIDER=openai  # 或 anthropic, google
MULTIMODAL_MODEL=gpt-4o  # 或 claude-3-5-sonnet-20241022, gemini-pro-vision

# API密钥（根据选择的提供商配置）
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. 准备数据

确保以下文件存在：
- `RS_data/objct_detection/images/P2912.png` (或其他格式)
- `RS_data/objct_detection/metadata/P2912.json`
- `RS_data/objct_detection/anotation/P2912.json`
- `law/P020240115348470011000.pdf` (法律文档)

## 运行项目

### 基本运行

```bash
python main.py --image_id P2912
```

### 重新构建知识库

```bash
python main.py --image_id P2912 --rebuild_kb
```

### 保存结果到文件

```bash
python main.py --image_id P2912 --output result.json
```

## 测试导入

运行测试脚本检查所有依赖是否正确安装：

```bash
python test_imports.py
```

## 常见问题

### 1. Python命令找不到

**问题**: `python: command not found`

**解决方案**:
- macOS/Linux: 使用 `python3` 代替 `python`
- 或者创建别名: `alias python=python3`

### 2. 缺少Xcode命令行工具 (macOS)

**问题**: `xcode-select: note: No developer tools were found`

**解决方案**:
```bash
xcode-select --install
```

### 3. 依赖安装失败

**问题**: `pip install` 失败

**解决方案**:
- 升级pip: `pip install --upgrade pip`
- 使用虚拟环境:
  ```bash
  python3 -m venv venv
  source venv/bin/activate  # macOS/Linux
  pip install -r requirements.txt
  ```

### 4. API密钥未设置

**问题**: `请设置OPENAI_API_KEY环境变量`

**解决方案**:
- 确保 `.env` 文件存在且包含正确的API密钥
- 检查 `.env` 文件是否在项目根目录

### 5. LangChain API变更

**问题**: `ModuleNotFoundError: No module named 'langchain.agents'`

**解决方案**:
- 代码已更新以兼容LangChain 0.3.0+
- 如果仍有问题，检查LangChain版本: `pip show langchain`
- 更新依赖: `pip install --upgrade langchain langchain-community langchain-openai`

### 6. 知识库构建失败

**问题**: 向量数据库构建失败

**解决方案**:
- 确保 `law/` 目录下有PDF文件
- 检查PDF文件是否损坏
- 尝试删除 `knowledge_base/` 目录后重新构建

### 7. 图像文件找不到

**问题**: `未找到图像文件: P2912`

**解决方案**:
- 检查图像文件是否存在
- 支持格式: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`
- 确保文件名与 `image_id` 匹配（不含扩展名）

## 代码修复说明

已修复以下问题：

1. **LangChain API更新**: 
   - 将 `create_agent` 改为 `create_react_agent` + `AgentExecutor`
   - 添加了fallback机制，如果Agent创建失败，直接使用模型

2. **多模态输入处理**:
   - 优化了多模态消息的格式化
   - 改进了响应解析逻辑

3. **导入兼容性**:
   - 添加了 `HuggingFaceEmbeddings` 的备用导入路径

## 下一步

1. 确保所有依赖已安装
2. 配置 `.env` 文件
3. 运行测试脚本验证环境
4. 使用示例数据运行项目

如有问题，请检查：
- Python版本: `python --version` 或 `python3 --version`
- 依赖安装: `pip list | grep langchain`
- 环境变量: `cat .env`

