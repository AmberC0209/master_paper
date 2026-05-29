"""
配置文件
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 项目路径配置
PROJECT_ROOT = Path(__file__).parent
RS_DATA_DIR = PROJECT_ROOT / "RS_data" / "objct_detection"
IMAGES_DIR = RS_DATA_DIR / "images"
METADATA_DIR = RS_DATA_DIR / "metadata"
ANNOTATION_DIR = RS_DATA_DIR / "anotation"
LAW_DIR = PROJECT_ROOT / "law"

# 知识库配置
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
VECTOR_DB_DIR = KNOWLEDGE_BASE_DIR / "vector_db"

# 模型配置
# 多模态模型配置（支持OpenAI、Anthropic、Google等）
MULTIMODAL_MODEL = os.getenv("MULTIMODAL_MODEL", "gpt-4o")  # 或 "claude-3-5-sonnet-20241022", "gemini-pro-vision"
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai")  # "openai", "anthropic", "google"

# API密钥配置（从环境变量读取）
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# 向量数据库配置
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 支持中文
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# 目标检测模型配置（预留）
OBJECT_DETECTION_MODEL_PATH = os.getenv("OBJECT_DETECTION_MODEL_PATH", "")
OBJECT_DETECTION_CONFIDENCE_THRESHOLD = 0.5

