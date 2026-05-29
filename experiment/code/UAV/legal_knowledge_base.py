"""
法律条文知识库模块
负责加载PDF法律文档，构建向量数据库，并提供检索功能
"""
import os
from pathlib import Path
from typing import List, Dict, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # 如果langchain-huggingface不存在，尝试使用旧版本
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError:
        # 最后的fallback
        raise ImportError("请安装 langchain-huggingface: pip install langchain-huggingface")
from langchain_core.documents import Document
import config


class LegalKnowledgeBase:
    """法律条文知识库"""
    
    def __init__(self, rebuild: bool = False):
        """
        初始化知识库
        
        Args:
            rebuild: 是否重新构建向量数据库
        """
        self.law_dir = Path(config.LAW_DIR)
        self.vector_db_dir = Path(config.VECTOR_DB_DIR)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化嵌入模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}  # 如果有GPU可以改为'cuda'
        )
        
        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
        )
        
        # 构建或加载向量数据库
        if rebuild or not self._vector_db_exists():
            self._build_knowledge_base()
        else:
            self._load_knowledge_base()
    
    def _vector_db_exists(self) -> bool:
        """检查向量数据库是否存在"""
        return (self.vector_db_dir / "chroma.sqlite3").exists()
    
    def _build_knowledge_base(self):
        """构建知识库"""
        print("正在构建法律条文知识库...")
        
        # 加载所有PDF文档
        documents = []
        pdf_files = list(self.law_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"警告: 在 {self.law_dir} 中未找到PDF文件")
            self.vectorstore = None
            return
        
        for pdf_file in pdf_files:
            print(f"正在加载: {pdf_file.name}")
            try:
                loader = PyPDFLoader(str(pdf_file))
                pdf_docs = loader.load()
                
                # 为每个文档添加来源信息，并过滤空文档
                valid_docs = []
                for doc in pdf_docs:
                    # 检查文档内容是否为空
                    if doc.page_content and doc.page_content.strip():
                        doc.metadata['source'] = pdf_file.name
                        doc.metadata['file_path'] = str(pdf_file)
                        valid_docs.append(doc)
                
                if not valid_docs:
                    print(f"警告: {pdf_file.name} 没有可提取的文本内容（可能是扫描版PDF）")
                else:
                    print(f"  成功加载 {len(valid_docs)} 页有效内容")
                    documents.extend(valid_docs)
            except Exception as e:
                print(f"加载PDF文件失败 {pdf_file}: {e}")
        
        if not documents:
            print("警告: 未能加载任何有效文档内容")
            print("提示: 如果是扫描版PDF，可能需要使用OCR工具提取文本")
            self.vectorstore = None
            return
        
        # 分割文档
        print("正在分割文档...")
        split_documents = self.text_splitter.split_documents(documents)
        print(f"文档已分割为 {len(split_documents)} 个块")
        
        if not split_documents:
            print("警告: 文档分割后没有生成任何块")
            self.vectorstore = None
            return
        
        # 构建向量数据库
        print("正在构建向量数据库...")
        self.vectorstore = Chroma.from_documents(
            documents=split_documents,
            embedding=self.embeddings,
            persist_directory=str(self.vector_db_dir)
        )
        print("知识库构建完成！")
    
    def _load_knowledge_base(self):
        """加载已存在的知识库"""
        print("正在加载已存在的知识库...")
        try:
            self.vectorstore = Chroma(
                persist_directory=str(self.vector_db_dir),
                embedding_function=self.embeddings
            )
            print("知识库加载完成！")
        except Exception as e:
            print(f"加载知识库失败: {e}")
            print("将重新构建知识库...")
            self._build_knowledge_base()
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        检索相关法律条文
        
        Args:
            query: 查询文本
            k: 返回最相关的k个结果
            
        Returns:
            相关法律条文列表，每个元素包含content和metadata
        """
        if self.vectorstore is None:
            print("警告: 知识库未初始化")
            return []
        
        try:
            # 执行相似度搜索
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            
            # 格式化结果
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'source': doc.metadata.get('source', 'unknown'),
                    'page': doc.metadata.get('page', 'unknown'),
                    'relevance_score': float(score)
                })
            
            return formatted_results
        except Exception as e:
            print(f"检索失败: {e}")
            return []
    
    def search_relevant_laws(self, detection_results: Dict, metadata: Dict) -> str:
        """
        根据检测结果和元数据检索相关法律条文
        
        Args:
            detection_results: 目标检测结果（标注数据）
            metadata: 影像元数据
            
        Returns:
            格式化后的相关法律条文文本
        """
        # 构建查询关键词
        query_keywords = []
        
        # 从检测结果中提取关键词
        if 'annotations' in detection_results:
            categories = [ann.get('category', '') for ann in detection_results['annotations']]
            query_keywords.extend(categories)
            
            # 提取禁飞区相关对象
            no_fly_objects = [
                ann for ann in detection_results['annotations']
                if ann.get('no_fly_zone_status') in ['exists', 'potential']
            ]
            if no_fly_objects:
                query_keywords.append("禁飞区")
                query_keywords.append("无人机")
        
        # 从元数据中提取位置信息
        if 'geographic_coordinates' in metadata:
            query_keywords.append("空域管理")
            query_keywords.append("飞行限制")
        
        # 构建查询
        query = " ".join(query_keywords) if query_keywords else "无人机禁飞区规定"
        
        # 执行检索
        results = self.search(query, k=5)
        
        # 格式化输出
        if not results:
            return "未找到相关法律条文（知识库可能未初始化或PDF文档无法提取文本）"
        
        formatted_text = "相关法律条文：\n\n"
        for i, result in enumerate(results, 1):
            formatted_text += f"【条文 {i}】\n"
            formatted_text += f"来源: {result['source']}\n"
            if result['page'] != 'unknown':
                formatted_text += f"页码: {result['page']}\n"
            formatted_text += f"内容: {result['content']}\n\n"
        
        return formatted_text

