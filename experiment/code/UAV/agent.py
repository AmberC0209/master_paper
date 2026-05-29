"""
无人机禁飞区判别Agent框架
使用LangChain构建，整合多模态模型、法律知识库检索和推理流程
"""
from typing import Dict, Optional, Tuple
from PIL import Image
# from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
import json
import base64
from io import BytesIO

import config
from data_loader import DataLoader
from legal_knowledge_base import LegalKnowledgeBase
from object_detection_interface import ObjectDetectionInterface


class NoFlyZoneAgent:
    """无人机禁飞区判别Agent"""
    
    def __init__(self, rebuild_knowledge_base: bool = False):
        """
        初始化Agent
        
        Args:
            rebuild_knowledge_base: 是否重新构建知识库
        """
        # 初始化组件
        self.data_loader = DataLoader()
        self.knowledge_base = LegalKnowledgeBase(rebuild=rebuild_knowledge_base)
        self.detection_interface = ObjectDetectionInterface()
        
        # 初始化多模态模型
        self.model = self._init_multimodal_model()
        
        # 创建工具
        self.tools = self._create_tools()
        
        # 创建agent
        self.agent = self._create_agent()
    
    def _init_multimodal_model(self):
        """初始化多模态模型"""
        provider = config.MODEL_PROVIDER.lower()
        model_name = config.MULTIMODAL_MODEL
        
        if provider == "openai":
            if not config.OPENAI_API_KEY:
                raise ValueError("请设置OPENAI_API_KEY环境变量")
            
            # 检查是否是OpenRouter的API key（格式：sk-or-v1-...）
            api_key = config.OPENAI_API_KEY
            if api_key.startswith("sk-or-v1-"):
                # 使用OpenRouter
                return ChatOpenAI(
                    model=model_name,
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1",
                    temperature=0.1
                )
            else:
                # 使用标准OpenAI API
                return ChatOpenAI(
                    model=model_name,
                    api_key=api_key,
                    temperature=0.1
                )
        elif provider == "anthropic":
            if not config.ANTHROPIC_API_KEY:
                raise ValueError("请设置ANTHROPIC_API_KEY环境变量")
            return ChatAnthropic(
                model=model_name,
                api_key=config.ANTHROPIC_API_KEY,
                temperature=0.1
            )
        elif provider == "google":
            if not config.GOOGLE_API_KEY:
                raise ValueError("请设置GOOGLE_API_KEY环境变量")
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=config.GOOGLE_API_KEY,
                temperature=0.1
            )
        else:
            raise ValueError(f"不支持的模型提供商: {provider}")
    
    def _create_tools(self):
        """创建工具函数"""
        
        @tool
        def search_legal_knowledge(query: str) -> str:
            """搜索法律条文知识库
            
            Args:
                query: 查询文本，例如"机场禁飞区规定"、"无人机飞行限制"
                
            Returns:
                相关法律条文文本
            """
            results = self.knowledge_base.search(query, k=5)
            if not results:
                return "未找到相关法律条文"
            
            formatted_text = "相关法律条文：\n\n"
            for i, result in enumerate(results, 1):
                formatted_text += f"【条文 {i}】\n"
                formatted_text += f"来源: {result['source']}\n"
                if result['page'] != 'unknown':
                    formatted_text += f"页码: {result['page']}\n"
                formatted_text += f"内容: {result['content']}\n\n"
            
            return formatted_text
        
        @tool
        def get_detection_summary(annotation_data: Dict) -> str:
            """获取目标检测结果摘要
            
            Args:
                annotation_data: 标注数据字典
                
            Returns:
                检测结果摘要文本
            """
            if 'annotations' not in annotation_data:
                return "未找到检测结果"
            
            annotations = annotation_data['annotations']
            summary = f"检测到 {len(annotations)} 个目标对象：\n\n"
            
            for ann in annotations:
                summary += f"- {ann.get('category', 'unknown')}: "
                summary += f"置信度 {ann.get('confidence', 0.0):.2f}, "
                bbox = ann.get('bbox', [])
                if bbox:
                    summary += f"位置 [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}], "
                status = ann.get('no_fly_zone_status', 'unknown')
                summary += f"禁飞区状态: {status}\n"
            
            return summary
        
        return [search_legal_knowledge, get_detection_summary]
    
    def _create_agent(self):
        """创建LangChain Agent（使用最新API）"""
        system_prompt = """你是一个专业的无人机禁飞区判别专家。你的任务是：

1. 分析输入的遥感影像、元数据和目标检测结果
2. 结合相关法律条文知识库，判断影像中是否存在禁飞区
3. 输出明确的判别结果（"存在"或"不存在"）
4. 提供详细的判别理由，包括：
   - 检测到的关键目标（如机场、军事设施、密集居民区等）
   - 相关法律条文依据
   - 地理位置和空间关系分析

请严格按照以下格式输出：
判别结果: [存在/不存在]
判别理由: [详细说明，包括检测到的目标、法律依据、分析过程等]

注意：
- 必须基于提供的检测结果和法律条文进行判断
- 如果检测到机场跑道、军事设施等明确禁飞目标，应判定为"存在"
- 如果只有一般建筑或自然景观，应判定为"不存在"
- 理由要详细、专业、有依据"""
        
        # 对于多模态输入，直接使用模型更合适
        # create_react_agent主要用于文本输入的工具调用场景
        # 由于我们需要处理图像+文本的多模态输入，优先使用直接模型调用
        # 工具函数(search_legal_knowledge, get_detection_summary)在格式化输入时已直接调用
        
        # 对于多模态输入，直接使用模型更合适
        # create_react_agent主要用于文本输入的工具调用场景
        # 由于我们需要处理图像+文本的多模态输入，优先使用直接模型调用
        # 工具函数(search_legal_knowledge, get_detection_summary)在格式化输入时已直接调用
        
        # 直接返回模型（支持多模态，推荐方式）
        print("使用直接模型调用模式（支持多模态输入）")
        return self.model
    
    def _image_to_base64(self, image: Image.Image) -> str:
        """将PIL Image转换为base64字符串"""
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str
    
    def _format_input_messages(
        self, 
        image: Image.Image, 
        metadata: Dict, 
        annotation: Dict
    ) -> list:
        """格式化输入消息"""
        # 获取相关法律条文
        legal_text = self.knowledge_base.search_relevant_laws(annotation, metadata)
        
        # 格式化检测结果摘要
        detection_summary = self._format_detection_summary(annotation)
        
        # 格式化元数据摘要
        metadata_summary = self._format_metadata_summary(metadata)
        
        # 构建提示词
        prompt = f"""请分析以下遥感影像数据，判断是否存在无人机禁飞区。

【影像元数据】
{metadata_summary}

【目标检测结果】
{detection_summary}

【相关法律条文】
{legal_text}

请仔细分析影像内容、检测到的目标对象、地理位置信息以及相关法律条文，给出明确的判别结果和详细理由。"""
        
        # 对于支持多模态的模型，需要包含图像
        # 注意：不同模型提供商的图像输入方式可能不同
        provider = config.MODEL_PROVIDER.lower()
        image_b64 = self._image_to_base64(image)
        
        if provider == "openai":
            # OpenAI GPT-4 Vision - 使用标准消息格式
            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}"
                            }
                        }
                    ]
                )
            ]
        elif provider == "anthropic":
            # Anthropic Claude
            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_b64
                            }
                        },
                        {"type": "text", "text": prompt}
                    ]
                )
            ]
        elif provider == "google":
            # Google Gemini - 使用正确的格式
            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "image_url",
                            "image_url": f"data:image/png;base64,{image_b64}"
                        },
                        {"type": "text", "text": prompt}
                    ]
                )
            ]
        else:
            # 默认只使用文本
            messages = [HumanMessage(content=prompt)]
        
        return messages
    
    def _format_detection_summary(self, annotation: Dict) -> str:
        """格式化检测结果摘要"""
        if 'annotations' not in annotation:
            return "未找到检测结果"
        
        annotations = annotation['annotations']
        summary = f"共检测到 {len(annotations)} 个目标对象：\n\n"
        
        for i, ann in enumerate(annotations, 1):
            summary += f"{i}. 类别: {ann.get('category', 'unknown')}\n"
            summary += f"   置信度: {ann.get('confidence', 0.0):.2f}\n"
            bbox = ann.get('bbox', [])
            if bbox:
                summary += f"   边界框: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]\n"
            status = ann.get('no_fly_zone_status', 'unknown')
            reason = ann.get('no_fly_zone_reason', '')
            summary += f"   禁飞区状态: {status}"
            if reason:
                summary += f" ({reason})"
            summary += "\n\n"
        
        return summary
    
    def _format_metadata_summary(self, metadata: Dict) -> str:
        """格式化元数据摘要"""
        summary = f"图像ID: {metadata.get('image_id', 'unknown')}\n"
        summary += f"拍摄日期: {metadata.get('capture_date', 'unknown')}\n"
        summary += f"传感器类型: {metadata.get('sensor_type', 'unknown')}\n"
        summary += f"分辨率: {metadata.get('resolution_meters_per_pixel', 'unknown')} 米/像素\n"
        
        if 'geographic_coordinates' in metadata:
            coords = metadata['geographic_coordinates']
            summary += f"地理位置: 纬度 {coords.get('latitude', 'unknown')}, "
            summary += f"经度 {coords.get('longitude', 'unknown')}\n"
        
        if 'image_dimensions' in metadata:
            dims = metadata['image_dimensions']
            summary += f"图像尺寸: {dims.get('width', 'unknown')} x {dims.get('height', 'unknown')} 像素\n"
        
        return summary
    
    def predict(
        self, 
        image_id: str,
        use_custom_detection: bool = False
    ) -> Dict:
        """
        执行禁飞区判别
        
        Args:
            image_id: 图像ID
            use_custom_detection: 是否使用自研目标检测模型
            
        Returns:
            判别结果字典，包含：
            - result: "存在" 或 "不存在"
            - reason: 判别理由
            - legal_basis: 法律依据
            - detected_objects: 检测到的关键对象
        """
        # 加载数据
        data = self.data_loader.load_all(image_id)
        if data is None:
            return {
                'result': '错误',
                'reason': '无法加载数据文件',
                'legal_basis': '',
                'detected_objects': []
            }
        
        image, metadata, annotation = data
        
        # 如果使用自研检测模型，先进行检测
        if use_custom_detection:
            detection_results = self.detection_interface.detect(image)
            if detection_results:
                annotation = self.detection_interface.update_annotation_with_detection(
                    annotation, detection_results
                )
        
        # 格式化输入消息
        messages = self._format_input_messages(image, metadata, annotation)
        
        # 调用agent进行推理
        try:
            # 由于多模态输入（包含图像），优先使用直接模型调用
            # AgentExecutor主要用于文本工具调用场景，对多模态支持有限
            if False: # isinstance(self.agent, AgentExecutor):
                # 尝试使用AgentExecutor调用（支持工具调用但可能不支持图像）
                try:
                    # 提取文本内容（忽略图像部分）
                    text_content = ""
                    for msg in messages:
                        if isinstance(msg, HumanMessage):
                            if isinstance(msg.content, list):
                                for item in msg.content:
                                    if isinstance(item, dict) and item.get("type") == "text":
                                        text_content += item.get("text", "")
                            elif isinstance(msg.content, str):
                                text_content += msg.content
                    
                    # AgentExecutor使用input参数
                    response = self.agent.invoke({"input": text_content, "chat_history": []})
                    # AgentExecutor返回dict，包含output字段
                    if isinstance(response, dict) and "output" in response:
                        content = response["output"]
                    else:
                        content = str(response)
                except Exception as agent_error:
                    # 如果agent调用失败，回退到直接模型调用（支持多模态）
                    print(f"Agent调用失败，回退到直接模型调用: {agent_error}")
                    response = self.model.invoke(messages)
                    if hasattr(response, 'content'):
                        content = response.content
                    else:
                        content = str(response)
            else:
                # 直接使用模型（支持多模态，推荐方式）
                response = self.model.invoke(messages)
                if hasattr(response, 'content'):
                    content = response.content
                else:
                    content = str(response)
            
            # 如果content还未定义，解析响应
            if 'content' not in locals():
                if hasattr(response, 'content'):
                    content = response.content
                elif isinstance(response, dict):
                    if 'content' in response:
                        content = response['content']
                    elif 'messages' in response:
                        last_msg = response['messages'][-1]
                        if hasattr(last_msg, 'content'):
                            content = last_msg.content
                        elif isinstance(last_msg, dict) and 'content' in last_msg:
                            content = last_msg['content']
                        else:
                            content = str(last_msg)
                    elif 'output' in response:
                        content = response['output']
                    else:
                        content = str(response)
                else:
                    content = str(response)
            
            # 解析结果
            result = self._parse_result(content)
            result['raw_response'] = content
            
            return result
            
        except Exception as e:
            return {
                'result': '错误',
                'reason': f'模型推理失败: {str(e)}',
                'legal_basis': '',
                'detected_objects': []
            }
    
    def _parse_result(self, content: str) -> Dict:
        """解析模型输出结果"""
        result = {
            'result': '未知',
            'reason': content,
            'legal_basis': '',
            'detected_objects': []
        }
        
        # 尝试提取判别结果
        if '判别结果:' in content or '结果:' in content:
            lines = content.split('\n')
            for line in lines:
                if '判别结果:' in line or '结果:' in line:
                    if '存在' in line:
                        result['result'] = '存在'
                    elif '不存在' in line:
                        result['result'] = '不存在'
                    break
        
        # 提取判别理由
        if '判别理由:' in content or '理由:' in content:
            reason_start = content.find('判别理由:') or content.find('理由:')
            if reason_start >= 0:
                result['reason'] = content[reason_start:].replace('判别理由:', '').replace('理由:', '').strip()
        
        # 提取检测到的关键对象
        if '机场' in content or 'airport' in content.lower():
            result['detected_objects'].append('机场')
        if '跑道' in content or 'runway' in content.lower():
            result['detected_objects'].append('跑道')
        if '军事' in content or 'military' in content.lower():
            result['detected_objects'].append('军事设施')
        if '居民区' in content or 'residential' in content.lower():
            result['detected_objects'].append('居民区')
        
        return result

