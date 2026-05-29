"""
数据加载模块
负责加载影像、元数据和标注数据
"""
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image
import config


class DataLoader:
    """数据加载器"""
    
    def __init__(self):
        self.images_dir = Path(config.IMAGES_DIR)
        self.metadata_dir = Path(config.METADATA_DIR)
        self.annotation_dir = Path(config.ANNOTATION_DIR)
        
        # 确保目录存在
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.annotation_dir.mkdir(parents=True, exist_ok=True)
    
    def load_image(self, image_id: str) -> Optional[Image.Image]:
        """
        加载影像
        
        Args:
            image_id: 图像ID（不含扩展名）
            
        Returns:
            PIL Image对象，如果文件不存在则返回None
        """
        # 支持常见图片格式
        for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']:
            image_path = self.images_dir / f"{image_id}{ext}"
            if image_path.exists():
                try:
                    return Image.open(image_path)
                except Exception as e:
                    print(f"加载图像失败 {image_path}: {e}")
                    return None
        print(f"未找到图像文件: {image_id}")
        return None
    
    def load_metadata(self, image_id: str) -> Optional[Dict]:
        """
        加载元数据
        
        Args:
            image_id: 图像ID
            
        Returns:
            元数据字典，如果文件不存在则返回None
        """
        metadata_path = self.metadata_dir / f"{image_id}.json"
        if not metadata_path.exists():
            print(f"元数据文件不存在: {metadata_path}")
            return None
        
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载元数据失败 {metadata_path}: {e}")
            return None
    
    def load_annotation(self, image_id: str) -> Optional[Dict]:
        """
        加载标注数据
        
        Args:
            image_id: 图像ID
            
        Returns:
            标注数据字典，如果文件不存在则返回None
        """
        annotation_path = self.annotation_dir / f"{image_id}.json"
        if not annotation_path.exists():
            print(f"标注文件不存在: {annotation_path}")
            return None
        
        try:
            with open(annotation_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载标注数据失败 {annotation_path}: {e}")
            return None
    
    def load_all(self, image_id: str) -> Optional[Tuple[Image.Image, Dict, Dict]]:
        """
        一次性加载影像、元数据和标注数据
        
        Args:
            image_id: 图像ID
            
        Returns:
            (图像, 元数据, 标注数据) 元组，如果任何文件不存在则返回None
        """
        image = self.load_image(image_id)
        metadata = self.load_metadata(image_id)
        annotation = self.load_annotation(image_id)
        
        if image is None or metadata is None or annotation is None:
            return None
        
        return (image, metadata, annotation)
    
    def save_metadata(self, image_id: str, metadata: Dict):
        """
        保存元数据
        
        Args:
            image_id: 图像ID
            metadata: 元数据字典
        """
        metadata_path = self.metadata_dir / f"{image_id}.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def save_annotation(self, image_id: str, annotation: Dict):
        """
        保存标注数据
        
        Args:
            image_id: 图像ID
            annotation: 标注数据字典
        """
        annotation_path = self.annotation_dir / f"{image_id}.json"
        with open(annotation_path, 'w', encoding='utf-8') as f:
            json.dump(annotation, f, ensure_ascii=False, indent=2)

