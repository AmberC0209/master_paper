import os
import json
import numpy as np
from PIL import Image

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def create_aid_mock(root='data/AID'):
    create_dir(root)
    phases = ['train', 'val', 'test']
    classes = ['airport', 'bareland', 'baseball_field']
    
    for phase in phases:
        for cls in classes:
            dir_path = os.path.join(root, phase, cls)
            create_dir(dir_path)
            # Create 5 dummy images per class per phase
            for i in range(5):
                img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(img).save(os.path.join(dir_path, f'{cls}_{i}.jpg'))
    print(f"Created AID mock data at {root}")

def create_loveda_mock(root='data/LoveDA'):
    create_dir(root)
    phases = ['train', 'val', 'test']
    
    for phase in phases:
        img_dir = os.path.join(root, 'img_dir', phase)
        ann_dir = os.path.join(root, 'ann_dir', phase)
        create_dir(img_dir)
        create_dir(ann_dir)
        
        # Create 5 dummy images and masks
        for i in range(5):
            # Image: 512x512 RGB
            img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            Image.fromarray(img).save(os.path.join(img_dir, f'{i}.png'))
            
            # Mask: 512x512 Single channel (0-6 classes)
            mask = np.random.randint(0, 7, (512, 512), dtype=np.uint8)
            Image.fromarray(mask).save(os.path.join(ann_dir, f'{i}.png'))
    print(f"Created LoveDA mock data at {root}")

def create_dota_mock(root='data/DOTA'):
    create_dir(root)
    phases = ['train', 'val']
    
    for phase in phases:
        img_dir = os.path.join(root, 'images', phase)
        ann_file = os.path.join(root, 'annotations', f'dota_{phase}.json')
        create_dir(img_dir)
        create_dir(os.path.dirname(ann_file))
        
        images = []
        annotations = []
        categories = [{'id': i, 'name': f'class_{i}'} for i in range(1, 16)]
        
        # Create 5 dummy images
        for i in range(5):
            file_name = f'{i}.jpg'
            img_path = os.path.join(img_dir, file_name)
            img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
            Image.fromarray(img).save(img_path)
            
            image_info = {
                'id': i,
                'file_name': file_name,
                'width': 800,
                'height': 800
            }
            images.append(image_info)
            
            # Create dummy annotation
            ann_info = {
                'id': i,
                'image_id': i,
                'category_id': 1,
                'bbox': [100, 100, 50, 50], # xywh
                'area': 2500,
                'iscrowd': 0
            }
            annotations.append(ann_info)
            
        coco_format = {
            'images': images,
            'annotations': annotations,
            'categories': categories
        }
        
        with open(ann_file, 'w') as f:
            json.dump(coco_format, f)
            
    print(f"Created DOTA mock data at {root}")

if __name__ == '__main__':
    create_aid_mock()
    create_loveda_mock()
    create_dota_mock()
