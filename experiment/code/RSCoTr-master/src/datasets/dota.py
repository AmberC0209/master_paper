import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import numpy as np

class DOTADataset(Dataset):
    CLASSES = ('plane', 'baseball-diamond', 'bridge', 'ground-track-field', 
               'small-vehicle', 'large-vehicle', 'ship', 'tennis-court', 
               'basketball-court', 'storage-tank',  'soccer-ball-field', 
               'roundabout', 'harbor', 'swimming-pool', 'helicopter')

    def __init__(self, data_root, split='train', transforms=None):
        self.transforms = transforms
        self.cat2label = {cat: i for i, cat in enumerate(self.CLASSES)}
        
        json_path = os.path.join(data_root, f'dota_{split}.json')
        with open(json_path, 'r') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        img_path = item['img_path']
        ann_path = item['ann_path']
        
        img = Image.open(img_path).convert("RGB")
        
        boxes = []
        labels = []
        
        if os.path.exists(ann_path):
            with open(ann_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    # DOTA format: x1 y1 x2 y2 x3 y3 x4 y4 category difficulty
                    # Some versions might have header lines? usually not in split parts.
                    parts = line.strip().split()
                    if len(parts) < 9: continue
                    
                    try:
                        coords = [float(x) for x in parts[:8]]
                        category = parts[8]
                        # difficulty = parts[9] # Optional to use
                    except ValueError:
                        continue
                        
                    if category not in self.cat2label:
                        continue
                        
                    xs = coords[0::2]
                    ys = coords[1::2]
                    xmin, xmax = min(xs), max(xs)
                    ymin, ymax = min(ys), max(ys)
                    
                    # Clip to image size?
                    w, h = img.size
                    xmin = max(0, xmin)
                    ymin = max(0, ymin)
                    xmax = min(w, xmax)
                    ymax = min(h, ymax)
                    
                    if xmax > xmin and ymax > ymin:
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(self.cat2label[category])
        
        target = {}
        if len(boxes) > 0:
            target['boxes'] = torch.as_tensor(boxes, dtype=torch.float32)
            target['labels'] = torch.as_tensor(labels, dtype=torch.int64)
        else:
            target['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
            target['labels'] = torch.zeros((0,), dtype=torch.int64)
            
        if self.transforms is not None:
            # Note: transforms might expect different signature for detection
            # But here we assume transforms handle PIL -> Tensor and resizing
            # If transforms need bboxes (like RandomFlip), we need careful handling.
            # RSCoTr likely uses standard transforms.
            # In train_rscotr.py I wrote:
            # if self.task_type == 'det': result['gt_bboxes'] = ...
            # And UnifiedDataset handles resizing bboxes.
            # So DOTADataset just needs to return PIL image and raw boxes.
            img = self.transforms(img)
            
        return img, target
