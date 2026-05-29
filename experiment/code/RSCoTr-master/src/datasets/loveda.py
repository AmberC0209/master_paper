import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import json

class LoveDADataset(Dataset):
    def __init__(self, data_root, split='train', transform=None, target_transform=None):
        self.transform = transform
        self.target_transform = target_transform
        
        json_path = os.path.join(data_root, f'loveda_{split}.json')
        with open(json_path, 'r') as f:
            self.data = json.load(f)
            
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = item['img_path']
        mask_path = item.get('mask_path') # Test set might not have mask? But our split has.
        
        image = Image.open(img_path).convert('RGB')
        
        if mask_path and os.path.exists(mask_path):
            mask = Image.open(mask_path)
        else:
            # Placeholder mask for test if missing
            mask = Image.new('L', image.size, 255) # 255 ignore index
            
        if self.transform:
            image = self.transform(image)
            
        if self.target_transform:
            mask = self.target_transform(mask)
        else:
            mask = torch.from_numpy(np.array(mask)).long()
            
        return image, mask
