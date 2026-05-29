import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import json

class AIDDataset(Dataset):
    def __init__(self, data_root, split='train', transform=None):
        """
        data_root: directory containing json files (e.g. 'data')
        split: 'train', 'val', or 'test'
        """
        self.transform = transform
        
        # Determine json path
        # If data_root points to 'data', we look for 'aid_{split}.json'
        # Or maybe the user passes the json path directly?
        # The user said "use relative path as index to training process".
        # I'll assume data_root is the directory containing the JSONs, 
        # and we load 'aid_{split}.json'.
        
        json_path = os.path.join(data_root, f'aid_{split}.json')
        if not os.path.exists(json_path):
             # Try fallback to 100 sample version if regular doesn't exist? 
             # Or maybe specific logic. For now assume standard naming.
             pass
             
        with open(json_path, 'r') as f:
            self.data = json.load(f)
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, index):
        item = self.data[index]
        img_path = item['img_path']
        label = item['label']
        
        # img_path is relative to project root.
        # We assume we are running from project root or img_path is valid relative path.
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
            
        return img, label
