import os
import json
import random
import math

def create_subset(data_root, dataset_name, split, ratio):
    src_file = os.path.join(data_root, f'{dataset_name}_{split}.json')
    if not os.path.exists(src_file):
        print(f"Source file not found: {src_file}")
        return
    
    with open(src_file, 'r') as f:
        data = json.load(f)
        
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(data)
    
    num_samples = math.ceil(len(data) * ratio)
    subset = data[:num_samples]
    
    suffix = ""
    if ratio == 0.5: suffix = "_half"
    elif ratio == 0.25: suffix = "_quarter"
    elif ratio == 0.1: suffix = "_10percent"
    else: suffix = f"_{int(ratio*100)}percent"
    
    dst_file = os.path.join(data_root, f'{dataset_name}_{split}{suffix}.json')
    with open(dst_file, 'w') as f:
        json.dump(subset, f, indent=2)
        
    print(f"Created {dst_file}: {len(subset)} samples (from {len(data)})")

def main():
    data_root = 'data'
    datasets = ['aid', 'dota', 'loveda']
    ratios = [0.5, 0.25]
    
    for ds in datasets:
        for r in ratios:
            create_subset(data_root, ds, 'train', r)

if __name__ == '__main__':
    main()
