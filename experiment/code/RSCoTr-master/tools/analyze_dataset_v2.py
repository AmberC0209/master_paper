import json
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import cv2
import sys
from datetime import datetime

# Configuration
DATA_ROOT = 'data/2.0'
REPORT_FILE = 'distribution_report_v2.txt'
OUTPUT_DIR = '.'

LOVEDA_CLASSES = {
    1: 'Background', 2: 'Building', 3: 'Road', 4: 'Water', 
    5: 'Barren', 6: 'Forest', 7: 'Agriculture'
}

def load_json(path):
    if not os.path.exists(path):
        print(f"Warning: {path} not found.")
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def analyze_dota_rsod(json_path):
    print(f"Analyzing {json_path}...")
    data = load_json(json_path)
    cat_instances = Counter()
    cat_images = Counter()
    
    for i, item in enumerate(data):
        if i % 500 == 0:
            print(f"  Processed {i}/{len(data)} images...")
            
        ann_path = item.get('ann_path')
        if not ann_path or not os.path.exists(ann_path):
            continue
            
        try:
            with open(ann_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
        except Exception as e:
            print(f"Error reading {ann_path}: {e}")
            continue
            
        seen_cats = set()
        for line in lines:
            parts = line.strip().split()
            # DOTA format: x1 y1 x2 y2 x3 y3 x4 y4 category difficulty
            if len(parts) >= 9:
                cat = parts[8]
                cat_instances[cat] += 1
                seen_cats.add(cat)
        
        for cat in seen_cats:
            cat_images[cat] += 1
            
    return len(data), cat_instances, cat_images

def analyze_loveda(json_path):
    print(f"Analyzing {json_path}...")
    data = load_json(json_path)
    cat_images = Counter()
    
    for i, item in enumerate(data):
        if i % 500 == 0:
            print(f"  Processed {i}/{len(data)} images...")
            
        mask_path = item.get('mask_path')
        if not mask_path or not os.path.exists(mask_path):
            continue
            
        # Read mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
            
        unique = np.unique(mask)
        for val in unique:
            if val in LOVEDA_CLASSES:
                cat_images[LOVEDA_CLASSES[val]] += 1
                
    return len(data), cat_images

def analyze_aid(json_path):
    print(f"Analyzing {json_path}...")
    data = load_json(json_path)
    cat_images = Counter()
    
    for item in data:
        cat = item.get('classname')
        if cat:
            cat_images[cat] += 1
        
    return len(data), cat_images

def plot_bar(data_dict, title, filename, ylabel="Count"):
    if not data_dict:
        return
    
    plt.figure(figsize=(12, 6))
    cats = sorted(data_dict.keys())
    vals = [data_dict[c] for c in cats]
    
    x = np.arange(len(cats))
    plt.bar(x, vals, color='skyblue', edgecolor='black')
    plt.xticks(x, cats, rotation=45, ha='right')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def main():
    report_lines = []
    report_lines.append("Dataset Distribution Report V2.0")
    report_lines.append(f"Generated on: {datetime.now().isoformat()}")
    report_lines.append("=" * 50)
    
    # 1. DOTA&RSOD
    dota_train_path = os.path.join(DATA_ROOT, 'DOTA&RSOD_train.json')
    dota_val_path = os.path.join(DATA_ROOT, 'DOTA&RSOD_val.json')
    
    d_train_n, d_train_inst, d_train_imgs = analyze_dota_rsod(dota_train_path)
    d_val_n, d_val_inst, d_val_imgs = analyze_dota_rsod(dota_val_path)
    
    report_lines.append("\n[DOTA&RSOD - Object Detection]")
    report_lines.append(f"Train Images: {d_train_n}")
    report_lines.append(f"Val Images:   {d_val_n}")
    report_lines.append("-" * 30)
    report_lines.append(f"{'Category':<20} | {'Train Inst':<10} | {'Train Imgs':<10} | {'Val Inst':<10} | {'Val Imgs':<10}")
    report_lines.append("-" * 75)
    
    all_dota_cats = sorted(set(d_train_inst.keys()) | set(d_val_inst.keys()))
    for cat in all_dota_cats:
        report_lines.append(f"{cat:<20} | {d_train_inst[cat]:<10} | {d_train_imgs[cat]:<10} | {d_val_inst[cat]:<10} | {d_val_imgs[cat]:<10}")
        
    # Plots for DOTA
    plot_bar(d_train_inst, 'DOTA&RSOD Train Instance Distribution', 'dist_v2_dota_train_instances.png', ylabel="Instances")
    plot_bar(d_train_imgs, 'DOTA&RSOD Train Image Coverage', 'dist_v2_dota_train_images.png', ylabel="Images Containing Class")
    
    # 2. LoveDA
    loveda_train_path = os.path.join(DATA_ROOT, 'LoveDA_train.json')
    loveda_val_path = os.path.join(DATA_ROOT, 'LoveDA_val.json')
    
    l_train_n, l_train_imgs = analyze_loveda(loveda_train_path)
    l_val_n, l_val_imgs = analyze_loveda(loveda_val_path)
    
    report_lines.append("\n\n[LoveDA - Semantic Segmentation]")
    report_lines.append(f"Train Images: {l_train_n}")
    report_lines.append(f"Val Images:   {l_val_n}")
    report_lines.append("-" * 30)
    report_lines.append(f"{'Category':<20} | {'Train Imgs (Presence)':<25} | {'Val Imgs (Presence)':<25}")
    report_lines.append("-" * 75)
    
    all_loveda_cats = sorted(set(l_train_imgs.keys()) | set(l_val_imgs.keys()))
    for cat in all_loveda_cats:
        report_lines.append(f"{cat:<20} | {l_train_imgs[cat]:<25} | {l_val_imgs[cat]:<25}")
        
    # Plots for LoveDA
    plot_bar(l_train_imgs, 'LoveDA Train Image Coverage', 'dist_v2_loveda_train_images.png', ylabel="Images Containing Class")

    # 3. AID
    aid_train_path = os.path.join(DATA_ROOT, 'AID_train.json')
    aid_val_path = os.path.join(DATA_ROOT, 'AID_val.json')
    
    a_train_n, a_train_imgs = analyze_aid(aid_train_path)
    a_val_n, a_val_imgs = analyze_aid(aid_val_path)
    
    report_lines.append("\n\n[AID - Classification]")
    report_lines.append(f"Train Images: {a_train_n}")
    report_lines.append(f"Val Images:   {a_val_n}")
    report_lines.append("-" * 30)
    report_lines.append(f"{'Category':<20} | {'Train Imgs':<10} | {'Val Imgs':<10}")
    report_lines.append("-" * 50)
    
    all_aid_cats = sorted(set(a_train_imgs.keys()) | set(a_val_imgs.keys()))
    for cat in all_aid_cats:
        report_lines.append(f"{cat:<20} | {a_train_imgs[cat]:<10} | {a_val_imgs[cat]:<10}")
        
    # Plots for AID
    plot_bar(a_train_imgs, 'AID Train Image Distribution', 'dist_v2_aid_train_images.png', ylabel="Images")

    # Save Report
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
        
    print(f"\nReport saved to {REPORT_FILE}")
    print("Visualizations saved as dist_v2_*.png")

if __name__ == "__main__":
    main()
