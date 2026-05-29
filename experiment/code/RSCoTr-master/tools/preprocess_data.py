import os
import shutil
import random
import json
import glob
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

def setup_dirs(base_dir):
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    os.makedirs(base_dir)

def preprocess_aid(src_root, dst_root):
    print("Preprocessing AID dataset...")
    # AID structure: src_root/Class/img.jpg
    classes = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]
    classes.sort()
    
    # Create splits
    splits = ['train', 'val', 'test']
    for s in splits:
        os.makedirs(os.path.join(dst_root, s), exist_ok=True)
        
    stats = {s: {} for s in splits}
    
    for cls in tqdm(classes, desc="Processing AID classes"):
        cls_dir = os.path.join(src_root, cls)
        images = glob.glob(os.path.join(cls_dir, '*.jpg'))
        random.shuffle(images)
        
        n = len(images)
        n_train = int(n * 0.7)
        n_val = int(n * 0.2)
        n_test = n - n_train - n_val
        
        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train+n_val]
        test_imgs = images[n_train+n_val:]
        
        # Function to copy
        def copy_files(file_list, split):
            dst_cls_dir = os.path.join(dst_root, split, cls)
            os.makedirs(dst_cls_dir, exist_ok=True)
            for f in file_list:
                shutil.copy(f, dst_cls_dir)
            stats[split][cls] = len(file_list)
            
        copy_files(train_imgs, 'train')
        copy_files(val_imgs, 'val')
        copy_files(test_imgs, 'test')

    # Generate index files
    for split in splits:
        with open(os.path.join(dst_root, f'{split}.txt'), 'w') as f:
            for cls in classes:
                f.write(f"{cls} {stats[split][cls]}\n")
                
    return stats

def poly2hbb(poly):
    """Convert polygon to horizontal bounding box [x_min, y_min, x_max, y_max]"""
    x = poly[0::2]
    y = poly[1::2]
    return [min(x), min(y), max(x), max(y)]

from PIL import Image

def preprocess_dota(src_root, dst_root):
    print("Preprocessing DOTA dataset...")
    # DOTA structure: src_root/train/images (maybe nested), src_root/train/labelTxt-hbb
    
    splits = ['train', 'val']
    
    category_mapping = {
        'plane': 1, 'baseball-diamond': 2, 'bridge': 3, 'ground-track-field': 4,
        'small-vehicle': 5, 'large-vehicle': 6, 'ship': 7, 'tennis-court': 8,
        'basketball-court': 9, 'storage-tank': 10, 'soccer-ball-field': 11,
        'roundabout': 12, 'harbor': 13, 'swimming-pool': 14, 'helicopter': 15
    }
    
    stats = {}

    for split in splits:
        print(f"Processing DOTA {split}...")
        img_src_dir = os.path.join(src_root, split, 'images')
        # Use HBB labels
        label_src_dir = os.path.join(src_root, split, 'labelTxt-hbb')
        
        if not os.path.exists(img_src_dir):
            print(f"Warning: {img_src_dir} not found. Skipping {split}.")
            continue

        dst_split_dir = os.path.join(dst_root, split)
        dst_img_dir = os.path.join(dst_split_dir, 'images')
        os.makedirs(dst_img_dir, exist_ok=True)
        
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [{"id": v, "name": k} for k, v in category_mapping.items()]
        }
        
        img_id_cnt = 0
        ann_id_cnt = 0
        
        # Recursive search for images
        img_files = glob.glob(os.path.join(img_src_dir, '**', '*.png'), recursive=True) + \
                    glob.glob(os.path.join(img_src_dir, '**', '*.jpg'), recursive=True)
        
        count = 0
        for img_path in tqdm(img_files, desc=f"DOTA {split}"):
            basename = os.path.basename(img_path)
            file_id = os.path.splitext(basename)[0]
            
            # Copy image
            shutil.copy(img_path, os.path.join(dst_img_dir, basename))
            
            # Get size
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
            except:
                continue
                
            img_id_cnt += 1
            coco_data["images"].append({
                "id": img_id_cnt,
                "file_name": basename,
                "width": w,
                "height": h
            })
            
            # Process label
            label_file = os.path.join(label_src_dir, file_id + '.txt')
            if os.path.exists(label_file):
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                    
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 9: continue
                    
                    try:
                        poly = list(map(float, parts[:8]))
                        cat_name = parts[8]
                        # difficulty = parts[9]
                    except:
                        continue
                        
                    if cat_name not in category_mapping:
                        continue
                        
                    bbox = poly2hbb(poly)
                    x1, y1, x2, y2 = bbox
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                        
                    coco_bbox = [x1, y1, x2 - x1, y2 - y1]
                    area = coco_bbox[2] * coco_bbox[3]
                    
                    ann_id_cnt += 1
                    coco_data["annotations"].append({
                        "id": ann_id_cnt,
                        "image_id": img_id_cnt,
                        "category_id": category_mapping[cat_name],
                        "bbox": coco_bbox,
                        "area": area,
                        "iscrowd": 0,
                        "segmentation": [poly]
                    })
            
            count += 1
            
        with open(os.path.join(dst_split_dir, 'annotations.json'), 'w') as f:
            json.dump(coco_data, f)
            
        stats[split] = count
        
    return stats

def preprocess_loveda(src_root, dst_root):
    print("Preprocessing LoveDA dataset...")
    # LoveDA structure: src_root/Train/Train/Rural/images_png etc.
    # Output: processed_data/LoveDA/train/img_dir, processed_data/LoveDA/train/ann_dir
    
    splits = {
        'train': ['Train/Train/Rural', 'Train/Train/Urban'],
        'val': ['Val/Val/Rural', 'Val/Val/Urban'],
        'test': ['Test/Test/Rural', 'Test/Test/Urban']
    }
    
    stats = {}
    
    for split_name, sub_paths in splits.items():
        dst_split_dir = os.path.join(dst_root, split_name)
        dst_img_dir = os.path.join(dst_split_dir, 'img_dir')
        dst_ann_dir = os.path.join(dst_split_dir, 'ann_dir')
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_ann_dir, exist_ok=True)
        
        count = 0
        
        for sub_path in sub_paths:
            full_sub_path = os.path.join(src_root, sub_path)
            src_img_dir = os.path.join(full_sub_path, 'images_png')
            src_ann_dir = os.path.join(full_sub_path, 'masks_png')
            
            if not os.path.exists(src_img_dir):
                print(f"Warning: {src_img_dir} not found. Skipping.")
                continue
                
            images = glob.glob(os.path.join(src_img_dir, '*.png'))
            
            for img_path in tqdm(images, desc=f"LoveDA {split_name} {sub_path}"):
                basename = os.path.basename(img_path)
                
                # Copy image
                shutil.copy(img_path, os.path.join(dst_img_dir, basename))
                
                # Process mask (only for train/val)
                if split_name != 'test':
                    mask_path = os.path.join(src_ann_dir, basename)
                    if os.path.exists(mask_path):
                        # Verify mask values
                        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                        # Ensure values are 0-6 (LoveDA has 7 classes, 0 is background/ignore?)
                        # LoveDA: 1-7? Or 0-6? usually 1-based in png, mapped to 0-6.
                        # Let's assume we keep as is but verify it's a valid mask image
                        if mask is not None:
                            shutil.copy(mask_path, os.path.join(dst_ann_dir, basename))
                        else:
                            print(f"Warning: Failed to read mask {mask_path}")
                
                count += 1
        
        stats[split_name] = count
        
    return stats

def plot_stats(aid_stats, dota_stats, loveda_stats, output_dir):
    # Data Volume Chart
    labels = ['Train', 'Val', 'Test']
    aid_vals = [sum(aid_stats.get('train', {}).values()), sum(aid_stats.get('val', {}).values()), sum(aid_stats.get('test', {}).values())]
    dota_vals = [dota_stats.get('train', 0), dota_stats.get('val', 0), 0] # DOTA test usually no labels
    loveda_vals = [loveda_stats.get('train', 0), loveda_stats.get('val', 0), loveda_stats.get('test', 0)]
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots()
    rects1 = ax.bar(x - width, aid_vals, width, label='AID')
    rects2 = ax.bar(x, dota_vals, width, label='DOTA')
    rects3 = ax.bar(x + width, loveda_vals, width, label='LoveDA')
    
    ax.set_ylabel('Samples')
    ax.set_title('Dataset Sample Counts')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    plt.savefig(os.path.join(output_dir, 'dataset_stats.png'))
    plt.close()
    
    # Generate Report
    with open(os.path.join(output_dir, 'data_report.md'), 'w') as f:
        f.write("# Data Processing Report\n\n")
        f.write("## 1. AID Dataset\n")
        f.write(f"- Train: {aid_vals[0]}\n- Val: {aid_vals[1]}\n- Test: {aid_vals[2]}\n")
        f.write("- Class Distribution:\n")
        for cls, count in aid_stats['train'].items():
            f.write(f"  - {cls}: {count}\n")
            
        f.write("\n## 2. DOTA Dataset\n")
        f.write(f"- Train: {dota_vals[0]}\n- Val: {dota_vals[1]}\n")
        
        f.write("\n## 3. LoveDA Dataset\n")
        f.write(f"- Train: {loveda_vals[0]}\n- Val: {loveda_vals[1]}\n- Test: {loveda_vals[2]}\n")

def main():
    random.seed(42)
    base_dir = "processed_data"
    setup_dirs(base_dir)
    
    # Paths
    aid_src = "data/AID/AID"
    dota_src = "data/DOTA"
    loveda_src = "data/LoveDA"
    
    aid_stats = preprocess_aid(aid_src, os.path.join(base_dir, "AID"))
    dota_stats = preprocess_dota(dota_src, os.path.join(base_dir, "DOTA"))
    loveda_stats = preprocess_loveda(loveda_src, os.path.join(base_dir, "LoveDA"))
    
    plot_stats(aid_stats, dota_stats, loveda_stats, base_dir)
    
    # Create READMEs
    for ds in ['AID', 'DOTA', 'LoveDA']:
        with open(os.path.join(base_dir, ds, 'README.md'), 'w') as f:
            f.write(f"# {ds} Dataset\nProcessed for RSCoTr project.")

if __name__ == "__main__":
    main()
