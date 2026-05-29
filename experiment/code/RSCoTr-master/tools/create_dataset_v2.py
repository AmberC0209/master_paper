import os
import json
import glob
import random
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import cv2
from multiprocessing import Pool, cpu_count
from collections import defaultdict, Counter
from datetime import datetime
import shutil
import hashlib
import math

# --- Configuration ---
DATA_RAW = 'data_raw'
OUTPUT_ROOT = 'data/2.0'
AID_SOURCE = 'data/1.0' # Path to AID 1.0 JSONs
RWOD_LABEL_OUT = os.path.join(DATA_RAW, 'RWOD', 'labels_dota_format')
REPORT_PATH = 'distribution_report.txt'
SEED = 42

# RWOD to DOTA Mapping
RWOD_CLASSES = {
    'aircraft': 'plane',
    'oiltank': 'storage-tank',
    'overpass': 'bridge',
    'playground': 'ground-track-field'
}

# DOTA Classes (Target Set)
DOTA_CLASSES = [
    'plane', 'baseball-diamond', 'bridge', 'ground-track-field', 'small-vehicle', 'large-vehicle', 
    'ship', 'tennis-court', 'basketball-court', 'storage-tank', 'soccer-ball-field', 'roundabout', 
    'harbor', 'swimming-pool', 'helicopter'
]

# LoveDA Classes (1-based in masks, mapped to names)
LOVEDA_CLASSES = {
    1: 'Background', 2: 'Building', 3: 'Road', 4: 'Water', 5: 'Barren', 6: 'Forest', 7: 'Agriculture'
}

def calculate_md5(file_path):
    """Calculates MD5 checksum of a file."""
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"Error calculating MD5 for {file_path}: {e}")
        return None

def setup_dirs():
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    if os.path.exists(RWOD_LABEL_OUT):
        shutil.rmtree(RWOD_LABEL_OUT)
    os.makedirs(RWOD_LABEL_OUT, exist_ok=True)

def parse_rwod_xml(xml_path):
    """Parses RWOD XML to get HBBs and mapped categories."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        boxes = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name in RWOD_CLASSES:
                mapped_name = RWOD_CLASSES[name]
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                w = xmax - xmin
                h = ymax - ymin
                boxes.append({'category': mapped_name, 'bbox': [xmin, ymin, w, h]})
        return boxes
    except Exception as e:
        return []

def convert_rwod_to_dota_txt(boxes, out_path):
    """Writes boxes to DOTA format txt."""
    with open(out_path, 'w') as f:
        for b in boxes:
            cat = b['category']
            x, y, w, h = b['bbox']
            # DOTA format: x1 y1 x2 y2 x3 y3 x4 y4 category difficulty
            # HBB to Poly
            x1, y1 = x, y
            x2, y2 = x + w, y
            x3, y3 = x + w, y + h
            x4, y4 = x, y + h
            f.write(f"{x1} {y1} {x2} {y2} {x3} {y3} {x4} {y4} {cat} 0\n")

def parse_dota_txt(txt_path):
    """Parses DOTA labelTxt (poly) to HBB."""
    boxes = []
    try:
        with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 9:
                    # x1 y1 x2 y2 x3 y3 x4 y4 category difficulty
                    try:
                        coords = [float(x) for x in parts[:8]]
                        cat = parts[8]
                        
                        xs = coords[0::2]
                        ys = coords[1::2]
                        xmin = min(xs)
                        ymin = min(ys)
                        xmax = max(xs)
                        ymax = max(ys)
                        w = xmax - xmin
                        h = ymax - ymin
                        
                        boxes.append({'category': cat, 'bbox': [xmin, ymin, w, h]})
                    except ValueError:
                        continue
    except Exception:
        pass
    return boxes

def get_loveda_bbox_from_mask(mask_path):
    """Computes BBoxes from LoveDA mask."""
    boxes = []
    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return []
            
        unique_labels = np.unique(mask)
        for label in unique_labels:
            if label == 0: continue 
            if label == 1: continue # Skip Background
            
            if label in LOVEDA_CLASSES:
                cat_name = LOVEDA_CLASSES[label]
                component_mask = (mask == label).astype(np.uint8)
                contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for cnt in contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    if w > 2 and h > 2: # Filter tiny noise
                        boxes.append({'category': cat_name, 'bbox': [float(x), float(y), float(w), float(h)]})
    except Exception:
        pass
    return boxes

def process_rwod_file(args):
    img_path, xml_path = args
    boxes = parse_rwod_xml(xml_path)
    if not boxes: return None
    
    # Generate DOTA-style txt
    basename = os.path.splitext(os.path.basename(img_path))[0]
    txt_out = os.path.join(RWOD_LABEL_OUT, basename + '.txt')
    convert_rwod_to_dota_txt(boxes, txt_out)
    
    try:
        img = cv2.imread(img_path)
        if img is None: return None
        h, w = img.shape[:2]
    except:
        return None
        
    return {
        'file_name': os.path.relpath(img_path, start=os.getcwd()), # Relative path
        'ann_path': os.path.relpath(txt_out, start=os.getcwd()),   # Converted TXT
        'height': h,
        'width': w,
        'annotations': boxes,
        'source': 'RWOD',
        # 'md5': calculate_md5(img_path) # Skip MD5 for speed if user didn't strict ask? User asked before. Keep it but don't output in JSON 1.0 format
    }

def process_dota_file(args):
    img_path, txt_path = args
    boxes = parse_dota_txt(txt_path)
    
    try:
        from PIL import Image
        with Image.open(img_path) as img:
            w, h = img.size
    except:
        return None
        
    return {
        'file_name': os.path.relpath(img_path, start=os.getcwd()),
        'ann_path': os.path.relpath(txt_path, start=os.getcwd()),
        'height': h,
        'width': w,
        'annotations': boxes,
        'source': 'DOTA'
    }

def process_loveda_file(args):
    img_path, mask_path = args
    
    if not os.path.exists(mask_path):
        return None

    boxes = get_loveda_bbox_from_mask(mask_path)
    
    try:
        from PIL import Image
        with Image.open(img_path) as img:
            w, h = img.size
    except:
        return None
        
    return {
        'file_name': os.path.relpath(img_path, start=os.getcwd()),
        'mask_path': os.path.relpath(mask_path, start=os.getcwd()),
        'height': h,
        'width': w,
        'annotations': boxes,
        'source': 'LoveDA'
    }

def apply_dota_sampling(items):
    """
    Applies stricter sampling to reduce small-vehicle count.
    Strategy:
    1. Plane/Helicopter: Keep All.
    2. Others (No Plane/Heli):
       - If contains Small Vehicle: Sample 30% (Aggressive reduction).
       - If NO Small Vehicle: Keep All.
    3. Small Vehicle Only: Keep 50.
    """
    priority_items = []  # Plane, Helicopter
    mixed_items = []     # Other classes + SV
    pure_other_items = [] # Other classes, NO SV
    sv_only_items = []   # Only SV
    
    kept_items = []
    
    for item in items:
        # If item is RWOD (source='RWOD'), keep it (handled before this function usually, but check source)
        if item.get('source') == 'RWOD':
            kept_items.append(item)
            continue
            
        cats = set(ann['category'] for ann in item['annotations'])
        
        # Priority 1: Plane/Helicopter
        if 'plane' in cats or 'helicopter' in cats:
            kept_items.append(item)
            continue
            
        # Check for SV
        has_sv = 'small-vehicle' in cats
        
        # Check for Other Classes
        other_cats = cats - {'small-vehicle', 'plane', 'helicopter'}
        
        if not other_cats:
            # SV Only
            sv_only_items.append(item)
        else:
            if has_sv:
                mixed_items.append(item)
            else:
                pure_other_items.append(item)
                
    # Sampling
    # SV Only: Keep 10
    if len(sv_only_items) > 10:
        kept_items.extend(random.sample(sv_only_items, 10))
    else:
        kept_items.extend(sv_only_items)
        
    # Mixed (Other + SV): Keep 10%
    target_mixed = int(len(mixed_items) * 0.10)
    if len(mixed_items) > target_mixed:
        kept_items.extend(random.sample(mixed_items, max(1, target_mixed)))
    else:
        kept_items.extend(mixed_items)
        
    # Pure Other: Keep All
    kept_items.extend(pure_other_items)
    
    return kept_items

def write_json_list(items, output_path):
    """Writes items as a simple list of dicts with paths, matching data/1.0 format."""
    out_list = []
    for item in items:
        if 'img_path' in item:
            # Already in 1.0 format (e.g. from AID 1.0 JSONs)
            out_list.append(item)
            continue
            
        entry = {'img_path': item['file_name']}
        if 'ann_path' in item:
            entry['ann_path'] = item['ann_path']
        if 'mask_path' in item:
            entry['mask_path'] = item['mask_path']
        out_list.append(entry)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(out_list, f, indent=2)

def generate_report(train_items, val_items, loveda_train, loveda_val):
    """Generates distribution report and visualizations."""
    
    all_items = {
        'DOTA+RWOD Train': train_items,
        'DOTA+RWOD Val': val_items,
        'LoveDA Train': loveda_train,
        'LoveDA Val': loveda_val
    }
    
    report_lines = []
    report_lines.append("Dataset Distribution Report (v2.0)")
    report_lines.append(f"Date: {datetime.now().isoformat()}")
    report_lines.append("-" * 40)
    
    stats = {}
    
    for name, items in all_items.items():
        report_lines.append(f"{name} Images: {len(items)}")
        
        cat_counts = Counter()
        sizes = []
        
        for item in items:
            for ann in item['annotations']:
                cat_counts[ann['category']] += 1
                w, h = ann['bbox'][2], ann['bbox'][3]
                sizes.append(math.sqrt(w*h))
        
        stats[name] = {'counts': cat_counts, 'sizes': sizes, 'count': len(items)}
        
    report_lines.append("-" * 40)
    report_lines.append("")
    
    for name, data in stats.items():
        report_lines.append(f"{name} Category Distribution:")
        for cat, count in sorted(data['counts'].items()):
            report_lines.append(f"  {cat}: {count}")
        report_lines.append("")
        
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
        
    # Visualizations
    # 1. Bar Charts
    for name, data in stats.items():
        if not data['counts']: continue
        plt.figure(figsize=(12, 6))
        cats = list(data['counts'].keys())
        vals = list(data['counts'].values())
        plt.bar(cats, vals)
        plt.xticks(rotation=45, ha='right')
        plt.title(f'{name} Category Distribution')
        plt.tight_layout()
        safe_name = name.replace(' ', '_').replace('+', '_')
        plt.savefig(f'category_distribution_{safe_name}.png', dpi=300)
        plt.close()

    # 2. Scatter Plot (Target Sizes) - Sampled
    plt.figure(figsize=(10, 6))
    for name, data in stats.items():
        if not data['sizes']: continue
        sizes = data['sizes']
        if len(sizes) > 5000:
            sizes = random.sample(sizes, 5000)
        plt.hist(sizes, bins=50, alpha=0.5, label=name, density=True)
    plt.title('Target Size Distribution (Sqrt(W*H))')
    plt.legend()
    plt.savefig('target_size_distribution.png', dpi=300)
    plt.close()
    
    # 3. Pie Chart (Sample Counts)
    plt.figure(figsize=(8, 8))
    labels = [k for k, v in stats.items() if v['count'] > 0]
    sizes = [stats[k]['count'] for k in labels]
    plt.pie(sizes, labels=labels, autopct='%1.1f%%')
    plt.title('Dataset Sample Counts')
    plt.savefig('sample_count_pie.png', dpi=300)
    plt.close()

def main():
    setup_dirs()
    print("Starting Data Selection Strategy Update (Data 2.0)...")
    
    # 1. Gather File Lists
    print("Gathering file lists...")
    
    # RWOD (DOTA&RSOD part 1)
    rwod_images = []
    rwod_root = os.path.join(DATA_RAW, 'RWOD')
    if os.path.exists(rwod_root):
        for cat_dir in os.listdir(rwod_root):
            d = os.path.join(rwod_root, cat_dir)
            if os.path.isdir(d):
                img_dir = os.path.join(d, 'JPEGImages')
                xml_dir = os.path.join(d, 'Annotation', 'xml')
                if os.path.exists(img_dir) and os.path.exists(xml_dir):
                    imgs = glob.glob(os.path.join(img_dir, '*.jpg'))
                    for img in imgs:
                        basename = os.path.splitext(os.path.basename(img))[0]
                        xml = os.path.join(xml_dir, basename + '.xml')
                        if os.path.exists(xml):
                            rwod_images.append((img, xml))
    print(f"Found {len(rwod_images)} RWOD images.")
    
    # DOTA
    dota_root = os.path.join(DATA_RAW, 'DOTA')
    
    def find_dota_pairs(split_name):
        pairs = []
        split_dir = os.path.join(dota_root, split_name)
        if not os.path.exists(split_dir): return []
        
        candidates = [
            os.path.join(split_dir, 'labelTxt-v2.0', f'DOTA-v2.0_{split_name}_hbb'),
            os.path.join(split_dir, 'labelTxt-v2.0', f'DOTA-v2.0_{split_name}'),
            os.path.join(split_dir, 'labelTxt'),
            os.path.join(split_dir, 'meta')
        ]
        
        label_dir = None
        for cand in candidates:
            if os.path.exists(cand):
                label_dir = cand
                break
        
        if not label_dir:
            print(f"Warning: No label directory found for DOTA {split_name}")
            return []
        
        print(f"Using DOTA label dir: {label_dir}")

        images_dir_base = os.path.join(split_dir, 'images')
        if not os.path.exists(images_dir_base):
             images_dir_base = os.path.join(split_dir, 'images_png')
        
        if os.path.exists(label_dir) and os.path.exists(images_dir_base):
            # Recursively find all images
            print(f"Searching for images in {images_dir_base}...")
            all_imgs = glob.glob(os.path.join(images_dir_base, '**', '*.png'), recursive=True)
            all_imgs.extend(glob.glob(os.path.join(images_dir_base, '**', '*.jpg'), recursive=True))
            
            # Map basename to full path
            img_map = {os.path.splitext(os.path.basename(p))[0]: p for p in all_imgs}
            
            txts = glob.glob(os.path.join(label_dir, '*.txt'))
            for txt in txts:
                basename = os.path.splitext(os.path.basename(txt))[0]
                if basename in img_map:
                    pairs.append((img_map[basename], txt))
                    
        return pairs

    # DOTA Test (images only)
    def find_dota_test_images(split_name='test_dev'):
        images = []
        split_dir = os.path.join(dota_root, split_name, 'images')
        if not os.path.exists(split_dir):
            return []
        
        print(f"Searching for test images in {split_dir}...")
        all_imgs = glob.glob(os.path.join(split_dir, '**', '*.png'), recursive=True)
        all_imgs.extend(glob.glob(os.path.join(split_dir, '**', '*.jpg'), recursive=True))
        
        for img in all_imgs:
            images.append({'file_name': os.path.relpath(img, start=os.getcwd())})
        return images

    dota_train_pairs = find_dota_pairs('train')
    dota_val_pairs = find_dota_pairs('val')
    dota_test_items = find_dota_test_images('test_dev')
    print(f"Found {len(dota_train_pairs)} DOTA train pairs, {len(dota_val_pairs)} DOTA val pairs.")
    print(f"Found {len(dota_test_items)} DOTA test images.")

    # LoveDA
    loveda_root = os.path.join(DATA_RAW, 'LoveDA')
    
    def find_loveda_pairs(split_name, has_mask=True):
        pairs = []
        search_root = os.path.join(loveda_root, split_name)
        if not os.path.exists(search_root): return []
        
        img_dirs = glob.glob(os.path.join(search_root, '**', 'images_png'), recursive=True)
        for img_dir in img_dirs:
            parent = os.path.dirname(img_dir)
            mask_dir = os.path.join(parent, 'masks_png')
            
            imgs = glob.glob(os.path.join(img_dir, '*.png'))
            for img in imgs:
                basename = os.path.basename(img)
                if has_mask:
                    if os.path.exists(mask_dir):
                        mask = os.path.join(mask_dir, basename)
                        if os.path.exists(mask):
                            pairs.append((img, mask))
                    else:
                        pass # No mask dir
                else:
                    pairs.append(img) # Just image path
        return pairs

    loveda_train_pairs = find_loveda_pairs('Train')
    loveda_val_pairs = find_loveda_pairs('Val')
    loveda_test_imgs = find_loveda_pairs('Test', has_mask=False)
    print(f"Found {len(loveda_train_pairs)} LoveDA train pairs, {len(loveda_val_pairs)} LoveDA val pairs.")
    print(f"Found {len(loveda_test_imgs)} LoveDA test images.")
    
    # 2. Process Data
    # Parallel processing
    pool = Pool(processes=min(cpu_count(), 8))

    print("Processing RWOD...")
    rwod_items = pool.map(process_rwod_file, rwod_images)
    rwod_items = [x for x in rwod_items if x]
    
    print("Processing DOTA Train...")
    dota_train_items = pool.map(process_dota_file, dota_train_pairs)
    dota_train_items = [x for x in dota_train_items if x]
    
    print("Processing DOTA Val...")
    dota_val_items = pool.map(process_dota_file, dota_val_pairs)
    dota_val_items = [x for x in dota_val_items if x]
    
    print("Processing LoveDA Train...")
    loveda_train_items = pool.map(process_loveda_file, loveda_train_pairs)
    loveda_train_items = [x for x in loveda_train_items if x]
    
    print("Processing LoveDA Val...")
    loveda_val_items = pool.map(process_loveda_file, loveda_val_pairs)
    loveda_val_items = [x for x in loveda_val_items if x]
    
    # Process LoveDA Test (no mask)
    loveda_test_items = []
    for img_path in loveda_test_imgs:
         loveda_test_items.append({
            'file_name': os.path.relpath(img_path, start=os.getcwd()),
            'height': 0, # Unknown or read it
            'width': 0,
            'source': 'LoveDA'
         })
         
    pool.close()
    pool.join()
    
    # 3. Construct DOTA&RSOD
    print("Constructing DOTA&RSOD...")
    
    # Apply Sampling to DOTA parts (Train + Val)
    dota_all_source = dota_train_items + dota_val_items
    print(f"Total DOTA Source (Train+Val): {len(dota_all_source)}")
    
    # Apply sampling
    dota_sampled = apply_dota_sampling(dota_all_source)
    print(f"DOTA after sampling: {len(dota_sampled)}")
    
    # Merge with RSOD (RWOD)
    dota_rsod_all = dota_sampled + rwod_items
    random.shuffle(dota_rsod_all)
    
    # Split 8:2
    split_idx = int(len(dota_rsod_all) * 0.8)
    dota_rsod_train = dota_rsod_all[:split_idx]
    dota_rsod_val = dota_rsod_all[split_idx:]
    
    print(f"DOTA&RSOD Train: {len(dota_rsod_train)}")
    print(f"DOTA&RSOD Val: {len(dota_rsod_val)}")
    
    # DOTA&RSOD Test: 300 from DOTA Test
    if len(dota_test_items) > 300:
        dota_rsod_test = random.sample(dota_test_items, 300)
    else:
        dota_rsod_test = dota_test_items
    print(f"DOTA&RSOD Test: {len(dota_rsod_test)}")

    # 4. Construct LoveDA
    # Train/Val/Test as is
    print(f"LoveDA Train: {len(loveda_train_items)}")
    print(f"LoveDA Val: {len(loveda_val_items)}")
    print(f"LoveDA Test: {len(loveda_test_items)}")

    # 5. AID
    print("Processing AID...")
    aid_files = {
        'train': 'aid_train.json',
        'val': 'aid_val.json',
        'test': 'aid_test.json'
    }
    
    aid_data = {}
    for split, fname in aid_files.items():
        src = os.path.join(AID_SOURCE, fname)
        if os.path.exists(src):
            with open(src, 'r') as f:
                aid_data[split] = json.load(f)
        else:
            print(f"Warning: AID source file {src} not found.")
            aid_data[split] = []

    # 6. Generate JSONs
    print("Generating JSONs...")
    
    # DOTA&RSOD
    write_json_list(dota_rsod_train, os.path.join(OUTPUT_ROOT, 'DOTA&RSOD_train.json'))
    write_json_list(dota_rsod_val, os.path.join(OUTPUT_ROOT, 'DOTA&RSOD_val.json'))
    write_json_list(dota_rsod_test, os.path.join(OUTPUT_ROOT, 'DOTA&RSOD_test.json'))
    
    # LoveDA
    write_json_list(loveda_train_items, os.path.join(OUTPUT_ROOT, 'LoveDA_train.json'))
    write_json_list(loveda_val_items, os.path.join(OUTPUT_ROOT, 'LoveDA_val.json'))
    write_json_list(loveda_test_items, os.path.join(OUTPUT_ROOT, 'LoveDA_test.json'))
    
    # AID
    write_json_list(aid_data.get('train', []), os.path.join(OUTPUT_ROOT, 'AID_train.json'))
    write_json_list(aid_data.get('val', []), os.path.join(OUTPUT_ROOT, 'AID_val.json'))
    write_json_list(aid_data.get('test', []), os.path.join(OUTPUT_ROOT, 'AID_test.json'))
    
    # 7. Generate Report
    print("Generating Report...")
    # Update report function call if needed, or create a simple report here
    
    report_lines = []
    report_lines.append("Dataset Distribution Report (v2.0 - Reorganized)")
    report_lines.append(f"Date: {datetime.now().isoformat()}")
    report_lines.append("-" * 40)
    report_lines.append(f"DOTA&RSOD Train: {len(dota_rsod_train)}")
    report_lines.append(f"DOTA&RSOD Val: {len(dota_rsod_val)}")
    report_lines.append(f"DOTA&RSOD Test: {len(dota_rsod_test)}")
    report_lines.append(f"LoveDA Train: {len(loveda_train_items)}")
    report_lines.append(f"LoveDA Val: {len(loveda_val_items)}")
    report_lines.append(f"LoveDA Test: {len(loveda_test_items)}")
    report_lines.append(f"AID Train: {len(aid_data.get('train', []))}")
    report_lines.append(f"AID Val: {len(aid_data.get('val', []))}")
    report_lines.append(f"AID Test: {len(aid_data.get('test', []))}")
    
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    print("Done. Reports and JSONs generated.")

if __name__ == '__main__':
    main()
