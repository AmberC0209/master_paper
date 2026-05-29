import os
import json
import glob
import random
import shutil
import xml.etree.ElementTree as ET
import cv2
from multiprocessing import Pool, cpu_count

# --- Configuration ---
DATA_RAW = 'data_raw'
OUTPUT_ROOT = 'data/3.0'
DATA_2_0 = 'data/2.0'
RWOD_LABEL_OUT = os.path.join(DATA_RAW, 'RWOD', 'labels_dota_format')
SEED = 42

# RWOD to DOTA Mapping
RWOD_CLASSES = {
    'aircraft': 'plane',
    'oiltank': 'storage-tank',
    'overpass': 'bridge',
    'playground': 'ground-track-field'
}

def setup_dirs():
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    if not os.path.exists(RWOD_LABEL_OUT):
        os.makedirs(RWOD_LABEL_OUT, exist_ok=True)

def copy_unchanged():
    print("Copying AID and LoveDA data from 2.0...")
    if not os.path.exists(DATA_2_0):
        print(f"Error: {DATA_2_0} does not exist.")
        return
        
    for f in os.listdir(DATA_2_0):
        if 'AID' in f or 'LoveDA' in f:
            src = os.path.join(DATA_2_0, f)
            dst = os.path.join(OUTPUT_ROOT, f)
            print(f"  Copying {f}...")
            shutil.copy(src, dst)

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
        'source': 'RWOD'
    }

def write_json_list(items, output_path):
    """Writes items as a simple list of dicts with paths."""
    out_list = []
    for item in items:
        entry = {'img_path': item['file_name']}
        if 'ann_path' in item:
            entry['ann_path'] = item['ann_path']
        if 'mask_path' in item:
            entry['mask_path'] = item['mask_path']
        out_list.append(entry)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(out_list, f, indent=2)
    print(f"Saved {len(out_list)} items to {output_path}")

def main():
    random.seed(SEED)
    setup_dirs()
    
    # 1. Copy unchanged data
    copy_unchanged()
    
    # 2. Process RWOD
    print("Gathering RWOD files...")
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
    
    print("Processing RWOD images...")
    pool = Pool(processes=min(cpu_count(), 8))
    rwod_items = pool.map(process_rwod_file, rwod_images)
    rwod_items = [x for x in rwod_items if x]
    pool.close()
    pool.join()
    
    print(f"Successfully processed {len(rwod_items)} RWOD items.")
    
    # 3. Split and Save
    # Shuffle
    random.shuffle(rwod_items)
    
    # Split 8:2
    split_idx = int(len(rwod_items) * 0.8)
    rwod_train = rwod_items[:split_idx]
    rwod_val = rwod_items[split_idx:]
    
    print(f"RWOD Train: {len(rwod_train)}")
    print(f"RWOD Val: {len(rwod_val)}")
    
    # Save as DOTA&RSOD_*.json to maintain config compatibility
    # but strictly containing only RWOD data
    write_json_list(rwod_train, os.path.join(OUTPUT_ROOT, 'DOTA&RSOD_train.json'))
    write_json_list(rwod_val, os.path.join(OUTPUT_ROOT, 'DOTA&RSOD_val.json'))
    
    # Note: No test set generated as RWOD doesn't have a standard one and user requested RWOD only.
    # If a test set is needed, one could use a subset of val.
    
    print("Dataset 3.0 creation complete.")

if __name__ == "__main__":
    main()
