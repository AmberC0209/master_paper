import os
import json
import random
import glob
from collections import defaultdict
import math

# Config
DATA_RAW_DIR = 'data_raw'
DATA_OUT_DIR = 'data'
SEED = 42

# Limits
AID_LIMIT = 2000
DOTA_LIMIT = 3000
LOVEDA_LIMIT = 2000

# Split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1

random.seed(SEED)

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def save_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(data)} items to {path}")

def split_data(items):
    total = len(items)
    n_train = int(total * TRAIN_RATIO)
    n_val = int(total * VAL_RATIO)
    # n_test = rest
    
    random.shuffle(items)
    train_items = items[:n_train]
    val_items = items[n_train:n_train+n_val]
    test_items = items[n_train+n_val:]
    return train_items, val_items, test_items

def process_aid():
    print("Processing AID...")
    aid_root = os.path.join(DATA_RAW_DIR, 'AID', 'AID')
    classes = sorted([d for d in os.listdir(aid_root) if os.path.isdir(os.path.join(aid_root, d))])
    
    class_to_images = defaultdict(list)
    for cls_name in classes:
        cls_dir = os.path.join(aid_root, cls_name)
        images = glob.glob(os.path.join(cls_dir, '*.jpg'))
        for img_path in images:
            # Store relative path
            rel_path = os.path.relpath(img_path, os.getcwd())
            class_to_images[cls_name].append({
                'img_path': rel_path,
                'label': classes.index(cls_name),
                'classname': cls_name
            })
    
    # Stratified Sampling
    # Target per class
    num_classes = len(classes)
    samples_per_class = AID_LIMIT // num_classes
    
    final_items = []
    for cls_name, items in class_to_images.items():
        if len(items) >= samples_per_class:
            sampled = random.sample(items, samples_per_class)
        else:
            sampled = items # Take all if not enough
        final_items.extend(sampled)
    
    # Adjust if we have less than limit (due to small classes) or more (rounding)
    # If more, shuffle and trim. If less, we just keep what we have.
    if len(final_items) > AID_LIMIT:
        random.shuffle(final_items)
        final_items = final_items[:AID_LIMIT]
        
    train, val, test = split_data(final_items)
    
    save_json(train, os.path.join(DATA_OUT_DIR, 'aid_train.json'))
    save_json(val, os.path.join(DATA_OUT_DIR, 'aid_val.json'))
    save_json(test, os.path.join(DATA_OUT_DIR, 'aid_test.json'))
    
    # Save 100 sample split for testing flow
    save_json(train[:70], os.path.join(DATA_OUT_DIR, 'aid_train_100.json'))
    save_json(val[:20], os.path.join(DATA_OUT_DIR, 'aid_val_100.json'))
    save_json(test[:10], os.path.join(DATA_OUT_DIR, 'aid_test_100.json'))

def process_dota():
    print("Processing DOTA...")
    # DOTA structure: data_raw/DOTA/{train,val}/images/partX/Pxxxx.png
    # Labels: data_raw/DOTA/{train,val}/labelTxt-v2.0/DOTA-v2.0_{train,val}_hbb/Pxxxx.txt
    
    dota_root = os.path.join(DATA_RAW_DIR, 'DOTA')
    phases = ['train', 'val']
    
    valid_pairs = []
    
    for phase in phases:
        img_root = os.path.join(dota_root, phase, 'images')
        # Recursive search for images
        images = glob.glob(os.path.join(img_root, '**', '*.png'), recursive=True)
        
        # Label dir
        # Need to find the exact label dir. 
        # Based on LS: data_raw/DOTA/train/labelTxt-v2.0/DOTA-v2.0_train_hbb
        label_root_search = glob.glob(os.path.join(dota_root, phase, 'labelTxt*', '*_hbb'))
        if not label_root_search:
            print(f"Warning: No HBB label dir found for {phase}")
            continue
        label_root = label_root_search[0]
        
        for img_path in images:
            basename = os.path.basename(img_path)
            name_no_ext = os.path.splitext(basename)[0]
            label_path = os.path.join(label_root, name_no_ext + '.txt')
            
            if os.path.exists(label_path):
                # Check if label file is empty?
                if os.path.getsize(label_path) > 0:
                     valid_pairs.append({
                         'img_path': os.path.relpath(img_path, os.getcwd()),
                         'ann_path': os.path.relpath(label_path, os.getcwd())
                     })
    
    # Sample 3000
    if len(valid_pairs) > DOTA_LIMIT:
        sampled_pairs = random.sample(valid_pairs, DOTA_LIMIT)
    else:
        sampled_pairs = valid_pairs
        
    train, val, test = split_data(sampled_pairs)
    
    save_json(train, os.path.join(DATA_OUT_DIR, 'dota_train.json'))
    save_json(val, os.path.join(DATA_OUT_DIR, 'dota_val.json'))
    save_json(test, os.path.join(DATA_OUT_DIR, 'dota_test.json'))

    # Save 100 sample split
    save_json(train[:70], os.path.join(DATA_OUT_DIR, 'dota_train_100.json'))
    save_json(val[:20], os.path.join(DATA_OUT_DIR, 'dota_val_100.json'))
    save_json(test[:10], os.path.join(DATA_OUT_DIR, 'dota_test_100.json'))

def process_loveda():
    print("Processing LoveDA...")
    # LoveDA structure: data_raw/LoveDA/{Train,Val}/{Train,Val}/{Urban,Rural}/images_png/xxxx.png
    # Masks: .../masks_png/xxxx.png
    
    loveda_root = os.path.join(DATA_RAW_DIR, 'LoveDA')
    # Use Train and Val (Test usually has no masks)
    subsets = [
        ('Train', 'Train'),
        ('Val', 'Val')
    ]
    areas = ['Urban', 'Rural']
    
    valid_pairs = []
    
    for folder1, folder2 in subsets:
        for area in areas:
            base = os.path.join(loveda_root, folder1, folder2, area)
            img_dir = os.path.join(base, 'images_png')
            mask_dir = os.path.join(base, 'masks_png')
            
            if not os.path.exists(img_dir): continue
            
            images = glob.glob(os.path.join(img_dir, '*.png'))
            for img_path in images:
                basename = os.path.basename(img_path)
                mask_path = os.path.join(mask_dir, basename)
                
                if os.path.exists(mask_path):
                    valid_pairs.append({
                        'img_path': os.path.relpath(img_path, os.getcwd()),
                        'mask_path': os.path.relpath(mask_path, os.getcwd())
                    })
                    
    # Stratified by Urban/Rural?
    # Actually just random sample 2000 is likely fine as Urban/Rural split is implicit.
    # But let's try to balance if we can.
    # Simple random sample for now.
    
    if len(valid_pairs) > LOVEDA_LIMIT:
        sampled_pairs = random.sample(valid_pairs, LOVEDA_LIMIT)
    else:
        sampled_pairs = valid_pairs
        
    train, val, test = split_data(sampled_pairs)
    
    save_json(train, os.path.join(DATA_OUT_DIR, 'loveda_train.json'))
    save_json(val, os.path.join(DATA_OUT_DIR, 'loveda_val.json'))
    save_json(test, os.path.join(DATA_OUT_DIR, 'loveda_test.json'))

    # Save 100 sample split
    save_json(train[:70], os.path.join(DATA_OUT_DIR, 'loveda_train_100.json'))
    save_json(val[:20], os.path.join(DATA_OUT_DIR, 'loveda_val_100.json'))
    save_json(test[:10], os.path.join(DATA_OUT_DIR, 'loveda_test_100.json'))

def main():
    ensure_dir(DATA_OUT_DIR)
    process_aid()
    process_dota()
    process_loveda()

if __name__ == '__main__':
    main()
