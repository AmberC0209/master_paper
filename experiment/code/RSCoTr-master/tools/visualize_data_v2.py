import json
import cv2
import os
import random
import shutil

def parse_dota_txt(txt_path):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 9:
                # x1 y1 x2 y2 x3 y3 x4 y4 category difficulty
                try:
                    coords = [float(x) for x in parts[:8]]
                    cat = parts[8]
                    # Convert poly to rect for drawing
                    xs = coords[0::2]
                    ys = coords[1::2]
                    xmin = min(xs)
                    ymin = min(ys)
                    xmax = max(xs)
                    ymax = max(ys)
                    boxes.append({'bbox': [xmin, ymin, xmax, ymax], 'category': cat})
                except ValueError:
                    pass
    return boxes

def visualize(json_path, out_dir, num_samples=50):
    print(f"Visualizing {json_path} to {out_dir}...")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Random sample
    if len(data) > num_samples:
        samples = random.sample(data, num_samples)
    else:
        samples = data
    
    print(f"Processing {len(samples)} images...")
    
    for i, item in enumerate(samples):
        img_path = item['img_path']
        ann_path = item.get('ann_path')
        
        if not os.path.exists(img_path):
            print(f"Image not found: {img_path}")
            continue
            
        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read image: {img_path}")
            continue
            
        # Draw annotations
        if ann_path:
            boxes = parse_dota_txt(ann_path)
            for b in boxes:
                x1, y1, x2, y2 = map(int, b['bbox'])
                cat = b['category']
                
                # Color based on category (optional, but green is fine)
                color = (0, 255, 0)
                if cat == 'small-vehicle':
                    color = (0, 0, 255) # Red for small vehicle
                elif cat == 'plane':
                    color = (255, 0, 0) # Blue for plane
                
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Label with background for readability
                label = f"{cat}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Save
        basename = os.path.basename(img_path)
        out_name = f"{i:03d}_{basename}"
        cv2.imwrite(os.path.join(out_dir, out_name), img)
        
    print(f"Saved visualizations to {out_dir}")

if __name__ == "__main__":
    base_out = "visualization_check_v2"
    if os.path.exists(base_out):
        shutil.rmtree(base_out)
    os.makedirs(base_out)
    
    # Train
    visualize('data/2.0/DOTA&RSOD_train.json', os.path.join(base_out, 'train'), num_samples=50)
    
    # Val
    visualize('data/2.0/DOTA&RSOD_val.json', os.path.join(base_out, 'val'), num_samples=20)
