import os
import glob
import random
import shutil

# Config
DATA_ROOT = 'processed_data/AID/train'
TARGET_TOTAL = 3000
CLASSES = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
NUM_CLASSES = len(CLASSES)
TARGET_PER_CLASS = TARGET_TOTAL // NUM_CLASSES

print(f"Target total images: {TARGET_TOTAL}")
print(f"Number of classes: {NUM_CLASSES}")
print(f"Target per class: {TARGET_PER_CLASS}")

def reduce_data():
    total_kept = 0
    total_deleted = 0
    
    for cls in CLASSES:
        cls_dir = os.path.join(DATA_ROOT, cls)
        images = glob.glob(os.path.join(cls_dir, '*'))
        num_images = len(images)
        
        if num_images > TARGET_PER_CLASS:
            # Randomly select images to KEEP
            images_to_keep = set(random.sample(images, TARGET_PER_CLASS))
            
            deleted_count = 0
            for img_path in images:
                if img_path not in images_to_keep:
                    os.remove(img_path)
                    deleted_count += 1
            
            print(f"Class {cls}: {num_images} -> {TARGET_PER_CLASS} (Deleted {deleted_count})")
            total_kept += TARGET_PER_CLASS
            total_deleted += deleted_count
        else:
            print(f"Class {cls}: {num_images} -> {num_images} (Kept all)")
            total_kept += num_images
            
    print("-" * 30)
    print(f"Total kept: {total_kept}")
    print(f"Total deleted: {total_deleted}")

if __name__ == '__main__':
    # Set seed for reproducibility
    random.seed(42)
    
    if not os.path.exists(DATA_ROOT):
        print(f"Error: {DATA_ROOT} does not exist.")
    else:
        reduce_data()
