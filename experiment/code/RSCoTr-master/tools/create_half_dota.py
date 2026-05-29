import json
import random

def create_half_dota():
    with open('data/dota_train.json', 'r') as f:
        data = json.load(f)
        
    random.seed(42)
    half_size = len(data) // 2
    half_data = random.sample(data, half_size)
    
    with open('data/dota_train_half.json', 'w') as f:
        json.dump(half_data, f, indent=2)
        
    print(f"Created data/dota_train_half.json with {len(half_data)} samples (original: {len(data)})")

if __name__ == '__main__':
    create_half_dota()
