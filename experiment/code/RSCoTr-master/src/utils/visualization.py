import os
import matplotlib.pyplot as plt
import numpy as np

def save_prediction(inputs, labels, preds, epoch, batch_idx, save_dir='output/vis/loveda'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    # Take first item in batch
    img = inputs[0].cpu().numpy().transpose(1, 2, 0)
    # Denormalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    
    gt = labels[0].cpu().numpy()
    pred = preds[0].cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title('Input Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(gt)
    plt.title('Ground Truth')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(pred)
    plt.title('Prediction')
    plt.axis('off')
    
    plt.savefig(os.path.join(save_dir, f'epoch_{epoch}_batch_{batch_idx}.png'))
    plt.close()
