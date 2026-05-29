import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
import numpy as np
import sys

# Add parent dir to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from src.utils.common import set_seed, get_logger
from src.datasets.loveda import LoveDADataset
from src.utils.visualization import save_prediction

def train_loveda():
    set_seed(42)
    logger = get_logger('LoveDA_Segmentation', log_file='output/logs/train_loveda.log')
    
    # Config
    data_root = 'data/LoveDA'
    batch_size = 4
    num_epochs = 5
    num_classes = 7
    lr = 0.001
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Transforms
    img_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    mask_transform = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.Lambda(lambda x: torch.from_numpy(np.array(x)).long())
    ])
    
    # Datasets
    train_dataset = LoveDADataset(data_root, 'train', transform=img_transform, target_transform=mask_transform)
    val_dataset = LoveDADataset(data_root, 'val', transform=img_transform, target_transform=mask_transform)
    
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    }
    
    logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
    
    # Model: FCN ResNet50
    # Note: torchvision FCN expects [N, 21, H, W] by default for COCO. We need to change classifier.
    from torchvision.models.segmentation import FCN_ResNet50_Weights
    model = models.segmentation.fcn_resnet50(weights=FCN_ResNet50_Weights.DEFAULT)
    # Replace classifier
    model.classifier[4] = nn.Conv2d(512, num_classes, kernel_size=(1, 1), stride=(1, 1))
    
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    
    # Training Loop
    best_iou = 0.0
    
    for epoch in range(num_epochs):
        logger.info(f'Epoch {epoch+1}/{num_epochs}')
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            
            # Simple IoU tracking
            intersection_meter = 0
            union_meter = 0
            
            for batch_idx, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)['out']
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                
                # Calculate IoU
                preds = torch.argmax(outputs, dim=1)
                intersection_meter += torch.logical_and(preds == labels, labels != 255).sum().item()
                union_meter += torch.logical_or(preds == labels, labels != 255).sum().item()
                
                # Save visualization for validation
                if phase == 'val' and batch_idx == 0:
                    save_prediction(inputs, labels, preds, epoch, batch_idx, save_dir='output/vis/loveda')
                
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_iou = intersection_meter / (union_meter + 1e-10)
            
            logger.info(f'{phase} Loss: {epoch_loss:.4f} mIoU (Approx): {epoch_iou:.4f}')
            
            if phase == 'val' and epoch_iou > best_iou:
                best_iou = epoch_iou
                torch.save(model.state_dict(), 'output/checkpoints/loveda_fcn_best.pth')
                
    logger.info(f'Best val mIoU: {best_iou:.4f}')
    logger.info('Training complete.')

if __name__ == '__main__':
    train_loveda()
