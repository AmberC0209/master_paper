import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import sys

# Add parent dir to path to import utils
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from src.utils.common import set_seed, get_logger

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def train_aid():
    set_seed(42)
    logger = get_logger('AID_Classification', log_file='output/logs/train_aid.log')
    
    # Config
    data_root = 'data/AID'
    batch_size = 32
    num_epochs = 5
    lr = 0.001
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    # Datasets
    # AID structure is class folders, so ImageFolder is perfect
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_root, x), data_transforms[x])
                      for x in ['train', 'val']}
    
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=(x=='train'), num_workers=0)
                   for x in ['train', 'val']}
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    
    logger.info(f"Classes: {class_names}")
    logger.info(f"Dataset sizes: {dataset_sizes}")
    
    # Model
    from torchvision.models import ResNet18_Weights
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    
    # Training Loop
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        logger.info(f'Epoch {epoch+1}/{num_epochs}')
        logger.info('-' * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            running_corrects_top1 = 0
            running_corrects_top5 = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                # Calculate Top-1 and Top-5 Accuracy
                # Note: if num_classes < 5, top5 is same as top-k where k=num_classes
                k = min(5, num_classes)
                acc1, acc5 = accuracy(outputs, labels, topk=(1, k))
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects_top1 += acc1.item() * inputs.size(0) / 100.0
                running_corrects_top5 += acc5.item() * inputs.size(0) / 100.0
                
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc1 = running_corrects_top1 / dataset_sizes[phase]
            epoch_acc5 = running_corrects_top5 / dataset_sizes[phase]
            
            logger.info(f'{phase} Loss: {epoch_loss:.4f} Top-1 Acc: {epoch_acc1:.4f} Top-5 Acc: {epoch_acc5:.4f}')
            
            if phase == 'val' and epoch_acc1 > best_acc:
                best_acc = epoch_acc1
                torch.save(model.state_dict(), 'output/checkpoints/aid_resnet18_best.pth')
                
    logger.info(f'Best val Top-1 Acc: {best_acc:.4f}')
    logger.info('Training complete.')

if __name__ == '__main__':
    train_aid()
