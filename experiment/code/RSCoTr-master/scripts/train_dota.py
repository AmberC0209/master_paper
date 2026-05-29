import os
import torch
import torch.utils.data
from torchvision import models, transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import sys
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Add parent dir to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))
from src.utils.common import set_seed, get_logger
from src.datasets.dota import DOTADataset

def get_model_instance_segmentation(num_classes):
    # Load a model pre-trained on COCO
    # weights parameter is recommended over pretrained
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    model = models.detection.fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    
    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

def collate_fn(batch):
    return tuple(zip(*batch))

def train_dota():
    set_seed(42)
    logger = get_logger('DOTA_Detection', log_file='output/logs/train_dota.log')
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # Config
    num_classes = 16 # 15 classes + background
    batch_size = 2
    num_epochs = 5
    lr = 0.005
    
    # Transforms
    data_transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Datasets
    dataset = DOTADataset('data/DOTA', 'train', transforms=data_transform)
    dataset_val = DOTADataset('data/DOTA', 'val', transforms=data_transform)
    
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_fn)
        
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=collate_fn)
        
    logger.info(f"Train images: {len(dataset)}, Val images: {len(dataset_val)}")
    
    # Model
    model = get_model_instance_segmentation(num_classes)
    model.to(device)
    
    # Load GT for evaluation once
    coco_gt = COCO(dataset_val.ann_file)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    for epoch in range(num_epochs):
        logger.info(f"Epoch {epoch+1}/{num_epochs}")
        model.train()
        running_loss = 0.0
        
        for images, targets in data_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            running_loss += losses.item()
            
        lr_scheduler.step()
        logger.info(f"Train Loss: {running_loss/len(data_loader):.4f}")
        
        # Validation with mAP evaluation
        model.eval()
        results = []
        with torch.no_grad():
            for images, targets in data_loader_val:
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                outputs = model(images)
                
                for i, output in enumerate(outputs):
                    image_id = targets[i]["image_id"].item()
                    boxes = output["boxes"].cpu().tolist()
                    scores = output["scores"].cpu().tolist()
                    labels = output["labels"].cpu().tolist()
                    
                    for box, score, label in zip(boxes, scores, labels):
                        # Convert [x1, y1, x2, y2] to [x, y, w, h]
                        w = box[2] - box[0]
                        h = box[3] - box[1]
                        results.append({
                            "image_id": image_id,
                            "category_id": label,
                            "bbox": [box[0], box[1], w, h],
                            "score": score
                        })
        
        if len(results) > 0:
            logger.info("Evaluating mAP...")
            # Suppress pycocotools prints if desired, but here we let it print
            coco_dt = coco_gt.loadRes(results)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            # Log mAP (AP at IoU=0.50:0.95 is the first stat)
            logger.info(f"mAP (IoU=0.50:0.95): {coco_eval.stats[0]:.4f}")
            logger.info(f"mAP (IoU=0.50): {coco_eval.stats[1]:.4f}")
        else:
            logger.info("No detections found, skipping mAP evaluation.")
        
    torch.save(model.state_dict(), "output/checkpoints/dota_fasterrcnn_best.pth")
    logger.info("Training complete.")

if __name__ == "__main__":
    train_dota()
