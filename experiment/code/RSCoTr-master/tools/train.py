import argparse
import os
import os.path as osp
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms
from torchvision.transforms import functional as F
import numpy as np
import sys
import importlib.util
from PIL import Image
import traceback
import logging

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner
from src.datasets.aid import AIDDataset
from src.datasets.dota import DOTADataset
from src.datasets.loveda import LoveDADataset
from src.datasets.iteration_strategies import build_iteration_strategy
from src.utils.common import set_seed, get_logger
from src.utils.metrics import calculate_accuracy, calculate_map, calculate_miou
import json
import matplotlib.pyplot as plt

def validate(model, dataloader, device, task_type):
    model.eval()
    
    all_preds = []
    all_targets = []
    
    det_results = []
    det_gt_bboxes = []
    det_gt_labels = []
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i % 50 == 0:
                print(f"Validating {task_type}: step {i}/{len(dataloader)}")
            if batch is None: continue
            img = batch['img'].to(device)
            img_metas = batch['img_metas']
            
            # Forward test
            results = model(img, img_metas=img_metas, return_loss=False)
            
            if task_type == 'cls':
                # results['cls'] is (N, C)
                if 'cls' in results and results['cls'] is not None:
                    preds = results['cls']
                    targets = batch['gt_cls_label'].to(device)
                    all_preds.append(preds)
                    all_targets.append(targets)
                
            elif task_type == 'det':
                # results['det'] is list of (bboxes, scores) tuples
                if 'det' in results and results['det'] is not None:
                    batch_dets = []
                    for item in results['det']:
                        if isinstance(item, tuple):
                            bboxes, scores = item
                            # scores is (N, C)
                            max_scores, labels = scores.max(dim=1)
                            det_tensor = torch.cat([bboxes, max_scores.unsqueeze(1), labels.unsqueeze(1).float()], dim=1)
                            batch_dets.append(det_tensor)
                        else:
                            # Assume it's already tensor or list of tensors
                            batch_dets.append(item)
                            
                    det_results.extend(batch_dets)
                    det_gt_bboxes.extend([b.to(device) for b in batch['gt_bboxes']])
                    det_gt_labels.extend([l.to(device) for l in batch['gt_labels']])
                     
            elif task_type == 'seg':
                if 'seg' in results and results['seg'] is not None:
                    # results['seg'] is (all_cls_scores, all_mask_preds)
                    all_cls_scores, all_mask_preds = results['seg']
                    cls_pred = all_cls_scores[-1]
                    mask_pred = all_mask_preds[-1]
                    
                    # Upsample mask_preds to image size
                    img_h, img_w = img.shape[-2:]
                    mask_pred = F.interpolate(mask_pred, size=(img_h, img_w), mode='bilinear', align_corners=False)
                    
                    # Scores: (B, Q, C) - Exclude background (last class)
                    cls_scores = cls_pred.sigmoid()[..., :-1]
                    
                    # Masks: (B, Q, H, W)
                    mask_probs = mask_pred.sigmoid()
                    
                    # Semantic Map: (B, C, H, W)
                    # (B, Q, C) -> (B, C, Q)
                    cls_scores = cls_scores.permute(0, 2, 1)
                    # (B, Q, H, W) -> (B, Q, HW)
                    mask_probs_flat = mask_probs.flatten(2)
                    
                    # (B, C, Q) @ (B, Q, HW) -> (B, C, HW)
                    sem_seg = torch.bmm(cls_scores, mask_probs_flat)
                    sem_seg = sem_seg.view(sem_seg.size(0), sem_seg.size(1), img_h, img_w)
                    
                    # Argmax
                    pred_masks = sem_seg.argmax(dim=1) # (B, H, W)
                    
                    all_preds.append(pred_masks.cpu())
                    
                    # Reconstruct semantic masks from instance masks
                    batch_targets = []
                    for masks, labels in zip(batch['gt_masks'], batch['gt_seg_labels']):
                        if masks is None or masks.numel() == 0:
                             batch_targets.append(torch.zeros((img_h, img_w), dtype=torch.long))
                             continue
                             
                        h, w = masks.shape[-2:]
                        sem_mask = torch.zeros((h, w), dtype=torch.long)
                        
                        masks = masks.cpu()
                        labels = labels.cpu()
                        
                        for m, l in zip(masks, labels):
                            sem_mask[m > 0.5] = l
                            
                        batch_targets.append(sem_mask)
                        
                    all_targets.append(torch.stack(batch_targets))

    model.train()
    
    if task_type == 'cls':
        if not all_preds: return 0.0
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        return calculate_accuracy(all_preds, all_targets)
        
    elif task_type == 'det':
        if not det_results: return 0.0
        num_classes = getattr(model.det_head, 'num_classes', 80) if hasattr(model, 'det_head') and model.det_head is not None else 80
        return calculate_map(det_results, det_gt_bboxes, det_gt_labels, num_classes=num_classes)
        
    elif task_type == 'seg':
        if not all_preds: return 0.0
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        num_classes = getattr(model.seg_head, 'num_classes', 7) if hasattr(model, 'seg_head') and model.seg_head is not None else 7
        return calculate_miou(all_preds, all_targets, num_classes=num_classes)
        
    return 0.0

def plot_curves(history, work_dir):
    epochs = range(1, len(history['loss']) + 1)
    
    # Loss
    plt.figure()
    plt.plot(epochs, history['loss'], label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.savefig(os.path.join(work_dir, 'loss_curve.png'))
    plt.close()
    
    # Metrics
    plt.figure()
    if 'val_acc' in history and any(x > 0 for x in history['val_acc']):
        plt.plot(epochs, history['val_acc'], label='AID Acc')
    if 'val_map' in history and any(x > 0 for x in history['val_map']):
        plt.plot(epochs, history['val_map'], label='DOTA mAP')
    if 'val_miou' in history and any(x > 0 for x in history['val_miou']):
        plt.plot(epochs, history['val_miou'], label='LoveDA mIoU')
    
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('Validation Metrics')
    plt.legend()
    plt.savefig(os.path.join(work_dir, 'metrics_curve.png'))
    plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description='Train MultiTaskLearner')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def load_config(config_path):
    spec = importlib.util.spec_from_file_location("config", config_path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg

class UnifiedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, task_type, img_scale=(224, 224), img_norm_cfg=None):
        self.dataset = dataset
        self.task_type = task_type
        self.img_scale = img_scale
        self.img_norm_cfg = img_norm_cfg or dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], to_rgb=True)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        try:
            data = self.dataset[idx]
            
            result = {
                'img': None,
                'img_metas': {},
                'gt_bboxes': torch.zeros((0, 4)),
                'gt_labels': torch.zeros((0,), dtype=torch.long),
                'gt_masks': None,
                'gt_seg_labels': torch.zeros((0,), dtype=torch.long),
                'gt_semantic_seg': None,
                'gt_cls_label': None,
                'task': self.task_type
            }
            
            img = None
            
            if self.task_type == 'cls':
                img, label = data
                result['gt_cls_label'] = torch.tensor(label, dtype=torch.long)
                
            elif self.task_type == 'det':
                img, target = data # img is PIL/Tensor, target is dict
                result['gt_bboxes'] = target.get('boxes', torch.zeros((0, 4)))
                result['gt_labels'] = target.get('labels', torch.zeros((0,), dtype=torch.long))
                
            elif self.task_type == 'seg':
                img, mask = data
                # Convert semantic mask to instance masks
                # mask is (H, W) tensor with class indices
                unique_labels = torch.unique(mask)
                # Filter ignore index (usually 255) and background if needed?
                # Assuming 0 is background and valid class.
                # If 255 is ignore:
                unique_labels = unique_labels[unique_labels != 255]
                
                if len(unique_labels) > 0:
                    gt_masks_list = []
                    gt_labels_list = []
                    for label in unique_labels:
                        binary_mask = (mask == label).float() # (H, W)
                        gt_masks_list.append(binary_mask)
                        gt_labels_list.append(label)
                    
                    result['gt_masks'] = torch.stack(gt_masks_list) # (K, H, W)
                    result['gt_seg_labels'] = torch.tensor(gt_labels_list, dtype=torch.long)
                else:
                    # No valid objects
                    result['gt_masks'] = torch.zeros((0, mask.shape[0], mask.shape[1]))
                    result['gt_seg_labels'] = torch.zeros((0,), dtype=torch.long)
                
            # Handle Image Processing
            if isinstance(img, Image.Image):
                img = img.convert('RGB')
                ori_w, ori_h = img.size
                
                # Resize
                target_h, target_w = self.img_scale
                img_resized = F.resize(img, (target_h, target_w))
                
                # ToTensor
                img_tensor = F.to_tensor(img_resized)
                
                # Normalize
                mean = self.img_norm_cfg['mean']
                std = self.img_norm_cfg['std']
                img_tensor = F.normalize(img_tensor, mean=mean, std=std)
                
                # Update metainfo
                scale_factor = [target_w / ori_w, target_h / ori_h, target_w / ori_w, target_h / ori_h]
                result['img'] = img_tensor
                result['img_metas'] = {
                    'ori_shape': (ori_h, ori_w, 3),
                    'img_shape': (target_h, target_w, 3),
                    'pad_shape': (target_h, target_w, 3),
                    'scale_factor': scale_factor,
                    'batch_input_shape': (target_h, target_w),
                    'filename': getattr(self.dataset, 'filenames', [''])[idx] if hasattr(self.dataset, 'filenames') else str(idx)
                }
                
                # Resize Bboxes if present
                if len(result['gt_bboxes']) > 0:
                    result['gt_bboxes'][:, 0] *= scale_factor[0]
                    result['gt_bboxes'][:, 1] *= scale_factor[1]
                    result['gt_bboxes'][:, 2] *= scale_factor[2]
                    result['gt_bboxes'][:, 3] *= scale_factor[3]

                # Resize Masks if present
                if result['gt_masks'] is not None:
                     # Resize mask to target size (Nearest neighbor)
                     # Assuming mask is PIL
                     if isinstance(result['gt_masks'], Image.Image):
                         mask_resized = F.resize(result['gt_masks'], (target_h, target_w), interpolation=transforms.InterpolationMode.NEAREST)
                         result['gt_masks'] = np.array(mask_resized) # Convert to numpy for list
                     elif isinstance(result['gt_masks'], torch.Tensor):
                         # Resize tensor (K, H, W)
                         if result['gt_masks'].numel() > 0:
                             # F.resize expects (..., H, W)
                             mask_resized = F.resize(result['gt_masks'], (target_h, target_w), interpolation=transforms.InterpolationMode.NEAREST)
                             result['gt_masks'] = mask_resized
                         else:
                             # Empty tensor but update shape if needed?
                             # Keep it empty
                             pass

            return result
        except Exception as e:
            print(f"Error loading sample {idx} from task {self.task_type}: {e}")
            # Return None or a dummy sample?
            # Return a safe dummy
            return None

def collate_fn(batch):
    # Filter failed samples
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
        
    img = torch.stack([x['img'] for x in batch])
    img_metas = [x['img_metas'] for x in batch]
    
    gt_bboxes = [x['gt_bboxes'] for x in batch]
    gt_labels = [x['gt_labels'] for x in batch]
    gt_seg_labels = [x['gt_seg_labels'] for x in batch]
    
    # Masks
    gt_masks = [x['gt_masks'] for x in batch]
    # If all masks are None (e.g. only cls/det batch), pass None
    if all(m is None for m in gt_masks):
        gt_masks = None
    
    # Cls labels
    gt_cls_labels = [x['gt_cls_label'] for x in batch]
    # Stack if all present, otherwise handle mixed?
    # MultiTaskLearner logic for cls: "if 'gt_cls_label' in kwargs"
    # We can pass a tensor of labels. For samples without label (det/seg), use ignore_index?
    # Or separate them.
    # For now, if we mix tasks, we might need a robust way.
    # Let's stack them but fill dummy for others?
    # Easier: pass list? No, model usually expects Tensor for cls.
    # If mixed batch:
    # Filter only cls samples for cls loss?
    # The model forward_train logic: "if self.cls_head and gt_labels is not None"
    # But wait, in my reading of MultiTaskLearner, it used `gt_labels` for Det and `gt_cls_label` (kwargs) for Cls.
    # Let's pass `gt_cls_label` as a Tensor.
    
    valid_cls_labels = []
    for l in gt_cls_labels:
        if l is not None:
            valid_cls_labels.append(l)
        else:
            valid_cls_labels.append(torch.tensor(-100, dtype=torch.long)) # Ignore index
            
    gt_cls_label = torch.stack(valid_cls_labels)
    
    # Task type (assuming batch is consistent, take first)
    task_type = batch[0]['task'] if len(batch) > 0 and 'task' in batch[0] else None

    return dict(
        img=img,
        img_metas=img_metas,
        gt_bboxes=gt_bboxes,
        gt_labels=gt_labels,
        gt_masks=gt_masks,
        gt_seg_labels=gt_seg_labels,
        gt_cls_label=gt_cls_label,
        task_type=task_type
    )

def main():
    # import pdb; pdb.set_trace()
    args = parse_args()
    
    # Setup work dir
    work_dir = args.work_dir or os.path.join('work_dirs', os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(work_dir, exist_ok=True)
    
    # Logger
    logging.basicConfig(
        filename=os.path.join(work_dir, 'train.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    
    logger.info(f"Config: {args.config}")
    
    try:
        cfg = load_config(args.config)
        set_seed(args.seed)
        
        # Build datasets
        datasets = []
        
        # AID
        if 'aid' in cfg.data['train']:
            logger.info("Loading AID dataset...")
            aid_root = cfg.data['train']['aid']['root']
            aid_split = cfg.data['train']['aid'].get('split', 'train')
            # Assuming AIDDataset is implemented
            ds_aid = AIDDataset(root=aid_root, phase=aid_split)
            datasets.append(UnifiedDataset(ds_aid, 'cls', img_scale=(224, 224)))
            
        # DOTA
        if 'dota' in cfg.data['train']:
            logger.info("Loading DOTA dataset...")
            dota_root = cfg.data['train']['dota']['root']
            dota_split = cfg.data['train']['dota'].get('split', 'train')
            ds_dota = DOTADataset(root=dota_root, phase=dota_split)
            datasets.append(UnifiedDataset(ds_dota, 'det', img_scale=(224, 224)))
            
        # LoveDA
        if 'loveda' in cfg.data['train']:
            logger.info("Loading LoveDA dataset...")
            loveda_root = cfg.data['train']['loveda']['root']
            loveda_split = cfg.data['train']['loveda'].get('split', 'train')
            ds_loveda = LoveDADataset(root_dir=loveda_root, phase=loveda_split)
            datasets.append(UnifiedDataset(ds_loveda, 'seg', img_scale=(224, 224)))
            
        if not datasets:
            raise ValueError("No datasets loaded!")
            
        full_dataset = ConcatDataset(datasets)
        logger.info(f"Total samples: {len(full_dataset)}")
        
        # Create Iteration Strategy (Batch Sampler)
        strategy_cfg = getattr(cfg, 'iteration_strategy', {'type': 'Random'})
        batch_sampler = build_iteration_strategy(
            strategy_cfg,
            full_dataset, 
            batch_size=cfg.data['samples_per_gpu'], 
            drop_last=True,
            shuffle=True
        )
        
        dataloader = DataLoader(
            full_dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.data['workers_per_gpu'],
            collate_fn=collate_fn,
            prefetch_factor=2 if cfg.data['workers_per_gpu'] > 0 else None,
            persistent_workers=True if cfg.data['workers_per_gpu'] > 0 else False
        )

        # Build Validation Dataloaders
        val_loaders = {}
        if 'val' in cfg.data:
            logger.info("Building validation dataloaders...")
            val_cfg = cfg.data['val']
            if 'aid' in val_cfg:
                try:
                    ds = AIDDataset(root=val_cfg['aid']['root'], phase=val_cfg['aid']['split'])
                    ud = UnifiedDataset(ds, 'cls', img_scale=(224, 224))
                    val_loaders['cls'] = DataLoader(ud, batch_size=cfg.data['samples_per_gpu'], shuffle=False, num_workers=cfg.data['workers_per_gpu'], collate_fn=collate_fn)
                except Exception as e:
                    logger.warning(f"Failed to load AID val dataset: {e}")

            if 'dota' in val_cfg:
                try:
                    ds = DOTADataset(root=val_cfg['dota']['root'], phase=val_cfg['dota']['split'])
                    ud = UnifiedDataset(ds, 'det', img_scale=(1024, 1024))
                    val_loaders['det'] = DataLoader(ud, batch_size=cfg.data['samples_per_gpu'], shuffle=False, num_workers=cfg.data['workers_per_gpu'], collate_fn=collate_fn)
                except Exception as e:
                    logger.warning(f"Failed to load DOTA val dataset: {e}")

            if 'loveda' in val_cfg:
                try:
                    ds = LoveDADataset(root_dir=val_cfg['loveda']['root'], phase=val_cfg['loveda']['split'])
                    ud = UnifiedDataset(ds, 'seg', img_scale=(512, 512))
                    val_loaders['seg'] = DataLoader(ud, batch_size=cfg.data['samples_per_gpu'], shuffle=False, num_workers=cfg.data['workers_per_gpu'], collate_fn=collate_fn)
                except Exception as e:
                    logger.warning(f"Failed to load LoveDA val dataset: {e}")
        
        train_history = {'loss': [], 'val_acc': [], 'val_map': [], 'val_miou': []}
        
        # Build Model
        logger.info("Building model...")
        model = MultiTaskLearner(
            backbone_cfg=cfg.model['backbone_cfg'],
            neck_cfg=cfg.model['neck_cfg'],
            det_head_cfg=cfg.model['det_head_cfg'],
            seg_head_cfg=cfg.model['seg_head_cfg'],
            cls_head_cfg=cfg.model['cls_head_cfg']
        )
        model.to(args.device)
        
        # Optimizer
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.optimizer['lr'],
            weight_decay=cfg.optimizer['weight_decay']
        )
        
        # Loop
        max_epochs = cfg.runner['max_epochs']
        
        logger.info(f"Start training for {max_epochs} epochs...")
        
        for epoch in range(max_epochs):
            model.train()
            epoch_loss = 0
            steps = 0
            
            for i, batch in enumerate(dataloader):
                if batch is None:
                    continue
                    
                # Move to device
                img = batch['img'].to(args.device)
                gt_bboxes = [b.to(args.device) for b in batch['gt_bboxes']]
                gt_labels = [l.to(args.device) for l in batch['gt_labels']]
                gt_seg_labels = [l.to(args.device) for l in batch['gt_seg_labels']]
                gt_cls_label = batch['gt_cls_label'].to(args.device)
                gt_masks = [m.to(args.device) if isinstance(m, torch.Tensor) else m for m in batch['gt_masks']] if batch['gt_masks'] else None
                
                optimizer.zero_grad()
                
                logger.info(f"Step {steps}: Forward pass start")
                losses = model(
                    img=img,
                    img_metas=batch['img_metas'],
                    gt_bboxes=gt_bboxes,
                    gt_labels=gt_labels,
                    gt_masks=gt_masks,
                    gt_seg_labels=gt_seg_labels,
                    gt_cls_label=gt_cls_label,
                    return_loss=True,
                    task_type=batch.get('task_type')
                )
                logger.info(f"Step {steps}: Forward pass end")
                
                # Sum losses
                loss = sum(v for k, v in losses.items() if 'loss' in k and isinstance(v, torch.Tensor))
                
                # Check for NaN loss
                if torch.isnan(loss):
                    logger.error(f"NaN loss detected at step {i}!")
                    for k, v in losses.items():
                        if isinstance(v, torch.Tensor):
                            logger.error(f"{k}: {v.item()}")
                
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                steps += 1
                
                if i % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{max_epochs}] Step [{i}/{len(dataloader)}] Loss: {loss.item():.4f}")
                    
            avg_loss = epoch_loss / steps if steps > 0 else 0
            logger.info(f"Epoch [{epoch+1}/{max_epochs}] Finished. Avg Loss: {avg_loss:.4f}")
            train_history['loss'].append(avg_loss)
            
            # Save checkpoint
            ckpt_path = os.path.join(work_dir, f"epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")

            # Validation
            if val_loaders:
                logger.info("Running validation...")
                
                if 'cls' in val_loaders:
                    acc = validate(model, val_loaders['cls'], args.device, 'cls')
                    train_history['val_acc'].append(acc)
                    logger.info(f"Epoch {epoch+1} Val Acc (AID): {acc:.4f}")
                else:
                    train_history['val_acc'].append(0.0)
                    
                if 'det' in val_loaders:
                    map_score = validate(model, val_loaders['det'], args.device, 'det')
                    train_history['val_map'].append(map_score)
                    logger.info(f"Epoch {epoch+1} Val mAP (DOTA): {map_score:.4f}")
                else:
                    train_history['val_map'].append(0.0)
                    
                if 'seg' in val_loaders:
                    miou = validate(model, val_loaders['seg'], args.device, 'seg')
                    train_history['val_miou'].append(miou)
                    logger.info(f"Epoch {epoch+1} Val mIoU (LoveDA): {miou:.4f}")
                else:
                    train_history['val_miou'].append(0.0)
            else:
                train_history['val_acc'].append(0.0)
                train_history['val_map'].append(0.0)
                train_history['val_miou'].append(0.0)
                
            # Save history and plot
            with open(os.path.join(work_dir, 'train_history.json'), 'w') as f:
                json.dump(train_history, f)
                
            try:
                plot_curves(train_history, work_dir)
            except Exception as e:
                logger.warning(f"Failed to plot curves: {e}")
            
    except Exception as e:
        logger.error(f"Error occurred: {str(e)}")
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == '__main__':
    main()
