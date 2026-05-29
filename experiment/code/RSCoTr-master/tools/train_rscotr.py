import argparse
import os
import sys
import time
import logging
import importlib.util
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner
from src.datasets.aid import AIDDataset
from src.datasets.dota import DOTADataset
from src.datasets.loveda import LoveDADataset
from src.utils.common import set_seed
from src.utils.metrics import calculate_accuracy, calculate_map, calculate_miou

# Config Loader with _base_ support
def load_config(config_path):
    """Load config file with support for _base_ inheritance."""
    try:
        # Try using the Config class from mtl.utils.config if available
        from mtl.utils.config import Config
        return Config.fromfile(config_path)
    except ImportError:
        # Fallback to simple loading with _base_ support
        config_path = os.path.abspath(config_path)
        config_dir = os.path.dirname(config_path)
        
        spec = importlib.util.spec_from_file_location("config", config_path)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        
        # Handle _base_ inheritance
        if hasattr(cfg, '_base_'):
            base_path = cfg._base_
            if not os.path.isabs(base_path):
                base_path = os.path.join(config_dir, base_path)
            base_path = os.path.normpath(base_path)
            
            # Load base config
            base_cfg = load_config(base_path)
            
            # Merge: base config first, then current config overrides
            for key in dir(base_cfg):
                if not key.startswith('_'):
                    if not hasattr(cfg, key):
                        setattr(cfg, key, getattr(base_cfg, key))
                    else:
                        # For dict attributes, merge recursively
                        base_val = getattr(base_cfg, key)
                        curr_val = getattr(cfg, key)
                        if isinstance(base_val, dict) and isinstance(curr_val, dict):
                            merged = _merge_dict(base_val, curr_val)
                            setattr(cfg, key, merged)
        
        return cfg

def _merge_dict(base_dict, override_dict):
    """Recursively merge two dictionaries."""
    result = base_dict.copy()
    for key, value in override_dict.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dict(result[key], value)
        else:
            result[key] = value
    return result

# Unified Dataset Wrapper (simplified for specific use)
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
                img, target = data
                result['gt_bboxes'] = target.get('boxes', torch.zeros((0, 4)))
                result['gt_labels'] = target.get('labels', torch.zeros((0,), dtype=torch.long))
            elif self.task_type == 'seg':
                img, mask = data
                unique_labels = torch.unique(mask)
                unique_labels = unique_labels[unique_labels != 255]
                if len(unique_labels) > 0:
                    gt_masks_list = []
                    gt_labels_list = []
                    for label in unique_labels:
                        binary_mask = (mask == label).float()
                        gt_masks_list.append(binary_mask)
                        gt_labels_list.append(label)
                    result['gt_masks'] = torch.stack(gt_masks_list)
                    result['gt_seg_labels'] = torch.tensor(gt_labels_list, dtype=torch.long)
                else:
                    result['gt_masks'] = torch.zeros((0, mask.shape[0], mask.shape[1]))
                    result['gt_seg_labels'] = torch.zeros((0,), dtype=torch.long)

            # Image Processing
            if isinstance(img, Image.Image):
                img = img.convert('RGB')
                ori_w, ori_h = img.size
                target_h, target_w = self.img_scale
                img_resized = F.resize(img, (target_h, target_w))
                img_tensor = F.to_tensor(img_resized)
                mean = self.img_norm_cfg['mean']
                std = self.img_norm_cfg['std']
                img_tensor = F.normalize(img_tensor, mean=mean, std=std)
                
                scale_factor = [target_w / ori_w, target_h / ori_h, target_w / ori_w, target_h / ori_h]
                result['img'] = img_tensor
                result['img_metas'] = {
                    'ori_shape': (ori_h, ori_w, 3),
                    'img_shape': (target_h, target_w, 3),
                    'pad_shape': (target_h, target_w, 3),
                    'scale_factor': scale_factor,
                    'batch_input_shape': (target_h, target_w),
                    'filename': str(idx)
                }
                
                # Resize Annotations
                if len(result['gt_bboxes']) > 0:
                    result['gt_bboxes'][:, 0] *= scale_factor[0]
                    result['gt_bboxes'][:, 1] *= scale_factor[1]
                    result['gt_bboxes'][:, 2] *= scale_factor[2]
                    result['gt_bboxes'][:, 3] *= scale_factor[3]

                if result['gt_masks'] is not None and result['gt_masks'].numel() > 0:
                    result['gt_masks'] = F.resize(result['gt_masks'], (target_h, target_w), interpolation=transforms.InterpolationMode.NEAREST)

            return result
        except Exception as e:
            print(f"Error loading sample {idx} from task {self.task_type}: {e}")
            return None

def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0: return None
    
    img = torch.stack([x['img'] for x in batch])
    img_metas = [x['img_metas'] for x in batch]
    gt_bboxes = [x['gt_bboxes'] for x in batch]
    gt_labels = [x['gt_labels'] for x in batch]
    gt_seg_labels = [x['gt_seg_labels'] for x in batch]
    gt_masks = [x['gt_masks'] for x in batch]
    if all(m is None for m in gt_masks): gt_masks = None
    
    gt_cls_labels = [x['gt_cls_label'] for x in batch]
    valid_cls = [l for l in gt_cls_labels if l is not None]
    gt_cls_label = torch.stack(valid_cls) if valid_cls else None
    
    task_type = batch[0]['task'] if len(batch) > 0 else None
    
    return dict(
        img=img, img_metas=img_metas, gt_bboxes=gt_bboxes, gt_labels=gt_labels,
        gt_masks=gt_masks, gt_seg_labels=gt_seg_labels, gt_cls_label=gt_cls_label,
        task_type=task_type
    )

def validate(model, dataloader, device, task_type):
    model.eval()
    all_preds, all_targets = [], []
    det_results, det_gt_bboxes, det_gt_labels = [], [], []
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if batch is None: continue
            img = batch['img'].to(device)
            results = model(img, img_metas=batch['img_metas'], return_loss=False)
            
            if task_type == 'cls':
                all_preds.append(results['cls'])
                all_targets.append(batch['gt_cls_label'].to(device))
            elif task_type == 'det':
                for item in results['det']:
                    if isinstance(item, tuple):
                        bboxes, scores = item
                        max_scores, labels = scores.max(dim=1)
                        det_tensor = torch.cat([bboxes, max_scores.unsqueeze(1), labels.unsqueeze(1).float()], dim=1)
                        det_results.append(det_tensor)
                    else:
                        det_results.append(item)
                det_gt_bboxes.extend([b.to(device) for b in batch['gt_bboxes']])
                det_gt_labels.extend([l.to(device) for l in batch['gt_labels']])
            elif task_type == 'seg':
                # Simplified Seg Eval
                pass

    model.train()
    if task_type == 'cls' and all_preds:
        return calculate_accuracy(torch.cat(all_preds), torch.cat(all_targets))
    elif task_type == 'det' and det_results:
        return calculate_map(det_results, det_gt_bboxes, det_gt_labels, num_classes=getattr(model.det_head, 'num_classes', 15))
    return 0.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-iters', type=int, default=None)
    args = parser.parse_args()
    
    work_dir = args.work_dir or os.path.join('work_dirs', os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(work_dir, exist_ok=True)
    
    logging.basicConfig(filename=os.path.join(work_dir, 'train.log'), level=logging.INFO, format='%(asctime)s - %(message)s')
    logger = logging.getLogger(__name__)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    
    cfg = load_config(args.config)
    set_seed(args.seed)
    
    # 1. Datasets & Loaders (Separate)
    loaders = {}
    
    # AID (Cls)
    if 'aid' in cfg.data['train']:
        ds_aid = AIDDataset(data_root=cfg.data['train']['aid']['root'], split=cfg.data['train']['aid'].get('split', 'train'))
        ud_aid = UnifiedDataset(ds_aid, 'cls', img_scale=(224, 224))
        loaders['cls'] = DataLoader(ud_aid, batch_size=cfg.data['samples_per_gpu']['cls'], 
                                   shuffle=True, num_workers=cfg.data['workers_per_gpu'], 
                                   collate_fn=collate_fn, drop_last=True)
        logger.info(f"AID Loader: {len(ds_aid)} samples, BS={cfg.data['samples_per_gpu']['cls']}")

    # DOTA (Det)
    if 'dota' in cfg.data['train']:
        ds_dota = DOTADataset(data_root=cfg.data['train']['dota']['root'], split=cfg.data['train']['dota'].get('split', 'train'))
        ud_dota = UnifiedDataset(ds_dota, 'det', img_scale=(224, 224))
        loaders['det'] = DataLoader(ud_dota, batch_size=cfg.data['samples_per_gpu']['det'], 
                                   shuffle=True, num_workers=cfg.data['workers_per_gpu'], 
                                   collate_fn=collate_fn, drop_last=True)
        logger.info(f"DOTA Loader: {len(ds_dota)} samples, BS={cfg.data['samples_per_gpu']['det']}")

    # LoveDA (Seg)
    if 'loveda' in cfg.data['train']:
        ds_loveda = LoveDADataset(data_root=cfg.data['train']['loveda']['root'], split=cfg.data['train']['loveda'].get('split', 'train'))
        ud_loveda = UnifiedDataset(ds_loveda, 'seg', img_scale=(224, 224))
        loaders['seg'] = DataLoader(ud_loveda, batch_size=cfg.data['samples_per_gpu']['seg'], 
                                   shuffle=True, num_workers=cfg.data['workers_per_gpu'], 
                                   collate_fn=collate_fn, drop_last=True)
        logger.info(f"LoveDA Loader: {len(ds_loveda)} samples, BS={cfg.data['samples_per_gpu']['seg']}")

    # 2. Model
    model_cfg = cfg.model.copy()
    if 'type' in model_cfg:
        del model_cfg['type']
    model = MultiTaskLearner(**model_cfg)
    model.to(args.device)
    
    # 3. Optimizer (Parameter Groups)
    params = []
    # Backbone
    params.append({'params': model.backbone.parameters(), 'lr': cfg.optimizer['backbone_lr']})
    # Heads
    head_params = []
    if model.neck: head_params.extend(model.neck.parameters())
    if model.det_head: head_params.extend(model.det_head.parameters())
    if model.seg_head: head_params.extend(model.seg_head.parameters())
    if model.cls_head: head_params.extend(model.cls_head.parameters())
    params.append({'params': head_params, 'lr': cfg.optimizer['lr']})
    
    optimizer = optim.AdamW(params, weight_decay=cfg.optimizer['weight_decay'], betas=cfg.optimizer['betas'])
    
    # 4. Training Loop
    max_iters = args.max_iters if args.max_iters is not None else cfg.runner['max_iters']
    
    # Training Strategy
    training_strategy = getattr(cfg, 'training_strategy', 'round_robin')
    available_tasks = [t for t in ['cls', 'seg', 'det'] if t in loaders]
    iterators = {t: iter(loaders[t]) for t in available_tasks}
    
    # Calculate iterations per epoch (one full cycle through all tasks)
    # For round_robin, one epoch = len(available_tasks) iterations
    # For other strategies, we'll use a reasonable estimate
    if training_strategy == 'round_robin':
        iters_per_epoch = len(available_tasks) if available_tasks else 1
    else:
        # Use average dataset size as estimate
        if available_tasks:
            iters_per_epoch = max(len(loaders[t]) for t in available_tasks)
        else:
            iters_per_epoch = 1
    total_epochs = max_iters // iters_per_epoch + (1 if max_iters % iters_per_epoch > 0 else 0)
    
    logger.info(f"Start training for {max_iters} iterations ({total_epochs} epochs, ~{iters_per_epoch} iters/epoch). Strategy: {training_strategy}")
    
    model.train()
    start_time = time.time()
    
    # Loss tracking for plotting
    loss_history = {
        'total': [],
        'iterations': []
    }
    epoch_loss_history = {
        'total': [],
        'epochs': []
    }
    current_epoch_losses = defaultdict(list)
    
    import random
    
    # Pre-compute weighted probs if needed
    if training_strategy == 'weighted_random':
        # Default weights based on sample counts (inverse or proportional? Usually proportional to dataset size for balance or custom)
        # Here we assume user provides weights or we use equal
        # Let's check if config has task_weights
        task_probs = getattr(cfg, 'task_probs', None)
        if task_probs is None:
             # Default to equal
             task_probs = [1.0/len(available_tasks)] * len(available_tasks)
        else:
             # Order matching available_tasks
             # This is tricky if some tasks are missing. Let's assume config aligns with ['cls', 'seg', 'det']
             # and filter
             full_tasks = ['cls', 'seg', 'det']
             full_probs = task_probs # e.g. [0.2, 0.3, 0.5]
             filtered_probs = []
             for i, t in enumerate(full_tasks):
                 if t in available_tasks:
                     filtered_probs.append(full_probs[i])
             # Normalize
             total = sum(filtered_probs)
             task_probs = [p/total for p in filtered_probs]

    for i in range(max_iters):
        # Select Task
        if training_strategy == 'round_robin':
            task = available_tasks[i % len(available_tasks)]
        elif training_strategy == 'uniform_random':
            task = random.choice(available_tasks)
        elif training_strategy == 'weighted_random':
            task = random.choices(available_tasks, weights=task_probs, k=1)[0]
        elif training_strategy == 'repeated_sequence':
             # Assume A, A, B, B, C, C
             # Or defined sequence
             seq = getattr(cfg, 'repeated_sequence', available_tasks)
             # Filter seq for available
             seq = [t for t in seq if t in available_tasks]
             if not seq: seq = available_tasks
             task = seq[i % len(seq)]
        else:
             # Default Round Robin
             task = available_tasks[i % len(available_tasks)]
             
        if task not in iterators: continue 
        
        try:
            batch = next(iterators[task])
        except StopIteration:
            iterators[task] = iter(loaders[task])
            batch = next(iterators[task])
            
        if batch is None: continue
        
        # Move to device
        batch['img'] = batch['img'].to(args.device)
        if batch['gt_cls_label'] is not None: batch['gt_cls_label'] = batch['gt_cls_label'].to(args.device)
        if batch['gt_bboxes']: batch['gt_bboxes'] = [b.to(args.device) for b in batch['gt_bboxes']]
        if batch['gt_labels']: batch['gt_labels'] = [l.to(args.device) for l in batch['gt_labels']]
        if batch['gt_masks']: batch['gt_masks'] = [m.to(args.device) for m in batch['gt_masks']]
        if batch['gt_seg_labels']: batch['gt_seg_labels'] = [l.to(args.device) for l in batch['gt_seg_labels']]

        optimizer.zero_grad()
        
        # Forward (Loss calculated inside model based on task/data)
        losses = model(batch['img'], img_metas=batch['img_metas'], 
                      gt_bboxes=batch['gt_bboxes'], gt_labels=batch['gt_labels'],
                      gt_masks=batch['gt_masks'], gt_seg_labels=batch['gt_seg_labels'],
                      gt_cls_label=batch['gt_cls_label'], task_type=task)
        
        # Weighted Sum
        total_loss = 0
        loss_dict = {}
        
        # Loss Weights from Config
        loss_weights = getattr(cfg, 'loss_weights', {'cls': 1.0, 'det': 1.0, 'seg': 0.1})
        
        for name, val in losses.items():
            weight = 1.0
            if 'cls' in name: weight = loss_weights.get('cls', 1.0)
            elif 'det' in name: weight = loss_weights.get('det', 1.0)
            elif 'seg' in name: weight = loss_weights.get('seg', 0.1)
            
            total_loss = total_loss + val * weight
            loss_dict[name] = val.item()
            
        total_loss.backward()
        
        # Gradient Clip
        if 'grad_clip' in cfg.optimizer_config:
            torch.nn.utils.clip_grad_norm_(model.parameters(), **cfg.optimizer_config['grad_clip'])
            
        optimizer.step()
        
        # Record losses
        loss_history['total'].append(total_loss.item())
        loss_history['iterations'].append(i)
        for k, v in loss_dict.items():
            current_epoch_losses[k].append(v)
        current_epoch_losses['total'].append(total_loss.item())
        
        # LR Schedule (Step)
        if i in cfg.lr_config['step']:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.1
                
        # Logging
        if i % cfg.log_config['interval'] == 0:
            log_str = f"Iter [{i}/{max_iters}] Task: {task} Loss: {total_loss.item():.4f}"
            for k, v in loss_dict.items():
                log_str += f" {k}: {v:.4f}"
            logger.info(log_str)
        
        # Epoch summary
        current_epoch = i // iters_per_epoch
        if (i + 1) % iters_per_epoch == 0 or i == max_iters - 1:
            # Calculate epoch averages
            epoch_avg_losses = {}
            for k, v in current_epoch_losses.items():
                if v:
                    epoch_avg_losses[k] = np.mean(v)
            
            # Print epoch summary
            epoch_num = current_epoch + 1
            elapsed_time = time.time() - start_time
            avg_time_per_iter = elapsed_time / (i + 1)
            remaining_iters = max_iters - i - 1
            eta = avg_time_per_iter * remaining_iters
            
            print("\n" + "="*80)
            print(f"Epoch [{epoch_num}/{total_epochs}] (Iter {i+1}/{max_iters})")
            print(f"Time: {elapsed_time/3600:.2f}h | ETA: {eta/3600:.2f}h")
            print("-"*80)
            print(f"Average Losses:")
            print(f"  Total Loss: {epoch_avg_losses.get('total', 0):.4f}")
            for k, v in epoch_avg_losses.items():
                if k != 'total':
                    print(f"  {k}: {v:.4f}")
            print("="*80 + "\n")
            
            # Log to file
            logger.info(f"Epoch [{epoch_num}/{total_epochs}] Summary:")
            logger.info(f"  Total Loss: {epoch_avg_losses.get('total', 0):.4f}")
            for k, v in epoch_avg_losses.items():
                if k != 'total':
                    logger.info(f"  {k}: {v:.4f}")
            
            # Save epoch loss
            epoch_loss_history['total'].append(epoch_avg_losses.get('total', 0))
            epoch_loss_history['epochs'].append(epoch_num)
            
            # Reset epoch losses
            current_epoch_losses = defaultdict(list)
            
        # Validation / Save
        if i > 0 and i % cfg.checkpoint_config['interval'] == 0:
            torch.save(model.state_dict(), os.path.join(work_dir, f'iter_{i}.pth'))
            logger.info(f"Saved checkpoint iter_{i}.pth")
    if args.max_iters is not None:
        torch.save(model.state_dict(), os.path.join(work_dir, f'iter_{i}.pth'))
        logger.info(f"Saved checkpoint iter_{i}.pth (final)")
    
    # Training completed - plot loss curves
    print("\n" + "="*80)
    print("Training Completed! Generating loss curves...")
    print("="*80)
    
    # Plot iteration-based loss curve
    if len(loss_history['total']) > 0:
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Total loss over iterations
        plt.subplot(1, 2, 1)
        plt.plot(loss_history['iterations'], loss_history['total'], 'b-', alpha=0.6, linewidth=0.5)
        # Smooth curve (moving average)
        if len(loss_history['total']) > 100:
            window = min(100, len(loss_history['total']) // 10)
            smoothed = np.convolve(loss_history['total'], np.ones(window)/window, mode='valid')
            smoothed_iters = loss_history['iterations'][window-1:]
            plt.plot(smoothed_iters, smoothed, 'r-', linewidth=2, label='Smoothed')
        plt.xlabel('Iteration')
        plt.ylabel('Total Loss')
        plt.title('Training Loss (Iteration-based)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Plot 2: Epoch-based loss curve
        plt.subplot(1, 2, 2)
        if len(epoch_loss_history['total']) > 0:
            plt.plot(epoch_loss_history['epochs'], epoch_loss_history['total'], 'g-o', linewidth=2, markersize=6)
            plt.xlabel('Epoch')
            plt.ylabel('Average Total Loss')
            plt.title('Training Loss (Epoch-based)')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        loss_curve_path = os.path.join(work_dir, 'loss_curves.png')
        plt.savefig(loss_curve_path, dpi=150, bbox_inches='tight')
        print(f"Loss curves saved to: {loss_curve_path}")
        plt.close()
    
    # Save loss data to file
    loss_data_path = os.path.join(work_dir, 'loss_history.npz')
    np.savez(loss_data_path,
             iterations=loss_history['iterations'],
             total_loss=loss_history['total'],
             epochs=epoch_loss_history['epochs'],
             epoch_total_loss=epoch_loss_history['total'])
    print(f"Loss history saved to: {loss_data_path}")
    
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time/3600:.2f} hours")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
