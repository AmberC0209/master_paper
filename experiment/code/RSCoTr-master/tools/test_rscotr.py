import argparse
import os
import sys
import torch
import logging
import importlib.util
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image
import torch.nn.functional as TF

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner
from src.datasets.aid import AIDDataset
from src.datasets.dota import DOTADataset
from src.datasets.loveda import LoveDADataset
from src.utils.common import set_seed
from src.utils.metrics import calculate_accuracy, calculate_map, calculate_miou, calculate_seg_metrics

# Config Loader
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
                img, target = data
                result['gt_bboxes'] = target.get('boxes', torch.zeros((0, 4)))
                result['gt_labels'] = target.get('labels', torch.zeros((0,), dtype=torch.long))
            elif self.task_type == 'seg':
                img, mask = data
                # For test, we need GT mask for evaluation
                result['gt_semantic_seg'] = mask
                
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
                
                # Resize Annotations (BBoxes)
                if len(result['gt_bboxes']) > 0:
                    result['gt_bboxes'][:, 0] *= scale_factor[0]
                    result['gt_bboxes'][:, 1] *= scale_factor[1]
                    result['gt_bboxes'][:, 2] *= scale_factor[2]
                    result['gt_bboxes'][:, 3] *= scale_factor[3]

                # For seg evaluation, we resize GT to target size for simplicity
                if result['gt_semantic_seg'] is not None:
                     result['gt_semantic_seg'] = F.resize(result['gt_semantic_seg'].unsqueeze(0), (target_h, target_w), interpolation=transforms.InterpolationMode.NEAREST).squeeze(0)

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
    
    gt_semantic_seg = [x['gt_semantic_seg'] for x in batch]
    if all(s is None for s in gt_semantic_seg): gt_semantic_seg = None
    elif any(s is None for s in gt_semantic_seg): 
        gt_semantic_seg = None
    else:
        gt_semantic_seg = torch.stack(gt_semantic_seg)
        
    gt_cls_labels = [x['gt_cls_label'] for x in batch]
    valid_cls = [l for l in gt_cls_labels if l is not None]
    gt_cls_label = torch.stack(valid_cls) if valid_cls else None
    
    task_type = batch[0]['task'] if len(batch) > 0 else None
    
    return dict(
        img=img, img_metas=img_metas, gt_bboxes=gt_bboxes, gt_labels=gt_labels,
        gt_semantic_seg=gt_semantic_seg, gt_cls_label=gt_cls_label,
        task_type=task_type
    )

def evaluate(model, dataloader, device, task_type):
    model.eval()
    all_preds, all_targets = [], []
    det_results, det_gt_bboxes, det_gt_labels = [], [], []
    seg_preds, seg_targets = [], []
    
    # print(f"Evaluating {task_type}...") # Be quiet
    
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
                # results['seg'] is (all_cls_scores, all_mask_preds)
                # We take the last one
                cls_scores = results['seg'][0][-1] # [bs, num_queries, num_classes+1]
                mask_preds = results['seg'][1][-1] # [bs, num_queries, h, w]
                
                bs = cls_scores.shape[0]
                for b in range(bs):
                    cls_score = cls_scores[b] # [num_queries, num_classes+1]
                    mask_pred = mask_preds[b] # [num_queries, h, w]
                    
                    # Remove no-object class (last one)
                    cls_prob = TF.softmax(cls_score, dim=-1)[:, :-1] # [num_queries, num_classes]
                    mask_prob = torch.sigmoid(mask_pred) # [num_queries, h, w]
                    
                    # Resize mask_prob to target size (224, 224)
                    # mask_prob: [num_queries, h, w] -> [1, num_queries, h, w]
                    mask_prob = TF.interpolate(mask_prob.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0)
                    
                    # Matrix multiplication: [num_classes, num_queries] @ [num_queries, h*w]
                    # -> [num_classes, h*w]
                    h, w = mask_prob.shape[1], mask_prob.shape[2]
                    seg_map = torch.mm(cls_prob.t(), mask_prob.view(mask_prob.shape[0], -1))
                    seg_map = seg_map.view(-1, h, w) # [num_classes, h, w]
                    
                    pred_label = seg_map.argmax(dim=0) # [h, w]
                    seg_preds.append(pred_label.cpu())
                    seg_targets.append(batch['gt_semantic_seg'][b].cpu())

    metrics = {}
    if task_type == 'cls' and all_preds:
        acc = calculate_accuracy(torch.cat(all_preds), torch.cat(all_targets))
        # print(f"AID Accuracy: {acc:.4f}")
        metrics['cls_oa'] = acc
        
    elif task_type == 'det' and det_results:
        num_classes = 15 # Default DOTA
        mAP = calculate_map(det_results, det_gt_bboxes, det_gt_labels, num_classes=num_classes)
        # print(f"DOTA mAP: {mAP:.4f}")
        metrics['det_map'] = mAP
        
    elif task_type == 'seg' and seg_preds:
        num_classes = 7 # Default LoveDA
        try:
            mIoU = calculate_miou(torch.stack(seg_preds), torch.stack(seg_targets), num_classes)
            oa, mf1 = calculate_seg_metrics(torch.stack(seg_preds), torch.stack(seg_targets), num_classes)
            # print(f"LoveDA mIoU: {mIoU:.4f}, OA: {oa:.4f}, mF1: {mf1:.4f}")
            metrics['seg_miou'] = mIoU
            metrics['seg_oa'] = oa
            metrics['seg_mf1'] = mf1
        except Exception as e:
            print(f"Error calculating seg metrics: {e}")
            metrics['seg_miou'] = 0.0
            metrics['seg_oa'] = 0.0
            metrics['seg_mf1'] = 0.0
            
    return metrics

def main():
    args = argparse.ArgumentParser()
    args.add_argument('config')
    args.add_argument('checkpoint')
    args.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = args.parse_args()
    
    cfg = load_config(args.config)
    
    # Model
    print("Building model...")
    model_cfg = cfg.model.copy()
    if 'type' in model_cfg:
        del model_cfg['type']
    model = MultiTaskLearner(**model_cfg)
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(args.device)
    model.eval()
    
    # Loaders
    if 'test' in cfg.data:
        data_cfg = cfg.data['test']
    else:
        print("Warning: 'test' split not found in config, using 'val'")
        data_cfg = cfg.data['val']
        
    # AID
    if 'aid' in data_cfg:
        ds_aid = AIDDataset(data_root=data_cfg['aid']['root'], split=data_cfg['aid'].get('split', 'test'))
        ud_aid = UnifiedDataset(ds_aid, 'cls', img_scale=(224, 224))
        loader_aid = DataLoader(ud_aid, batch_size=cfg.data['samples_per_gpu']['cls'], 
                               shuffle=False, num_workers=0, collate_fn=collate_fn)
        evaluate(model, loader_aid, args.device, 'cls')
        
    # DOTA
    if 'dota' in data_cfg:
        ds_dota = DOTADataset(data_root=data_cfg['dota']['root'], split=data_cfg['dota'].get('split', 'test'))
        ud_dota = UnifiedDataset(ds_dota, 'det', img_scale=(224, 224))
        loader_dota = DataLoader(ud_dota, batch_size=cfg.data['samples_per_gpu']['det'], 
                               shuffle=False, num_workers=0, collate_fn=collate_fn)
        evaluate(model, loader_dota, args.device, 'det')
        
    # LoveDA
    if 'loveda' in data_cfg:
        ds_loveda = LoveDADataset(data_root=data_cfg['loveda']['root'], split=data_cfg['loveda'].get('split', 'test'))
        ud_loveda = UnifiedDataset(ds_loveda, 'seg', img_scale=(224, 224))
        loader_loveda = DataLoader(ud_loveda, batch_size=cfg.data['samples_per_gpu']['seg'], 
                               shuffle=False, num_workers=0, collate_fn=collate_fn)
        evaluate(model, loader_loveda, args.device, 'seg')

if __name__ == '__main__':
    main()
