import argparse
import os
import torch
import numpy as np
import sys
import importlib.util
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F
import cv2

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.multitask_learner import MultiTaskLearner

def parse_args():
    parser = argparse.ArgumentParser(description='Inference on an image')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('img', help='image file path')
    parser.add_argument('--device', default='cuda:0', help='device used for inference')
    parser.add_argument('--score-thr', type=float, default=0.3, help='bbox score threshold')
    parser.add_argument('--out', help='output image file path')
    args = parser.parse_args()
    return args

def load_config(config_path):
    spec = importlib.util.spec_from_file_location("config", config_path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg

def prepare_img(img_path, img_scale=(224, 224), img_norm_cfg=None):
    img = Image.open(img_path).convert('RGB')
    ori_w, ori_h = img.size
    
    # Resize
    target_h, target_w = img_scale
    img_resized = F.resize(img, (target_h, target_w))
    
    # ToTensor
    img_tensor = F.to_tensor(img_resized)
    
    # Normalize
    if img_norm_cfg is None:
        img_norm_cfg = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], to_rgb=True)
    
    mean = img_norm_cfg['mean']
    std = img_norm_cfg['std']
    img_tensor = F.normalize(img_tensor, mean=mean, std=std)
    
    # Add batch dim
    img_tensor = img_tensor.unsqueeze(0)
    
    scale_factor = [target_w / ori_w, target_h / ori_h, target_w / ori_w, target_h / ori_h]
    
    img_metas = [{
        'ori_shape': (ori_h, ori_w, 3),
        'img_shape': (target_h, target_w, 3),
        'pad_shape': (target_h, target_w, 3),
        'scale_factor': scale_factor,
        'batch_input_shape': (target_h, target_w),
        'filename': img_path
    }]
    
    return img_tensor, img_metas

def main():
    # import pdb; pdb.set_trace()
    args = parse_args()
    
    cfg = load_config(args.config)
    
    # Build model
    print("Building model...")
    model = MultiTaskLearner(
        backbone_cfg=cfg.model['backbone_cfg'],
        neck_cfg=cfg.model['neck_cfg'],
        det_head_cfg=cfg.model['det_head_cfg'],
        seg_head_cfg=cfg.model['seg_head_cfg'],
        cls_head_cfg=cfg.model['cls_head_cfg']
    )
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(args.device)
    model.eval()
    
    # Prepare data
    print(f"Processing image {args.img}...")
    img, img_metas = prepare_img(args.img, img_scale=(224, 224), img_norm_cfg=cfg.img_norm_cfg)
    img = img.to(args.device)
    
    # Forward
    with torch.no_grad():
        # result = model(return_loss=False, rescale=True, **data)
        # MultiTaskLearner.simple_test signature:
        # simple_test(self, img, img_metas, rescale=False)
        result = model(img, img_metas=img_metas, return_loss=False, rescale=True)
        
    print(f"Inference result keys: {result.keys()}")
    
    if args.out:
        print(f"Saving visualization to {args.out}...")
        img_show = cv2.imread(args.img)
        
        # Detection results
        if 'det' in result:
            det_result = result['det']
            print("Detection result found.")
            
            # Check for (bboxes, scores) format (custom DINOHead)
            # det_result is a list of results per image (batch size)
            if isinstance(det_result, list) and len(det_result) > 0:
                first_res = det_result[0]
                if isinstance(first_res, tuple) and len(first_res) == 2:
                     print("Format: (bboxes, scores)")
                     bboxes, scores = first_res
                     
                     if isinstance(bboxes, torch.Tensor):
                         bboxes = bboxes.cpu().numpy()
                         scores = scores.cpu().numpy()
                         
                     # bboxes: (N, 4), scores: (N, num_classes)
                     for i in range(bboxes.shape[0]):
                         cls_id = np.argmax(scores[i])
                         score = scores[i, cls_id]
                         
                         if score > args.score_thr:
                             x1, y1, x2, y2 = map(int, bboxes[i])
                             cv2.rectangle(img_show, (x1, y1), (x2, y2), (0, 255, 0), 2)
                             cv2.putText(img_show, f"cls_{cls_id}: {score:.2f}", (x1, y1-5), 
                                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Check for standard mmdet format: list of arrays per class
                elif isinstance(first_res, (list, np.ndarray)):
                     print("Format: list of arrays per class (Standard mmdet)")
                     # ... existing logic for mmdet format if needed ...
                     pass

        # Segmentation results
        if 'seg' in result:
            print("Segmentation result found.")
            seg_res = result['seg']
            if isinstance(seg_res, tuple):
                 all_cls_scores, all_mask_preds = seg_res
                 cls_pred = all_cls_scores[-1]
                 mask_pred = all_mask_preds[-1]
                 
                 img_h, img_w = img_show.shape[:2]
                 
                 # Interpolate
                 mask_pred = torch.nn.functional.interpolate(mask_pred, size=(img_h, img_w), mode='bilinear', align_corners=False)
                 
                 cls_scores = cls_pred.sigmoid()[..., :-1] # (1, Q, C)
                 mask_probs = mask_pred.sigmoid() # (1, Q, H, W)
                 
                 cls_scores = cls_scores.permute(0, 2, 1)
                 mask_probs_flat = mask_probs.flatten(2)
                 
                 sem_seg = torch.bmm(cls_scores, mask_probs_flat)
                 sem_seg = sem_seg.view(1, sem_seg.size(1), img_h, img_w)
                 
                 pred_mask = sem_seg.argmax(dim=1).squeeze(0).cpu().numpy() # (H, W)
                 
                 # Visualization
                 colors = np.array([
                     [0, 0, 0], 
                     [0, 0, 128], [0, 128, 0], [0, 128, 128],
                     [128, 0, 0], [128, 0, 128], [128, 128, 0], [192, 192, 192]
                 ], dtype=np.uint8)
                 
                 # Safe index
                 pred_mask[pred_mask >= len(colors)] = 0
                 
                 colored_mask = colors[pred_mask]
                 
                 # Resize colored_mask if needed? (It is H,W,3)
                 
                 # Blend
                 alpha = 0.5
                 img_show = cv2.addWeighted(img_show, 1-alpha, colored_mask, alpha, 0)
            
        # Classification results
        if 'cls' in result:
            cls_score = result['cls']
            print(f"Classification scores: {cls_score}")
            pred_cls = torch.argmax(cls_score, dim=1).item()
            cv2.putText(img_show, f"Pred Class: {pred_cls}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        cv2.imwrite(args.out, img_show)
        print(f"Saved to {args.out}")

if __name__ == '__main__':
    main()


