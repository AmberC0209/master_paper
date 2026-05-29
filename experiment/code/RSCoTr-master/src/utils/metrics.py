import torch
import numpy as np
from collections import Counter

def calculate_accuracy(preds, targets):
    """
    Calculate top-1 accuracy.
    preds: (N, C) logits or (N,) class indices
    targets: (N,) class indices
    """
    if preds.ndim == 2:
        preds = torch.argmax(preds, dim=1)
    
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    
    if total == 0:
        return 0.0
        
    return correct / total

def calculate_miou(preds, targets, num_classes):
    """
    Calculate mIoU for segmentation.
    preds: (N, H, W) or (N, H, W) logits
    targets: (N, H, W) class indices
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
        
    iou_list = []
    
    for cls_idx in range(num_classes):
        pred_mask = (preds == cls_idx)
        target_mask = (targets == cls_idx)
        
        intersection = np.logical_and(pred_mask, target_mask).sum()
        union = np.logical_or(pred_mask, target_mask).sum()
        
        if union == 0:
            iou_list.append(float('nan')) # Ignore this class
        else:
            iou_list.append(intersection / union)
            
    # Mean of valid classes
    valid_iou = [iou for iou in iou_list if not np.isnan(iou)]
    if not valid_iou:
        return 0.0
        
    return sum(valid_iou) / len(valid_iou)

def calculate_seg_metrics(preds, targets, num_classes):
    """
    Calculate OA and mF1 for segmentation.
    preds: (N, H, W) class indices
    targets: (N, H, W) class indices
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
        
    # OA (Overall Accuracy)
    correct = (preds == targets).sum()
    total = targets.size
    oa = correct / total if total > 0 else 0.0
    
    # mF1
    f1_list = []
    for cls_idx in range(num_classes):
        pred_mask = (preds == cls_idx)
        target_mask = (targets == cls_idx)
        
        tp = np.logical_and(pred_mask, target_mask).sum()
        fp = np.logical_and(pred_mask, ~target_mask).sum()
        fn = np.logical_and(~pred_mask, target_mask).sum()
        
        if tp + fp + fn == 0:
            f1_list.append(float('nan'))
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if precision + recall == 0:
                f1 = 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)
            f1_list.append(f1)
            
    valid_f1 = [f1 for f1 in f1_list if not np.isnan(f1)]
    mf1 = sum(valid_f1) / len(valid_f1) if valid_f1 else 0.0
    
    return oa, mf1

def calculate_map(det_results, gt_bboxes, gt_labels, iou_thr=0.5, num_classes=80):
    """
    Calculate mAP@0.5.
    det_results: list of (N, 5) tensors [x1, y1, x2, y2, score] for each image
                 OR list of list of (N, 5) tensors (per class) - MMDetection style
    gt_bboxes: list of (M, 4) tensors for each image
    gt_labels: list of (M,) tensors for each image
    """
    # Simplified mAP calculation
    # We assume det_results is list of [N, 6] (x1, y1, x2, y2, score, label) 
    # OR we convert MMDetection style list of lists to this format
    
    # Pre-process detections
    # If det_results is list of (bs) list of (num_classes) tensors
    formatted_dets = []
    for i, img_dets in enumerate(det_results):
        img_res = []
        if isinstance(img_dets, list): # Per class
            for cls_id, cls_dets in enumerate(img_dets):
                if cls_dets.shape[0] > 0:
                    # Add class label
                    labels = torch.full((cls_dets.shape[0], 1), cls_id, device=cls_dets.device)
                    img_res.append(torch.cat([cls_dets, labels], dim=1))
        elif isinstance(img_dets, torch.Tensor):
             img_res.append(img_dets)
             
        if img_res:
            formatted_dets.append(torch.cat(img_res, dim=0))
        else:
            formatted_dets.append(torch.zeros((0, 6)))

    aps = []
    
    for cls_id in range(num_classes):
        # Collect all preds and targets for this class
        cls_preds = []
        cls_gts = []
        
        total_gt = 0
        
        for i in range(len(formatted_dets)):
            # Get preds for this class
            dets = formatted_dets[i]
            if dets.shape[0] > 0:
                cls_dets = dets[dets[:, 5] == cls_id]
                cls_preds.append(cls_dets)
            else:
                cls_preds.append(torch.zeros((0, 6)))
                
            # Get gts for this class
            gts = gt_bboxes[i]
            lbls = gt_labels[i]
            cls_gts_inds = (lbls == cls_id)
            cls_gt_boxes = gts[cls_gts_inds]
            cls_gts.append(cls_gt_boxes)
            total_gt += cls_gt_boxes.shape[0]
            
        if total_gt == 0:
            continue
            
        # Process predictions across all images
        # Sort by score
        all_cls_preds = []
        for i, pred in enumerate(cls_preds):
            if pred.shape[0] > 0:
                # Add image index to track which image it belongs to
                img_idxs = torch.full((pred.shape[0], 1), i, device=pred.device)
                all_cls_preds.append(torch.cat([pred, img_idxs], dim=1))
        
        if not all_cls_preds:
            aps.append(0.0)
            continue
            
        all_cls_preds = torch.cat(all_cls_preds, dim=0)
        # Sort by score (descending)
        _, sort_idx = all_cls_preds[:, 4].sort(descending=True)
        all_cls_preds = all_cls_preds[sort_idx]
        
        tp = torch.zeros(all_cls_preds.shape[0])
        fp = torch.zeros(all_cls_preds.shape[0])
        
        # Track which GTs have been matched
        gt_matched = [torch.zeros(g.shape[0], dtype=torch.bool) for g in cls_gts]
        
        for i in range(all_cls_preds.shape[0]):
            pred = all_cls_preds[i]
            img_id = int(pred[6])
            box = pred[:4]
            
            gt_boxes = cls_gts[img_id]
            
            if gt_boxes.shape[0] == 0:
                fp[i] = 1
                continue
                
            # Calculate IoU
            ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
            
            if ious.numel() > 0:
                max_iou, max_idx = ious.max(dim=0)
                
                if max_iou >= iou_thr:
                    if not gt_matched[img_id][max_idx]:
                        tp[i] = 1
                        gt_matched[img_id][max_idx] = True
                    else:
                        fp[i] = 1 # Duplicate detection
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
                
        # Compute Precision/Recall
        tp_cumsum = torch.cumsum(tp, dim=0)
        fp_cumsum = torch.cumsum(fp, dim=0)
        
        recalls = tp_cumsum / total_gt
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
        
        # Average Precision (11-point or area under curve)
        # Simple VOC 2010+ style:
        recalls = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
        precisions = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
        
        # Smooth precision
        for i in range(precisions.shape[0] - 2, -1, -1):
            precisions[i] = torch.max(precisions[i], precisions[i + 1])
            
        # Integrate area
        i_list = torch.where(recalls[1:] != recalls[:-1])[0] + 1
        ap = torch.sum((recalls[i_list] - recalls[i_list - 1]) * precisions[i_list])
        aps.append(ap.item())
        
    if not aps:
        return 0.0
        
    return sum(aps) / len(aps)

def box_iou(boxes1, boxes2):
    """
    Calculate IoU between two sets of boxes.
    boxes1: (N, 4)
    boxes2: (M, 4)
    Returns: (N, M)
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    
    union = area1[:, None] + area2 - inter
    
    return inter / union
