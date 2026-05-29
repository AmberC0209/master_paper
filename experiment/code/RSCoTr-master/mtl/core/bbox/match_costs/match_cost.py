import torch
import torch.nn.functional as F
from mtl.utils.registry import Registry, build_from_cfg
from torchvision.ops import generalized_box_iou, box_iou

MATCH_COSTS = Registry('match_costs')

def build_match_cost(cfg):
    return build_from_cfg(cfg, MATCH_COSTS)

@MATCH_COSTS.register_module()
class ClassificationCost:
    def __init__(self, weight=1.0):
        self.weight = weight

    def __call__(self, cls_pred, gt_labels):
        # cls_pred: (num_queries, num_classes)
        # gt_labels: (num_gts, )
        # MMLab DETR uses sigmoid or softmax depending on config, but cost usually uses probability
        # Simplified: assume cls_pred are logits
        cls_score = cls_pred.softmax(-1)
        cls_cost = -cls_score[:, gt_labels]
        return cls_cost * self.weight

@MATCH_COSTS.register_module()
class BBoxL1Cost:
    def __init__(self, weight=1.0, box_format='xyxy'):
        self.weight = weight
        self.box_format = box_format

    def __call__(self, bbox_pred, gt_bboxes):
        # bbox_pred: (num_queries, 4)
        # gt_bboxes: (num_gts, 4)
        # Using cdist for L1 distance
        bbox_cost = torch.cdist(bbox_pred, gt_bboxes, p=1)
        return bbox_cost * self.weight

@MATCH_COSTS.register_module()
class IoUCost:
    def __init__(self, iou_mode='giou', weight=1.0):
        self.iou_mode = iou_mode
        self.weight = weight

    def __call__(self, bbox_pred, gt_bboxes):
        # bbox_pred: (num_queries, 4)
        # gt_bboxes: (num_gts, 4)
        # Assumes both are in xyxy format for generalized_box_iou
        if self.iou_mode == 'giou':
            # generalized_box_iou returns (N, M) matrix
            iou = generalized_box_iou(bbox_pred, gt_bboxes)
            iou_cost = -iou
        else:
            iou = box_iou(bbox_pred, gt_bboxes)
            iou_cost = -iou
            
        return iou_cost * self.weight
