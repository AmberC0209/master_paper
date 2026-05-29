import torch
from scipy.optimize import linear_sum_assignment
from mtl.utils.registry import Registry, build_from_cfg
from ..match_costs.match_cost import build_match_cost
from .assign_result import AssignResult

ASSIGNERS = Registry('assigners')

def build_assigner(cfg):
    return build_from_cfg(cfg, ASSIGNERS)

@ASSIGNERS.register_module()
class HungarianAssigner:
    def __init__(self, cls_cost=dict(type='ClassificationCost', weight=1.), reg_cost=dict(type='BBoxL1Cost', weight=1.0), iou_cost=dict(type='IoUCost', weight=0.0)):
        self.cls_cost = build_match_cost(cls_cost)
        self.reg_cost = build_match_cost(reg_cost)
        self.iou_cost = build_match_cost(iou_cost)

    def assign(self, bbox_pred, cls_pred, gt_bboxes, gt_labels, img_meta, gt_bboxes_ignore=None, eps=1e-7):
        num_gts, num_bboxes = gt_bboxes.size(0), bbox_pred.size(0)

        assigned_gt_inds = bbox_pred.new_full((num_bboxes, ), 0, dtype=torch.long)
        assigned_labels = bbox_pred.new_full((num_bboxes, ), -1, dtype=torch.long)
        
        if num_gts == 0 or num_bboxes == 0:
            if num_gts == 0:
                # No truth, assigned_gt_inds initialized to 0
                pass
            return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)

        # 2. compute the weighted costs
        cls_cost = self.cls_cost(cls_pred, gt_labels)
        reg_cost = self.reg_cost(bbox_pred, gt_bboxes)
        iou_cost = self.iou_cost(bbox_pred, gt_bboxes)
        
        cost = cls_cost + reg_cost + iou_cost
        
        # 3. do Hungarian matching on CPU using scipy
        cost = cost.detach().cpu()
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(bbox_pred.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(bbox_pred.device)
        
        # 4. assign results
        # 0 means negative, >0 means positive (index + 1)
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_labels[matched_col_inds]
        
        return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)
