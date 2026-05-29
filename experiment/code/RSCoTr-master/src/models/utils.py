import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_, normal_
import copy
import math

class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super(BaseModule, self).__init__()
        self.init_cfg = init_cfg

    def init_weights(self):
        # Basic initialization logic or pass
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                constant_(m.weight, 1)
                constant_(m.bias, 0)

def multi_apply(func, *args, **kwargs):
    """Apply function to a list of arguments."""
    pfunc = partial(func, **kwargs) if kwargs else func
    map_results = map(pfunc, *args)
    return tuple(map(list, zip(*map_results)))

from functools import partial

def inverse_sigmoid(x, eps=1e-5):
    """Inverse function of sigmoid.
    Args:
        x (Tensor): The tensor to do the
            inverse.
        eps (float): EPS avoid numerical
            overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse
            function of sigmoid, has same
            shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)

def bias_init_with_prob(prior_prob):
    """initialize conv/fc bias value according to a given probability value."""
    bias_init = float(-torch.log(torch.tensor((1 - prior_prob) / prior_prob)))
    return bias_init

def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)

def build_activation_layer(cfg):
    """Build activation layer."""
    if cfg is None:
        return nn.Identity()
    type_ = cfg.get('type', 'ReLU')
    inplace = cfg.get('inplace', True)
    if type_ == 'ReLU':
        return nn.ReLU(inplace=inplace)
    elif type_ == 'GELU':
        return nn.GELU()
    elif type_ == 'PReLU':
        return nn.PReLU()
    # Add other activations as needed
    return nn.ReLU(inplace=inplace)

def bbox_cxcywh_to_xyxy(bbox):
    cx, cy, w, h = bbox.unbind(-1)
    b = [(cx - 0.5 * w), (cy - 0.5 * h),
         (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(b, dim=-1)

def bbox_xyxy_to_cxcywh(bbox):
    x1, y1, x2, y2 = bbox.unbind(-1)
    b = [(x1 + x2) / 2, (y1 + y2) / 2,
         (x2 - x1), (y2 - y1)]
    return torch.stack(b, dim=-1)

from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou, box_iou

class AssignResult:
    def __init__(self, num_gts, gt_inds, max_overlaps=None, labels=None):
        self.num_gts = num_gts
        self.gt_inds = gt_inds
        self.max_overlaps = max_overlaps
        self.labels = labels

class ClassificationCost:
    def __init__(self, weight=1.0):
        self.weight = weight
    def __call__(self, cls_pred, gt_labels):
        cls_score = cls_pred.softmax(-1)
        cls_cost = -cls_score[:, gt_labels]
        return cls_cost * self.weight

class FocalLossCost:
    def __init__(self, weight=1.0, alpha=0.25, gamma=2.0, eps=1e-12, binary_input=False):
        self.weight = weight
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.binary_input = binary_input

    def __call__(self, cls_pred, gt_labels):
        # cls_pred: (n_query, n_class) or (n_query, n_pixel)
        # gt_labels: (n_gt) or (n_gt, n_pixel)
        
        if self.binary_input:
            # For mask focal loss cost
            # cls_pred: (n_query, H, W) -> flatten -> (n_query, K)
            # gt_labels: (n_gt, H, W) -> flatten -> (n_gt, K)
            cls_pred = cls_pred.flatten(1)
            gt_labels = gt_labels.flatten(1).float()
            
            n_pred = cls_pred.shape[0]
            n_gt = gt_labels.shape[0]
            
            # Sigmoid
            cls_pred_sigmoid = cls_pred.sigmoid()
            
            # neg_cost = -(1-alpha) * pred**gamma * log(1-pred)
            # pos_cost = -alpha * (1-pred)**gamma * log(pred)
            
            # We want pairwise cost (n_pred, n_gt)
            # This is heavy for large K.
            # Usually we use simplified version or just iterate?
            # Or use matrix operations.
            
            # pos_cost term: only for where gt=1
            # neg_cost term: only for where gt=0
            
            # cost = - (gt * alpha * (1-p)^gamma * log(p) + (1-gt) * (1-alpha) * p^gamma * log(1-p))
            # cost = - gt * (...) - (1-gt) * (...)
            # cost = - gt * (pos - neg) - neg
            
            neg_cost = -(1 - self.alpha) * (cls_pred_sigmoid ** self.gamma) * torch.log(1 - cls_pred_sigmoid + self.eps)
            pos_cost = -self.alpha * ((1 - cls_pred_sigmoid) ** self.gamma) * torch.log(cls_pred_sigmoid + self.eps)
            
            # neg_cost: (n_pred, K)
            # Sum over K
            neg_cost_sum = neg_cost.sum(1) # (n_pred)
            
            # We need (n_pred, n_gt)
            # cost[i, j] = sum_k ( - gt[j, k] * (pos[i, k] - neg[i, k]) - neg[i, k] )
            #            = - sum_k ( gt[j, k] * (pos[i, k] - neg[i, k]) ) - sum_k neg[i, k]
            #            = - ( (pos - neg) @ gt.T ) - neg_cost_sum
            
            term1 = torch.matmul((pos_cost - neg_cost), gt_labels.t())
            cost = term1 + neg_cost_sum.unsqueeze(1)
            return cost * self.weight

        else:
            # For class focal loss cost
            # cls_pred: (n_query, n_class)
            # gt_labels: (n_gt)
            
            cls_pred_sigmoid = cls_pred.sigmoid()
            neg_cost = -(1 - self.alpha) * (cls_pred_sigmoid ** self.gamma) * torch.log(1 - cls_pred_sigmoid + self.eps)
            pos_cost = -self.alpha * ((1 - cls_pred_sigmoid) ** self.gamma) * torch.log(cls_pred_sigmoid + self.eps)
            
            # Gather pos_cost for gt_labels
            # gt_labels are indices.
            # We need cost matrix (n_query, n_gt)
            
            # cost[i, j] = pos_cost[i, gt_labels[j]] - neg_cost[i, gt_labels[j]] + sum(neg_cost[i])
            # Because for class j, we pay pos_cost, and remove neg_cost (which was added in sum)
            
            cost = neg_cost.sum(1, keepdim=True) - neg_cost[:, gt_labels] + pos_cost[:, gt_labels]
            return cost * self.weight

class DiceCost:
    def __init__(self, weight=1.0, pred_act=False, eps=1e-3):
        self.weight = weight
        self.pred_act = pred_act
        self.eps = eps
    
    def __call__(self, mask_pred, gt_masks):
        mask_pred = mask_pred.flatten(1)
        gt_masks = gt_masks.flatten(1).float()
        
        if self.pred_act:
            mask_pred = mask_pred.sigmoid()
            
        numerator = 2 * torch.mm(mask_pred, gt_masks.t())
        denominator = mask_pred.sum(dim=1).unsqueeze(1) + gt_masks.sum(dim=1).unsqueeze(0)
        
        dice_score = numerator / (denominator + self.eps)
        return (1 - dice_score) * self.weight

class BBoxL1Cost:
    def __init__(self, weight=1.0):
        self.weight = weight
    def __call__(self, bbox_pred, gt_bboxes):
        bbox_cost = torch.cdist(bbox_pred, gt_bboxes, p=1)
        return bbox_cost * self.weight

class IoUCost:
    def __init__(self, iou_mode='giou', weight=1.0):
        self.iou_mode = iou_mode
        self.weight = weight
    def __call__(self, bbox_pred, gt_bboxes):
        if self.iou_mode == 'giou':
            iou = generalized_box_iou(bbox_pred, gt_bboxes)
            iou_cost = -iou
        else:
            iou = box_iou(bbox_pred, gt_bboxes)
            iou_cost = -iou
        return iou_cost * self.weight

class CrossEntropyLossCost:
    def __init__(self, weight=1.0, use_sigmoid=True):
        self.weight = weight
        self.use_sigmoid = use_sigmoid
    
    def __call__(self, cls_pred, gt_labels):
        # Note: In Mask2Former, this is used for mask cost (BCE)
        # cls_pred: (n_query, H, W) -> flatten -> (n_query, K)
        # gt_labels: (n_gt, H, W) -> flatten -> (n_gt, K)
        # If inputs are masks.
        
        cls_pred = cls_pred.flatten(1)
        gt_labels = gt_labels.flatten(1).float()
        
        # BCE = - gt * pred + softplus(pred)
        # cost = - (pred @ gt.T) + softplus(pred).sum(1)
        
        if self.use_sigmoid:
            # cls_pred is logits
            pred_dot_gt = torch.mm(cls_pred, gt_labels.t())
            softplus_pred = F.softplus(cls_pred).sum(1).unsqueeze(1)
            cost = softplus_pred - pred_dot_gt
        else:
            # Assume cls_pred is probabilities? 
            # Not typical for CrossEntropyLossCost in this context.
            # Fallback to standard BCE if needed, but for cost we need matrix.
            # Assuming logits for now as per Mask2Former.
            pred_dot_gt = torch.mm(cls_pred, gt_labels.t())
            softplus_pred = F.softplus(cls_pred).sum(1).unsqueeze(1)
            cost = softplus_pred - pred_dot_gt
            
        return cost * self.weight

COSTS = {
    'ClassificationCost': ClassificationCost,
    'FocalLossCost': FocalLossCost,
    'DiceCost': DiceCost,
    'BBoxL1Cost': BBoxL1Cost,
    'IoUCost': IoUCost,
    'CrossEntropyLossCost': CrossEntropyLossCost
}

def build_cost(cfg):
    if isinstance(cfg, dict):
        cfg = cfg.copy() # Avoid modifying the original dict or default args
        type_ = cfg.pop('type')
        if type_ in COSTS:
            return COSTS[type_](**cfg)
        else:
            raise KeyError(f"Unknown cost type: {type_}")
    return cfg

class HungarianAssigner:
    def __init__(self, cls_cost=dict(type='ClassificationCost'), reg_cost=dict(type='BBoxL1Cost'), iou_cost=dict(type='IoUCost')):
        self.cls_cost = build_cost(cls_cost)
        self.reg_cost = build_cost(reg_cost)
        self.iou_cost = build_cost(iou_cost)

    def assign(self, bbox_pred, cls_pred, gt_bboxes, gt_labels, img_meta, gt_bboxes_ignore=None):
        num_gts, num_bboxes = gt_bboxes.size(0), bbox_pred.size(0)
        assigned_gt_inds = bbox_pred.new_full((num_bboxes, ), 0, dtype=torch.long)
        assigned_labels = bbox_pred.new_full((num_bboxes, ), -1, dtype=torch.long)
        
        if num_gts == 0 or num_bboxes == 0:
            return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)

        cls_cost = self.cls_cost(cls_pred, gt_labels)
        reg_cost = self.reg_cost(bbox_pred, gt_bboxes)
        iou_cost = self.iou_cost(bbox_cxcywh_to_xyxy(bbox_pred), gt_bboxes)
        
        cost = cls_cost + reg_cost + iou_cost
        cost = cost.detach().cpu()
        
        if torch.isnan(cost).any() or torch.isinf(cost).any():
            print("NaN/Inf in cost matrix!")
            print("cls_cost nan:", torch.isnan(cls_cost).any())
            print("reg_cost nan:", torch.isnan(reg_cost).any())
            print("iou_cost nan:", torch.isnan(iou_cost).any())
            print("bbox_pred nan:", torch.isnan(bbox_pred).any())
            print("gt_bboxes nan:", torch.isnan(gt_bboxes).any())
        
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(bbox_pred.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(bbox_pred.device)
        
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_labels[matched_col_inds]
        
        return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)


class MaskHungarianAssigner(HungarianAssigner):
    def __init__(self, cls_cost, mask_cost, dice_cost, **kwargs):
        self.cls_cost = build_cost(cls_cost)
        self.mask_cost = build_cost(mask_cost)
        self.dice_cost = build_cost(dice_cost)
        
    def assign(self, cls_pred, mask_pred, gt_labels, gt_masks, img_meta, gt_bboxes_ignore=None):
        num_gts, num_queries = gt_labels.size(0), cls_pred.size(0)
        
        assigned_gt_inds = cls_pred.new_full((num_queries, ), 0, dtype=torch.long)
        assigned_labels = cls_pred.new_full((num_queries, ), -1, dtype=torch.long)
        
        if num_gts == 0 or num_queries == 0:
             return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)

        # Costs
        cls_cost = self.cls_cost(cls_pred, gt_labels)
        mask_cost = self.mask_cost(mask_pred, gt_masks)
        dice_cost = self.dice_cost(mask_pred, gt_masks)
        
        cost = cls_cost + mask_cost + dice_cost
        cost = cost.detach().cpu()
        
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(cls_pred.device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(cls_pred.device)
        
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_labels[matched_col_inds]
        
        return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels)


class GlobalAveragePooling(nn.Module):
    def __init__(self):
        super(GlobalAveragePooling, self).__init__()

    def forward(self, x):
        if isinstance(x, (tuple, list)):
             return [self.forward_single(xi) for xi in x]
        return self.forward_single(x)
    
    def forward_single(self, x):
        # x: (B, C, H, W) -> (B, C)
        assert x.ndim == 4, f'Input should be 4D tensor, but got {x.ndim}D'
        return x.mean(dim=(2, 3))

class ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias='auto', norm_cfg=None, act_cfg=dict(type='ReLU')):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=(bias if bias != 'auto' else (norm_cfg is None)))
        self.norm = None
        if norm_cfg:
            if norm_cfg['type'] == 'BN':
                self.norm = nn.BatchNorm2d(out_channels)
            elif norm_cfg['type'] == 'GN':
                self.norm = nn.GroupNorm(norm_cfg['num_groups'], out_channels)
            elif norm_cfg['type'] == 'LN':
                self.norm = nn.LayerNorm(out_channels)
        
        self.act = None
        if act_cfg:
            if act_cfg['type'] == 'ReLU':
                self.act = nn.ReLU(inplace=True)
            elif act_cfg['type'] == 'GELU':
                self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x

class MlvlPointGenerator(nn.Module):
    def __init__(self, strides, offset=0.5):
        super(MlvlPointGenerator, self).__init__()
        self.strides = strides
        self.offset = offset

    def single_level_grid_priors(self, featmap_size, level_idx, device='cuda'):
        h, w = featmap_size
        stride = self.strides[level_idx]
        x_range = torch.arange(w, device=device)
        y_range = torch.arange(h, device=device)
        y, x = torch.meshgrid(y_range, x_range, indexing='ij')
        shifts = torch.stack([x, y], dim=-1)
        shifts = shifts.flatten(0, 1)
        return (shifts + self.offset) * stride

def caffe2_xavier_init(module, bias=0):
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)

def get_sine_pos_embed(mask, num_feats=128, temperature=10000, normalize=False, scale=2 * math.pi):
    """Generate sine position embedding for a tensor.
    
    Args:
        mask (Tensor): Mask of shape (B, H, W). False means valid.
        num_feats (int): The number of position features.
        temperature (int): The temperature used for scaling.
        normalize (bool): Whether to normalize the position embedding.
        scale (float): Scale factor for normalization.
        
    Returns:
        Tensor: The position embedding with shape (B, 2*num_feats, H, W).
    """
    assert mask is not None
    not_mask = ~mask
    y_embed = not_mask.cumsum(1, dtype=torch.float32)
    x_embed = not_mask.cumsum(2, dtype=torch.float32)
    
    if normalize:
        eps = 1e-6
        y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
        x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale

    dim_t = torch.arange(num_feats, dtype=torch.float32, device=mask.device)
    dim_t = temperature ** (2 * (dim_t // 2) / num_feats)

    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    
    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    
    pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
    return pos


def normal_init(module, mean=0, std=1, bias=0):
    nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)

