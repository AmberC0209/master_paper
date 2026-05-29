import torch
from mtl.utils.registry import Registry, build_from_cfg

SAMPLERS = Registry('samplers')

def build_sampler(cfg, **kwargs):
    return build_from_cfg(cfg, SAMPLERS, default_args=kwargs)

class SamplingResult:
    def __init__(self, assign_result, bboxes, gt_bboxes, **kwargs):
        self.pos_inds = torch.nonzero(assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        self.neg_inds = torch.nonzero(assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        self.pos_bboxes = bboxes[self.pos_inds]
        self.neg_bboxes = bboxes[self.neg_inds]
        # self.pos_is_gt = gt_bboxes.new_zeros(bboxes.shape[0], dtype=torch.uint8)
        self.num_gts = gt_bboxes.shape[0]
        self.pos_assigned_gt_inds = assign_result.gt_inds[self.pos_inds] - 1
        
        if gt_bboxes.numel() == 0:
            self.pos_gt_bboxes = torch.empty_like(gt_bboxes).view(-1, 4)
        else:
            self.pos_gt_bboxes = gt_bboxes[self.pos_assigned_gt_inds, :]
            
        if assign_result.labels is not None:
             self.pos_gt_labels = assign_result.labels[self.pos_inds]
        else:
             self.pos_gt_labels = None
    
    @property
    def bboxes(self):
        return torch.cat([self.pos_bboxes, self.neg_bboxes])

@SAMPLERS.register_module()
class PseudoSampler:
    def __init__(self, **kwargs):
        pass

    def sample(self, assign_result, bboxes, gt_bboxes, **kwargs):
        return SamplingResult(assign_result, bboxes, gt_bboxes, **kwargs)
