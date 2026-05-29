import torch

class AssignResult:
    def __init__(self, num_gts, gt_inds, max_overlaps=None, labels=None):
        self.num_gts = num_gts
        self.gt_inds = gt_inds
        self.max_overlaps = max_overlaps
        self.labels = labels

    @property
    def num_preds(self):
        return len(self.gt_inds)
