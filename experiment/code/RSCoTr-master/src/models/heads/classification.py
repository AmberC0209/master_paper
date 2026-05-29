import torch
import torch.nn as nn
from ..utils import BaseModule
from .base import ClsHead

class MlvlClsHead(ClsHead):
    def __init__(self,
                 num_classes,
                 in_channels,
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None,
                 **kwargs):
        super(MlvlClsHead, self).__init__(init_cfg=init_cfg, **kwargs)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # If in_channels is list, we assume we need to handle multi-level
        if isinstance(in_channels, list):
             # We might concatenate features from different levels
             # Let's assume concatenation of pooled features.
             self.fc = nn.Linear(sum(in_channels), num_classes)
        else:
             self.fc = nn.Linear(in_channels, num_classes)
             
    def forward(self, x):
        # x is tuple of features
        if isinstance(x, (tuple, list)):
            x_list = []
            for xi in x:
                # Global Average Pooling
                xi = self.gap(xi).view(xi.size(0), -1)
                x_list.append(xi)
            x = torch.cat(x_list, dim=1)
        else:
            x = self.gap(x).view(x.size(0), -1)
            
        cls_score = self.fc(x)
        return cls_score
