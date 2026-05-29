import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel

def build_dp(model, device='cuda', device_ids=None, **kwargs):
    if device == 'cuda':
        model = model.cuda()
        if device_ids is not None:
             model = DataParallel(model, device_ids=device_ids, **kwargs)
    elif device == 'cpu':
        model = model.cpu()
    return model

def build_ddp(model, device='cuda', device_ids=None, **kwargs):
    if device == 'cuda':
        model = model.cuda()
        if device_ids is not None:
             model = DistributedDataParallel(model, device_ids=device_ids, **kwargs)
    return model
