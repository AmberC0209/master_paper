import copy
import torch.nn as nn
import torch.optim as optim
from mtl.utils.registry import Registry, build_from_cfg

OPTIMIZERS = Registry('optimizers')

# Register standard optimizers
OPTIMIZERS.register_module(module=optim.SGD, name='SGD')
OPTIMIZERS.register_module(module=optim.Adam, name='Adam')
OPTIMIZERS.register_module(module=optim.AdamW, name='AdamW')

def build_optimizer(model, cfg):
    optimizer_cfg = cfg.copy()
    constructor = optimizer_cfg.pop('constructor', None)
    paramwise_cfg = optimizer_cfg.pop('paramwise_cfg', None)
    
    if paramwise_cfg:
        # Simplified paramwise config support
        params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Simple logic: if 'norm' in name or 'bias' in name, weight_decay = 0
            param_group = {'params': [param]}
            if 'norm' in name or 'bias' in name:
                 param_group['weight_decay'] = 0.0
            params.append(param_group)
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    optimizer_type = optimizer_cfg.pop('type')
    optimizer_cls = OPTIMIZERS.get(optimizer_type)
    if optimizer_cls is None:
        raise KeyError(f'{optimizer_type} is not registered')
        
    return optimizer_cls(params, **optimizer_cfg)
