import torch
import collections.abc
from torch.utils.data.dataloader import default_collate

class DataContainer:
    def __init__(self, data, stack=False, padding_value=0, cpu_only=False, pad_dims=2):
        self.data = data
        self.stack = stack
        self.padding_value = padding_value
        self.cpu_only = cpu_only
        self.pad_dims = pad_dims
        
    def __repr__(self):
        return f'{self.__class__.__name__}({self.data})'

def collate(batch, samples_per_gpu=1):
    if not isinstance(batch, collections.abc.Sequence):
        raise TypeError(f'{batch.dtype} is not supported.')
    
    if isinstance(batch[0], DataContainer):
        if batch[0].stack:
            return default_collate([b.data for b in batch])
        else:
            return [b.data for b in batch]
    elif isinstance(batch[0], collections.abc.Sequence):
        transposed = zip(*batch)
        return [collate(samples, samples_per_gpu) for samples in transposed]
    elif isinstance(batch[0], collections.abc.Mapping):
        return {
            key: collate([d[key] for d in batch], samples_per_gpu)
            for key in batch[0]
        }
    else:
        return default_collate(batch)
