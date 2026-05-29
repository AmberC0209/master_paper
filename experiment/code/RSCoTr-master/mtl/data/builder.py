from mtl.utils.registry import Registry, build_from_cfg
from torch.utils.data import DataLoader
from mtl.data.utils import collate

DATASETS = Registry('datasets')
PIPELINES = Registry('pipelines')

def build_dataset(cfg, default_args=None):
    return build_from_cfg(cfg, DATASETS, default_args)

def build_dataloader(dataset, samples_per_gpu, workers_per_gpu, num_gpus=1, dist=True, shuffle=True, seed=None, **kwargs):
    batch_size = samples_per_gpu
    num_workers = workers_per_gpu
    
    sampler = None
    if dist:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False 
        
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=lambda x: collate(x, samples_per_gpu=samples_per_gpu),
        **kwargs
    )
