from typing import Dict
from copy import deepcopy

from mtl.utils.config import Config
from mtl.data.builder import build_dataset, build_dataloader
import mtl.data.iteration_strategies as strategies
from mtl.data.multi_data_loader import MultiDataLoader
from mtl.data.prepare_loader_args import prepare_dataloader_args

strategies_map = {
    'constant': strategies.ConstantIterationStrategy,
    'round_robin': strategies.RoundRobinIterationStrategy,
    'random': strategies.RandomIterationStrategy,
    'size_proportional': strategies.SizeProportionalIterationStrategy,
    'repeated_sequence': strategies.RepeatedSequenceIterationStrategy,
    'weighted_random': strategies.WeightedRandomIterationStrategy
}


def load_data_cfg(cfg):
    data_cfg = cfg.data
    for ds in list(data_cfg.keys()):
        if not isinstance(data_cfg[ds], dict): continue
        _cfg = data_cfg[ds].copy()
        if 'config' not in _cfg: continue
        
        path = _cfg.pop('config')
        task = _cfg.pop('task')
        
        config = Config.fromfile(path)
        config.update(_cfg)
        
        data_cfg[ds] = dict(task=task, config=config)


def build_datasets(data_cfg, split='train'):
    assert split in ('train', 'val', 'test')
    datasets = dict()
    for ds in data_cfg.keys():
        if ds in ['samples_per_gpu', 'workers_per_gpu']: continue
        
        _cfg = data_cfg[ds]
        task = _cfg['task']
        dataset_cfg = _cfg['config'].data.get(split)
        
        datasets[ds] = build_dataset(dataset_cfg)
        datasets[ds].task = task
    return datasets


def build_dataloaders(cfg, distributed, datasets, train=True):
    trainval = 'train' if train else 'val'
    data_loaders = dict()
    data_cfg = cfg.data
    
    for ds in datasets.keys():
        _cfg = data_cfg[ds]
        task = _cfg['task']
        
        loader_args = prepare_dataloader_args[trainval][task](
            distributed, _cfg['config'].data,
            seed=cfg.get('seed', None),
            num_gpus=len(cfg.get('gpu_ids', [0]))
        )
        
        # Ensure batch_size is present
        if 'batch_size' in loader_args and 'samples_per_gpu' not in loader_args:
             loader_args['samples_per_gpu'] = loader_args.pop('batch_size')
        if 'num_workers' in loader_args and 'workers_per_gpu' not in loader_args:
             loader_args['workers_per_gpu'] = loader_args.pop('num_workers')
             
        data_loaders[ds] = build_dataloader(
            datasets[ds],
            **loader_args
        )
    return data_loaders


def build_iteration_strategy(cfg, data_loaders: Dict):
    _cfg = cfg.copy()
    if 'strategy' in _cfg:
        strategy_type = _cfg.strategy.pop('type')
        strategy_kwargs = _cfg.strategy
    else:
        strategy_type = 'round_robin'
        strategy_kwargs = dict()
    IterationStrategy = strategies_map[strategy_type]
    iteration_strategy = IterationStrategy(data_loaders, **strategy_kwargs)
    print(f"{'#'*30}\nIteration Strategy has been prepared.")
    return iteration_strategy


def build_multidataloader(cfg, distributed, datasets):
    # build train loaders
    train_loaders = build_dataloaders(cfg, distributed, datasets)

    # build iteration strategy
    iteration_strategy = build_iteration_strategy(cfg, train_loaders)

    # build multidataloader
    multi_dataloader = MultiDataLoader(train_loaders, iteration_strategy)
    return multi_dataloader
