from typing import Optional, Callable, List, Dict, Sequence
from torch.utils.data import DataLoader
from .hook import Hook
from mtl.utils.misc import is_seq_of

class KeyIndicator:
    def __init__(self, **kwargs):
        self.key_indicator = dict(**kwargs)

    def __getitem__(self, item):
        return self.key_indicator.__getitem__(item)

    def __repr__(self):
        keys = list(self.key_indicator.keys())
        keys = [key.replace('.', '_') for key in keys]
        return '_'.join(keys)

    def __len__(self):
        return len(self.key_indicator)

    def items(self):
        return self.key_indicator.items()

from mtl.engine.test import single_gpu_test

class MultiDatasetsEvalHook(Hook):
    def __init__(self,
                 dataloaders: Dict[str, DataLoader],
                 start: Optional[int] = None,
                 interval: int = 1,
                 by_epoch: bool = True,
                 save_best: Optional[str] = None,
                 test_fn: Optional[Callable] = None,
                 greater_keys: Optional[List[str]] = None,
                 less_keys: Optional[List[str]] = None,
                 out_dir: Optional[str] = None,
                 file_client_args: Optional[dict] = None,
                 **eval_kwargs):
        if not isinstance(dataloaders, dict):
            raise TypeError(f'dataloaders must be a dict of pytorch DataLoader'
                            f', but got {type(dataloaders)}')
        for loader in dataloaders.values():
            if not isinstance(loader, DataLoader):
                raise TypeError(f'dataloader must be a pytorch DataLoader, '
                                f'but got {type(loader)}')

        if interval <= 0:
            raise ValueError(f'interval must be a positive number, '
                             f'but got {interval}')

        assert isinstance(by_epoch, bool), '``by_epoch`` should be a boolean'

        if start is not None and start < 0:
            raise ValueError(f'The evaluation start epoch {start} is smaller '
                             f'than 0')

        self.dataloaders = dataloaders
        self.interval = interval
        self.start = start
        self.by_epoch = by_epoch

        assert isinstance(save_best, (str, list, dict)) or save_best is None, \
            '""save_best"" should be a str, or list, or dict, or None ' \
            f'rather than {type(save_best)}'
        if isinstance(save_best, str):
            save_best = {save_best: 1}
        if isinstance(save_best, list):
            save_best = {key: 1 for key in save_best}
        self.save_best = save_best

        self.eval_kwargs = eval_kwargs
        self.initial_flag = True
        
        self.test_fn = test_fn if test_fn is not None else single_gpu_test

        self.greater_keys = greater_keys
        self.less_keys = less_keys

    def after_epoch(self, runner):
        if not self.by_epoch or not self.every_n_epochs(runner, self.interval):
            return
            
        runner.logger.info("Starting evaluation...")
        for name, loader in self.dataloaders.items():
            runner.logger.info(f"Evaluating {name}...")
            results = self.test_fn(runner.model, loader, show=False)
            
            # Evaluate results
            if hasattr(loader.dataset, 'evaluate'):
                eval_res = loader.dataset.evaluate(results, **self.eval_kwargs)
                for name, val in eval_res.items():
                    runner.logger.info(f"{name}: {val}")
            else:
                runner.logger.warning(f"Dataset {name} does not support evaluation.")

    def every_n_epochs(self, runner, n):
        return (runner.epoch + 1) % n == 0 if n > 0 else False