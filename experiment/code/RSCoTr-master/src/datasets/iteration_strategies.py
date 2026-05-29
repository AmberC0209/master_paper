import numpy as np
from torch.utils.data import Sampler, ConcatDataset
import math

class BatchSampler(Sampler):
    """
    Base class for iteration strategies (BatchSamplers).
    """
    def __init__(self, dataset, batch_size, drop_last=False, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        
        self.dataset_boundaries = [0]
        if isinstance(dataset, ConcatDataset):
            self.cumulative_sizes = dataset.cumulative_sizes
            self.dataset_boundaries.extend(self.cumulative_sizes)
        else:
            self.cumulative_sizes = [len(dataset)]
            self.dataset_boundaries.append(len(dataset))
            
        self.num_tasks = len(self.dataset_boundaries) - 1

    def _get_task_indices(self):
        """Returns a list of indices for each task."""
        all_indices = []
        for i in range(self.num_tasks):
            start_idx = self.dataset_boundaries[i]
            end_idx = self.dataset_boundaries[i+1]
            indices = np.arange(start_idx, end_idx)
            if self.shuffle:
                np.random.shuffle(indices)
            all_indices.append(indices)
        return all_indices

    def _make_batches(self, indices):
        """Creates batches from indices."""
        batches = []
        num_samples = len(indices)
        for idx in range(0, num_samples, self.batch_size):
            batch = indices[idx : idx + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                batches.append(batch.tolist())
        return batches

    def __iter__(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

class RandomIterationStrategy(BatchSampler):
    """
    Mixes batches from all tasks randomly.
    Equivalent to the original TaskAwareBatchSampler.
    """
    def __iter__(self):
        task_indices = self._get_task_indices()
        all_batches = []
        
        for indices in task_indices:
            batches = self._make_batches(indices)
            all_batches.extend(batches)
            
        if self.shuffle:
            np.random.shuffle(all_batches)
            
        for batch in all_batches:
            yield batch

    def __len__(self):
        count = 0
        for i in range(self.num_tasks):
            start_idx = self.dataset_boundaries[i]
            end_idx = self.dataset_boundaries[i+1]
            num_samples = end_idx - start_idx
            if self.drop_last:
                count += num_samples // self.batch_size
            else:
                count += (num_samples + self.batch_size - 1) // self.batch_size
        return count

class RoundRobinIterationStrategy(BatchSampler):
    """
    Cycles through tasks: Batch(Task1), Batch(Task2), ..., Batch(Task1), ...
    Stops when the smallest dataset is exhausted (or largest, depending on implementation).
    Here we implement: continue until all datasets are exhausted, skipping finished ones.
    """
    def __iter__(self):
        task_indices = self._get_task_indices()
        task_batches = [self._make_batches(indices) for indices in task_indices]
        
        # We want to iterate round robin
        # We can use a while loop
        
        # Make iterators
        task_iters = [iter(batches) for batches in task_batches]
        active_tasks = list(range(self.num_tasks))
        
        while active_tasks:
            # For each active task, yield one batch
            # If a task runs out, remove it from active_tasks
            
            # We iterate over a copy to modify the list safely
            for task_id in list(active_tasks):
                try:
                    batch = next(task_iters[task_id])
                    yield batch
                except StopIteration:
                    active_tasks.remove(task_id)

    def __len__(self):
        # Same as Random since we yield all batches eventually
        count = 0
        for i in range(self.num_tasks):
            start_idx = self.dataset_boundaries[i]
            end_idx = self.dataset_boundaries[i+1]
            num_samples = end_idx - start_idx
            if self.drop_last:
                count += num_samples // self.batch_size
            else:
                count += (num_samples + self.batch_size - 1) // self.batch_size
        return count

def build_iteration_strategy(cfg, dataset, batch_size, drop_last=False, shuffle=True):
    strategy_type = cfg.get('type', 'Random')
    
    if strategy_type == 'Random':
        return RandomIterationStrategy(dataset, batch_size, drop_last, shuffle)
    elif strategy_type == 'RoundRobin':
        return RoundRobinIterationStrategy(dataset, batch_size, drop_last, shuffle)
    else:
        raise ValueError(f"Unknown iteration strategy: {strategy_type}")
