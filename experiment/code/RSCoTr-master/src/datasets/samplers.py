import torch
import numpy as np
from torch.utils.data import Sampler, ConcatDataset

class TaskAwareBatchSampler(Sampler):
    """
    Sampler that yields batches where all samples in a batch belong to the same task.
    This is achieved by grouping indices based on the underlying datasets in a ConcatDataset.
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
            # Single dataset
            self.cumulative_sizes = [len(dataset)]
            self.dataset_boundaries.append(len(dataset))
            
    def __iter__(self):
        batch_lists = []
        
        # Iterate over each sub-dataset (task)
        for i in range(len(self.dataset_boundaries) - 1):
            start_idx = self.dataset_boundaries[i]
            end_idx = self.dataset_boundaries[i+1]
            
            # Get indices for this task
            indices = np.arange(start_idx, end_idx)
            
            # Shuffle indices within the task
            if self.shuffle:
                np.random.shuffle(indices)
                
            # Create batches for this task
            # Using array_split or manual slicing
            num_samples = len(indices)
            
            # Logic similar to BatchSampler
            for idx in range(0, num_samples, self.batch_size):
                batch = indices[idx : idx + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batch_lists.append(batch.tolist())
                    
        # Shuffle the order of batches so tasks are mixed during training
        if self.shuffle:
            np.random.shuffle(batch_lists)
            
        for batch in batch_lists:
            yield batch

    def __len__(self):
        num_batches = 0
        for i in range(len(self.dataset_boundaries) - 1):
            start_idx = self.dataset_boundaries[i]
            end_idx = self.dataset_boundaries[i+1]
            num_samples = end_idx - start_idx
            
            if self.drop_last:
                num_batches += num_samples // self.batch_size
            else:
                num_batches += (num_samples + self.batch_size - 1) // self.batch_size
        return num_batches
