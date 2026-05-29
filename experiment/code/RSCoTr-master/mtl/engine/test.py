import os
import os.path as osp
import pickle
import shutil
import tempfile
import time
import torch
import torch.distributed as dist
from mtl.utils.dist import get_dist_info, collect_results_cpu, collect_results_gpu

def single_gpu_test(model,
                    data_loader,
                    show=False,
                    out_dir=None,
                    show_score_thr=0.3):
    model.eval()
    results = []
    dataset = data_loader.dataset
    prog_bar = None # Simplified: No progress bar for now or use tqdm if allowed, but keep it minimal

    for i, data in enumerate(data_loader):
        with torch.no_grad():
            # Handle data placement to GPU if model is on GPU
            if next(model.parameters()).is_cuda:
                 # DataContainer collation might return Tensors or Lists
                 # We need to move tensors to GPU
                 # Assuming simple structure for now or that DataContainer handles it? 
                 # Actually DataContainer doesn't handle to_cuda automatically in collate, 
                 # but usually the Scatter/Gather or MMDataParallel does it.
                 # Since we replaced MMDataParallel with simple model, we need to handle it.
                 # BUT, for single_gpu_test, if we don't use DataParallel, we need to move data.
                 # Let's assume a helper function to move data.
                 data = scatter_to_device(data, next(model.parameters()).device)

            result = model(return_loss=False, rescale=True, **data)

        batch_size = len(result)
        if show or out_dir:
            # Placeholder for visualization
            pass
            
        results.extend(result)

        # Log progress
        if i % 50 == 0:
            print(f'Test: [{i}/{len(data_loader)}]')

    return results

def multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False):
    """Test model with multiple gpus.

    This method tests model with multiple gpus and collects the results
    under two different modes: gpu and cpu modes. By default, gpu mode will
    be used to avoid copying results from gpu to cpu.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        tmpdir (str): Path of temporary directory in which to save results
            part when cpu_collect is used.
        gpu_collect (bool): Option to use either gpu or cpu to collect results.

    Returns:
        list: The prediction results.
    """
    model.eval()
    results = []
    dataset = data_loader.dataset
    rank, world_size = get_dist_info()
    
    for i, data in enumerate(data_loader):
        with torch.no_grad():
             # In DistributedDataParallel, the Scatter is handled if we pass the right input.
             # But we usually just pass the batch. DDP handles splitting? No, DDP handles gradients sync.
             # The Dataloader with DistributedSampler handles splitting data.
             # We still need to move data to device.
             if next(model.parameters()).is_cuda:
                  data = scatter_to_device(data, next(model.parameters()).device)

             result = model(return_loss=False, rescale=True, **data)
        
        results.extend(result)

        if rank == 0:
             if i % 50 == 0:
                print(f'Test: [{i}/{len(data_loader)}]')

    # collect results from all ranks
    if gpu_collect:
        results = collect_results_gpu(results, len(dataset))
    else:
        results = collect_results_cpu(results, len(dataset), tmpdir)
    return results

def scatter_to_device(data, device):
    """Move data to device recursively."""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (list, tuple)):
        return type(data)(scatter_to_device(x, device) for x in data)
    elif isinstance(data, dict):
        return {k: scatter_to_device(v, device) for k, v in data.items()}
    # Handle DataContainer if it leaks here, but usually collate unwraps it or returns list/dict
    # If DataContainer is still present (e.g. inside a list), we might need to handle it.
    # Our collate returns list/dict/tensor.
    return data
