import os
import os.path as osp
import glob
import torch

def find_latest_checkpoint(work_dir):
    """Find the latest checkpoint in work_dir."""
    if not osp.exists(work_dir):
        return None
        
    checkpoints = glob.glob(osp.join(work_dir, '*.pth'))
    if len(checkpoints) == 0:
        return None
        
    latest_checkpoint = max(checkpoints, key=os.path.getctime)
    return latest_checkpoint

def load_checkpoint(model, filename, map_location=None, strict=False, logger=None):
    """Load checkpoint from a file or URI."""
    if logger:
        logger.info(f'Loading checkpoint from {filename}...')
    
    checkpoint = torch.load(filename, map_location=map_location)
    
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # strip prefix of state_dict if needed (e.g. if saved with DataParallel)
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    
    # load state_dict
    model.load_state_dict(state_dict, strict=strict)
    
    return checkpoint
