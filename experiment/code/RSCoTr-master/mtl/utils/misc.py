import os
import random
import numpy as np
import torch
import collections.abc

def mkdir_or_exist(dir_name, mode=0o777):
    if dir_name == '':
        return
    dir_name = os.path.expanduser(dir_name)
    os.makedirs(dir_name, mode=mode, exist_ok=True)

def set_random_seed(seed, deterministic=False):
    """Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
        CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
        to True and `torch.backends.cudnn.benchmark` to False.
        Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_device():
    """Returns an available device, cpu, cuda or mps."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    # elif torch.backends.mps.is_available():
    #     return torch.device('mps') # MPS might have some compatibility issues with some ops
    else:
        return torch.device('cpu')

def is_seq_of(seq, expected_type, seq_type=None):
    """Check whether it is a sequence of some type.

    Args:
        seq (Sequence): The sequence to be checked.
        expected_type (type): Expected type of sequence items.
        seq_type (type, optional): Expected sequence type.

    Returns:
        bool: Whether the sequence is valid.
    """
    if seq_type is None:
        exp_seq_type = collections.abc.Sequence
    else:
        assert isinstance(seq_type, type)
        exp_seq_type = seq_type
    if not isinstance(seq, exp_seq_type):
        return False
    for item in seq:
        if not isinstance(item, expected_type):
            return False
    return True

def inverse_sigmoid(x, eps=1e-5):
    """Inverse function of sigmoid.
    Args:
        x (Tensor): The tensor to do the
            inverse.
        eps (float): EPS avoid numerical
            overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse
            function of sigmoid, has same
            shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)

def multi_apply(func, *args, **kwargs):
    """Apply function to a list of arguments.
    
    Note:
        This function applies the ``func`` to multiple sources and
        it returns the results in the same type as the input sources
        (tuple or list).
    """
    from functools import partial
    pfunc = partial(func, **kwargs) if kwargs else func
    map_results = map(pfunc, *args)
    return tuple(map(list, zip(*map_results)))

def dump(obj, file, file_format=None, **kwargs):
    """Dump object to file.
    Args:
        obj (any): Object to be dumped.
        file (str): File path.
        file_format (str, optional): File format. If not specified, it will be
            inferred from the file extension. Supported formats: 'json', 'pkl',
            'pickle'.
    """
    if file_format is None:
        if file.endswith('.json'):
            file_format = 'json'
        elif file.endswith(('.pkl', '.pickle')):
            file_format = 'pickle'
        else:
            raise ValueError(f'Unsupported file format: {file}')

    with open(file, 'wb' if file_format == 'pickle' else 'w') as f:
        if file_format == 'json':
            json.dump(obj, f, **kwargs)
        elif file_format == 'pickle':
            pickle.dump(obj, f, **kwargs)

def load(file, file_format=None, **kwargs):
    """Load object from file.
    Args:
        file (str): File path.
        file_format (str, optional): File format. If not specified, it will be
            inferred from the file extension. Supported formats: 'json', 'pkl',
            'pickle'.
    Returns:
        any: Loaded object.
    """
    if file_format is None:
        if file.endswith('.json'):
            file_format = 'json'
        elif file.endswith(('.pkl', '.pickle')):
            file_format = 'pickle'
        else:
            raise ValueError(f'Unsupported file format: {file}')

    with open(file, 'rb' if file_format == 'pickle' else 'r') as f:
        if file_format == 'json':
            return json.load(f, **kwargs)
        elif file_format == 'pickle':
            return pickle.load(f, **kwargs)
