import os
import sys
import torch
import subprocess

def collect_env():
    env_info = {}
    env_info['sys.platform'] = sys.platform
    env_info['Python'] = sys.version.replace('\n', '')
    env_info['CUDA available'] = torch.cuda.is_available()
    if torch.cuda.is_available():
        env_info['CUDA_HOME'] = os.environ.get('CUDA_HOME')
        env_info['NVCC'] = subprocess.check_output('nvcc -V', shell=True).decode('utf-8').strip().split('\n')[-1]
        env_info['GPU'] = torch.cuda.get_device_name(0)
    
    env_info['PyTorch'] = torch.__version__
    env_info['TorchVision'] = 'unknown'
    try:
        import torchvision
        env_info['TorchVision'] = torchvision.__version__
    except ImportError:
        pass
        
    return env_info

def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def setup_multi_processes(cfg):
    # Simplified version, usually sets opencv num threads etc.
    import cv2
    if 'opencv_num_threads' in cfg:
        cv2.setNumThreads(cfg.opencv_num_threads)
    if 'omp_num_threads' in cfg:
        os.environ['OMP_NUM_THREADS'] = str(cfg.omp_num_threads)
    if 'mkl_num_threads' in cfg:
        os.environ['MKL_NUM_THREADS'] = str(cfg.mkl_num_threads)

def replace_cfg_vals(cfg):
    # Simplified: no-op for now unless we see explicit need
    return cfg

def update_data_root(cfg):
    # Placeholder for update_data_root
    pass
