from mtl.utils.config import Config

def compat_loader_args(cfg):
    # Simplified
    return cfg

def prepare_cls_trainloader_args(distributed, data_cfg, num_gpus, seed):
    loader_cfg = dict(
        num_gpus=num_gpus,
        dist=distributed,
        seed=seed)
    loader_cfg.update({
        k: v
        for k, v in data_cfg.items() if k not in [
            'train', 'val', 'test', 'train_dataloader', 'val_dataloader',
            'test_dataloader'
        ]
    })
    train_loader_cfg = {**loader_cfg, **data_cfg.get('train_dataloader', {})}
    return train_loader_cfg


def prepare_cls_valloader_args(distributed, data_cfg, num_gpus, seed):
    loader_cfg = dict(
        num_gpus=num_gpus,
        dist=distributed,
        seed=seed)
    loader_cfg.update({
        k: v
        for k, v in data_cfg.items() if k not in [
            'train', 'val', 'test', 'train_dataloader', 'val_dataloader',
            'test_dataloader'
        ]
    })
    val_loader_cfg = {
        **loader_cfg,
        'shuffle': False,
        **data_cfg.get('val_dataloader', {}),
    }
    return val_loader_cfg


def prepare_cls_testloader_args(distributed, data_cfg, num_gpus, seed):
    loader_cfg = dict(
        num_gpus=num_gpus,
        dist=distributed)
    loader_cfg.update({
        k: v
        for k, v in data_cfg.items() if k not in [
            'train', 'val', 'test', 'train_dataloader', 'val_dataloader',
            'test_dataloader']})
    test_loader_cfg = {
        **loader_cfg,
        'shuffle': False,
        **data_cfg.get('test_dataloader', {})}
    return test_loader_cfg


def prepare_det_trainloader_args(distributed, data_cfg, num_gpus, seed):
    train_dataloader_default_args = dict(
        samples_per_gpu=2,
        workers_per_gpu=2,
        num_gpus=num_gpus,
        dist=distributed,
        seed=seed,
        persistent_workers=False)
    train_loader_cfg = {
        **train_dataloader_default_args,
        **data_cfg.get('train_dataloader', {})}
    return train_loader_cfg


def prepare_det_valloader_args(distributed, data_cfg, num_gpus, seed):
    val_dataloader_default_args = dict(
        samples_per_gpu=1,
        workers_per_gpu=2,
        num_gpus=num_gpus,
        dist=distributed,
        shuffle=False,
        seed=seed)
    val_loader_cfg = {
        **val_dataloader_default_args,
        **data_cfg.get('val_dataloader', {})}
    return val_loader_cfg

def prepare_det_testloader_args(distributed, data_cfg, num_gpus, seed):
    test_dataloader_default_args = dict(
        samples_per_gpu=1,
        workers_per_gpu=2,
        num_gpus=num_gpus,
        dist=distributed,
        shuffle=False)
    test_loader_cfg = {
        **test_dataloader_default_args,
        **data_cfg.get('test_dataloader', {})}
    return test_loader_cfg

prepare_dataloader_args = dict(
    train=dict(cls=prepare_cls_trainloader_args, det=prepare_det_trainloader_args, seg=prepare_det_trainloader_args),
    val=dict(cls=prepare_cls_valloader_args, det=prepare_det_valloader_args, seg=prepare_det_valloader_args),
    test=dict(cls=prepare_cls_testloader_args, det=prepare_det_testloader_args, seg=prepare_det_testloader_args)
)
