import os
import os.path as osp
import time
import torch
from collections import OrderedDict

class Runner:
    def __init__(self, model, optimizer, work_dir, logger, meta=None, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.work_dir = work_dir
        self.logger = logger
        self.meta = meta
        self.scheduler = scheduler
        self.epoch = 0
        self.iter = 0
        self.timestamp = None
        self.hooks = []
        
    def register_hook(self, hook, priority='NORMAL'):
        # Simplified hook registration
        self.hooks.append(hook)
        
    def register_training_hooks(self, lr_config, optimizer_config, checkpoint_config, log_config, momentum_config=None, custom_hooks_config=None):
        # Placeholder for registering standard hooks
        pass
        
    def resume(self, checkpoint):
        self.load_checkpoint(checkpoint)
        
    def load_checkpoint(self, filename):
        self.logger.info(f'Loading checkpoint from {filename}...')
        checkpoint = torch.load(filename, map_location='cpu')
        
        if 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
            
        if 'optimizer' in checkpoint and self.optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            
        if 'epoch' in checkpoint:
            self.epoch = checkpoint['epoch']

    def run(self, data_loaders, workflow):
        # Assuming workflow is [('train', 1)]
        mode, epochs = workflow[0]
        self.train(data_loaders[0], self.max_epochs)

    def train(self, data_loader, max_epochs, **kwargs):
        self.model.train()
        self.max_epochs = max_epochs
        
        for epoch in range(self.epoch, max_epochs):
            self.epoch = epoch
            
            # Set epoch for sampler if distributed
            if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
                data_loader.sampler.set_epoch(epoch)
            
            for i, data_batch in enumerate(data_loader):
                self.iter += 1
                loss, log_vars = self.run_iter(data_batch, train_mode=True)
                
                if i % 50 == 0: 
                    log_str = f'Epoch [{epoch+1}/{max_epochs}][{i}/{len(data_loader)}] '
                    for name, val in log_vars.items():
                        log_str += f'{name}: {val:.4f}, '
                    
                    # Log learning rate
                    current_lr = self.optimizer.param_groups[0]['lr']
                    log_str += f'lr: {current_lr:.6f}'
                    self.logger.info(log_str)
            
            if self.scheduler is not None:
                self.scheduler.step()

            self.save_checkpoint(epoch)

    def run_iter(self, data_batch, train_mode=True):
        if train_mode:
            self.optimizer.zero_grad()
            
            # Handle data device placement
            if torch.cuda.is_available():
                data_batch = self.to_cuda(data_batch)
                
            outputs = self.model(**data_batch)
            
            # Assuming outputs is a dict of losses
            loss, log_vars = self.parse_losses(outputs)
            
            loss.backward()
            self.optimizer.step()
            
            return loss, log_vars
        else:
            with torch.no_grad():
                if torch.cuda.is_available():
                    data_batch = self.to_cuda(data_batch)
                outputs = self.model(**data_batch)
                return outputs

    def to_cuda(self, data):
        if isinstance(data, torch.Tensor):
            return data.cuda()
        elif isinstance(data, dict):
            return {k: self.to_cuda(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self.to_cuda(v) for v in data]
        return data

    def parse_losses(self, losses):
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items() if 'loss' in _key)
        
        log_vars['loss'] = loss
        for name, value in log_vars.items():
             log_vars[name] = value.item()
             
        return loss, log_vars

    def save_checkpoint(self, epoch):
        filename = osp.join(self.work_dir, f'epoch_{epoch+1}.pth')
        checkpoint = {
            'meta': self.meta,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epoch': epoch + 1
        }
        torch.save(checkpoint, filename)
        self.logger.info(f'Saved checkpoint to {filename}')
