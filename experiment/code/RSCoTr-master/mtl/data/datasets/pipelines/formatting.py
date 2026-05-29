import numpy as np
import torch
from mtl.data.builder import PIPELINES
from mtl.data.utils import DataContainer
from mtl.utils.misc import to_tensor

@PIPELINES.register_module()
class DefaultFormatBundle:
    def __init__(self):
        pass

    def __call__(self, results):
        if 'img' in results:
            img = results['img']
            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            img = np.ascontiguousarray(img.transpose(2, 0, 1))
            results['img'] = DataContainer(to_tensor(img), stack=True)
            
        if 'gt_semantic_seg' in results:
            results['gt_semantic_seg'] = np.ascontiguousarray(results['gt_semantic_seg'])
            tensor = to_tensor(results['gt_semantic_seg']).long()
            if tensor.dim() == 2:
                 tensor = tensor.unsqueeze(0)
            results['gt_semantic_seg'] = DataContainer(tensor, stack=True)
                 
        if 'gt_bboxes' in results:
            results['gt_bboxes'] = DataContainer(to_tensor(results['gt_bboxes']))
        if 'gt_labels' in results:
            results['gt_labels'] = DataContainer(to_tensor(results['gt_labels']).long())
            
        return results

@PIPELINES.register_module()
class Collect:
    def __init__(self, keys, meta_keys=('filename', 'ori_filename', 'ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction', 'img_norm_cfg')):
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):
        data = {}
        img_meta = {}
        for key in self.meta_keys:
            if key in results:
                img_meta[key] = results[key]
        data['img_metas'] = DataContainer(img_meta, cpu_only=True)
        
        for key in self.keys:
            data[key] = results[key]
        return data

@PIPELINES.register_module()
class ImageToTensor:
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, results):
        for key in self.keys:
            img = results[key]
            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            img = np.ascontiguousarray(img.transpose(2, 0, 1))
            results[key] = DataContainer(to_tensor(img), stack=True)
        return results
        
@PIPELINES.register_module()
class ToTensor:
    def __init__(self, keys):
        self.keys = keys
        
    def __call__(self, results):
        for key in self.keys:
            results[key] = DataContainer(to_tensor(results[key]), stack=True)
        return results
