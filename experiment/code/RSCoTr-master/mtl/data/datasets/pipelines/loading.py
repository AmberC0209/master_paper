import os.path as osp
import numpy as np
import cv2
from mtl.data.builder import PIPELINES

@PIPELINES.register_module()
class LoadImageFromFile:
    def __init__(self, to_float32=False, color_type='color', channel_order='bgr'):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order

    def __call__(self, results):
        if 'img_prefix' in results and results['img_prefix']:
            filename = osp.join(results['img_prefix'], results['img_info']['filename'])
        else:
            filename = results['img_info']['filename']

        img = cv2.imread(filename)
        if img is None:
             # Try absolute path
             if osp.exists(results['img_info']['filename']):
                 img = cv2.imread(results['img_info']['filename'])
             else:
                 raise FileNotFoundError(f"Image file not found: {filename}")
             
        if self.to_float32:
            img = img.astype(np.float32)

        results['filename'] = filename
        results['ori_filename'] = results['img_info']['filename']
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        return results

@PIPELINES.register_module()
class LoadAnnotations:
    def __init__(self, with_bbox=False, with_label=False, with_mask=False, with_seg=False, poly2mask=True, reduce_zero_label=False):
        self.with_bbox = with_bbox
        self.with_label = with_label
        self.with_mask = with_mask
        self.with_seg = with_seg
        self.poly2mask = poly2mask
        self.reduce_zero_label = reduce_zero_label

    def __call__(self, results):
        if 'ann_info' not in results:
            return results

        if self.with_bbox:
            results['gt_bboxes'] = results['ann_info'].get('bboxes', None)
            results['gt_labels'] = results['ann_info'].get('labels', None)
        
        if self.with_seg:
            # Assumes ann_info has 'seg_map' path
            if 'seg_map' in results['ann_info']:
                 seg_filename = results['ann_info']['seg_map']
                 if 'seg_prefix' in results and results['seg_prefix']:
                      seg_filename = osp.join(results['seg_prefix'], seg_filename)
                 
                 gt_semantic_seg = cv2.imread(seg_filename, cv2.IMREAD_UNCHANGED)
                 if self.reduce_zero_label:
                      # avoid using underflow conversion
                      gt_semantic_seg[gt_semantic_seg == 0] = 255
                      gt_semantic_seg = gt_semantic_seg - 1
                      gt_semantic_seg[gt_semantic_seg == 254] = 255
                 
                 results['gt_semantic_seg'] = gt_semantic_seg
                 results['seg_fields'] = ['gt_semantic_seg']
                 
        return results
