import cv2
import numpy as np
from mtl.data.builder import PIPELINES

@PIPELINES.register_module()
class Resize:
    def __init__(self, img_scale=None, multiscale_mode='range', ratio_range=None, keep_ratio=True):
        self.img_scale = img_scale
        self.multiscale_mode = multiscale_mode
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio

    def __call__(self, results):
        img = results['img']
        h, w = img.shape[:2]
        
        # Calculate new size
        if self.keep_ratio:
             # Logic to calculate size maintaining aspect ratio
             # simplified for now
             if self.img_scale is None:
                  new_w, new_h = w, h
             elif isinstance(self.img_scale, tuple):
                 max_long_edge = max(self.img_scale)
                 max_short_edge = min(self.img_scale)
                 scale_factor = min(max_long_edge / max(h, w), max_short_edge / min(h, w))
                 new_w = int(w * scale_factor + 0.5)
                 new_h = int(h * scale_factor + 0.5)
             else:
                 new_w, new_h = w, h # Fallback
        else:
             new_w, new_h = self.img_scale
             
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        results['img'] = img
        results['img_shape'] = img.shape
        results['pad_shape'] = img.shape # Updated by Pad
        results['scale_factor'] = np.array([new_w / w, new_h / h, new_w / w, new_h / h], dtype=np.float32)
        results['keep_ratio'] = self.keep_ratio
        
        if 'gt_bboxes' in results:
             bboxes = results['gt_bboxes']
             bboxes[:, 0::2] *= results['scale_factor'][0]
             bboxes[:, 1::2] *= results['scale_factor'][1]
             results['gt_bboxes'] = bboxes
             
        if 'gt_semantic_seg' in results:
             results['gt_semantic_seg'] = cv2.resize(results['gt_semantic_seg'], (new_w, new_h), interpolation=cv2.INTER_NEAREST)
             
        return results

@PIPELINES.register_module()
class RandomFlip:
    def __init__(self, flip_ratio=None, prob=0.5, direction='horizontal'):
        self.prob = prob if flip_ratio is None else flip_ratio
        self.direction = direction

    def __call__(self, results):
        if np.random.rand() < self.prob:
             img = results['img']
             if self.direction == 'horizontal':
                  img = cv2.flip(img, 1)
                  if 'gt_bboxes' in results:
                       w = results['img_shape'][1]
                       bboxes = results['gt_bboxes']
                       bboxes[:, [0, 2]] = w - bboxes[:, [2, 0]]
                       results['gt_bboxes'] = bboxes
                  if 'gt_semantic_seg' in results:
                       results['gt_semantic_seg'] = cv2.flip(results['gt_semantic_seg'], 1)
             else:
                  img = cv2.flip(img, 0)
                  if 'gt_bboxes' in results:
                       h = results['img_shape'][0]
                       bboxes = results['gt_bboxes']
                       bboxes[:, [1, 3]] = h - bboxes[:, [3, 1]]
                       results['gt_bboxes'] = bboxes
                  if 'gt_semantic_seg' in results:
                       results['gt_semantic_seg'] = cv2.flip(results['gt_semantic_seg'], 0)
             
             results['img'] = img
             results['flip'] = True
             results['flip_direction'] = self.direction
        else:
             results['flip'] = False
             results['flip_direction'] = None
        return results

@PIPELINES.register_module()
class Normalize:
    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def __call__(self, results):
        img = results['img'].astype(np.float32)
        if self.to_rgb:
             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = (img - self.mean) / self.std
        results['img'] = img
        results['img_norm_cfg'] = dict(mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

@PIPELINES.register_module()
class Pad:
    def __init__(self, size=None, size_divisor=None, pad_val=0, seg_pad_val=255):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        self.seg_pad_val = seg_pad_val

    def __call__(self, results):
        img = results['img']
        h, w = img.shape[:2]
        
        if self.size_divisor is not None:
             pad_h = int(np.ceil(h / self.size_divisor)) * self.size_divisor
             pad_w = int(np.ceil(w / self.size_divisor)) * self.size_divisor
        elif self.size is not None:
             pad_w, pad_h = self.size
        else:
             pad_h, pad_w = h, w
             
        if pad_h < h or pad_w < w:
             pad_h = max(pad_h, h)
             pad_w = max(pad_w, w)
             
        # Pad image
        if len(img.shape) == 3:
             img_padded = cv2.copyMakeBorder(img, 0, pad_h - h, 0, pad_w - w, cv2.BORDER_CONSTANT, value=self.pad_val)
        else:
             img_padded = cv2.copyMakeBorder(img, 0, pad_h - h, 0, pad_w - w, cv2.BORDER_CONSTANT, value=self.pad_val)
             
        results['img'] = img_padded
        results['pad_shape'] = img_padded.shape
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor
        
        if 'gt_semantic_seg' in results:
             results['gt_semantic_seg'] = cv2.copyMakeBorder(results['gt_semantic_seg'], 0, pad_h - h, 0, pad_w - w, cv2.BORDER_CONSTANT, value=self.seg_pad_val)
             
        return results

@PIPELINES.register_module()
class RandomCrop:
    def __init__(self, crop_size, cat_max_ratio=1.0, ignore_index=255):
        self.crop_size = crop_size
        self.cat_max_ratio = cat_max_ratio
        self.ignore_index = ignore_index

    def __call__(self, results):
        img = results['img']
        h, w = img.shape[:2]
        crop_h, crop_w = self.crop_size
        
        # Simple random crop implementation
        if h < crop_h or w < crop_w:
            # Pad if needed, but for now assuming images are larger or handled by Pad
            pass
            
        h_off = np.random.randint(0, h - crop_h + 1)
        w_off = np.random.randint(0, w - crop_w + 1)
        
        img = img[h_off:h_off+crop_h, w_off:w_off+crop_w, ...]
        results['img'] = img
        results['img_shape'] = img.shape
        
        if 'gt_semantic_seg' in results:
             results['gt_semantic_seg'] = results['gt_semantic_seg'][h_off:h_off+crop_h, w_off:w_off+crop_w]
             
        return results

@PIPELINES.register_module()
class PhotoMetricDistortion:
    def __init__(self, brightness_delta=32, contrast_range=(0.5, 1.5), saturation_range=(0.5, 1.5), hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        img = results['img']
        # Simple implementation
        if np.random.randint(2):
            delta = np.random.uniform(-self.brightness_delta, self.brightness_delta)
            img = np.clip(img + delta, 0, 255)
        
        mode = np.random.randint(2)
        if mode == 1:
            if np.random.randint(2):
                 alpha = np.random.uniform(*self.contrast_range)
                 img = np.clip(img * alpha, 0, 255)
                 
        img = img.astype(np.uint8)
        results['img'] = img
        return results

@PIPELINES.register_module()
class RandomResizedCrop:
    def __init__(self, size, scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.), backend='cv2', interpolation='linear'):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size
        self.scale = scale
        self.ratio = ratio
        
    def __call__(self, results):
        img = results['img']
        h, w = img.shape[:2]
        area = h * w
        
        for _ in range(10):
            target_area = np.random.uniform(*self.scale) * area
            log_ratio = (np.log(self.ratio[0]), np.log(self.ratio[1]))
            aspect_ratio = np.exp(np.random.uniform(*log_ratio))
            
            w_crop = int(round(np.sqrt(target_area * aspect_ratio)))
            h_crop = int(round(np.sqrt(target_area / aspect_ratio)))
            
            if np.random.random() < 0.5:
                w_crop, h_crop = h_crop, w_crop
                
            if w_crop <= w and h_crop <= h:
                i = np.random.randint(0, h - h_crop + 1)
                j = np.random.randint(0, w - w_crop + 1)
                
                img = img[i:i+h_crop, j:j+w_crop, ...]
                img = cv2.resize(img, self.size)
                results['img'] = img
                results['img_shape'] = img.shape
                return results
                
        # Fallback
        in_ratio = float(w) / float(h)
        if in_ratio < min(self.ratio):
            w_crop = w
            h_crop = int(round(w / min(self.ratio)))
        elif in_ratio > max(self.ratio):
            h_crop = h
            w_crop = int(round(h * max(self.ratio)))
        else:
            w_crop, h_crop = w, h
            
        i = (h - h_crop) // 2
        j = (w - w_crop) // 2
        img = img[i:i+h_crop, j:j+w_crop, ...]
        img = cv2.resize(img, self.size)
        results['img'] = img
        results['img_shape'] = img.shape
        return results

@PIPELINES.register_module()
class RandomErasing:
    def __init__(self, erase_prob=0.5, min_area_ratio=0.02, max_area_ratio=0.4, aspect_range=(0.3, 3.3), mode='const', fill_color=(0, 0, 0), fill_std=None):
        self.erase_prob = erase_prob
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.aspect_range = aspect_range
        self.mode = mode
        self.fill_color = fill_color
        
    def __call__(self, results):
        if np.random.rand() > self.erase_prob:
            return results
            
        img = results['img']
        h, w = img.shape[:2]
        area = h * w
        
        for _ in range(10):
            target_area = np.random.uniform(self.min_area_ratio, self.max_area_ratio) * area
            aspect_ratio = np.random.uniform(*self.aspect_range)
            
            h_erase = int(round(np.sqrt(target_area * aspect_ratio)))
            w_erase = int(round(np.sqrt(target_area / aspect_ratio)))
            
            if w_erase < w and h_erase < h:
                i = np.random.randint(0, h - h_erase + 1)
                j = np.random.randint(0, w - w_erase + 1)
                
                if self.mode == 'const':
                     img[i:i+h_erase, j:j+w_erase, :] = self.fill_color
                else:
                     img[i:i+h_erase, j:j+w_erase, :] = np.random.rand(h_erase, w_erase, 3) * 255
                     
                results['img'] = img
                return results
        return results

@PIPELINES.register_module()
class RandAugment:
    def __init__(self, policies, num_policies, total_level, magnitude_level, magnitude_std, hparams):
        # Placeholder for complex RandAugment
        # In a real scenario, this would implement the full policy list
        pass
        
    def __call__(self, results):
        # Placeholder
        return results

