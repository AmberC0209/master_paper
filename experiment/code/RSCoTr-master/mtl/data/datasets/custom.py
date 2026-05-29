import os
import os.path as osp
from mtl.data.builder import DATASETS
from .base import BaseDataset

@DATASETS.register_module()
class CustomDataset(BaseDataset):
    def __init__(self, pipeline, data_root=None, data_prefix='', **kwargs):
        self.data_prefix = data_prefix
        if data_root and not osp.isabs(data_prefix):
             self.data_prefix = osp.join(data_root, data_prefix)
             
        super(CustomDataset, self).__init__(pipeline, data_root, img_prefix=self.data_prefix, **kwargs)

    def load_annotations(self, ann_file):
        # Scan subdirectories
        data_infos = []
        if not self.img_prefix or not osp.exists(self.img_prefix):
             return []
        
        # Check if subdirectories exist
        classes = [d for d in os.listdir(self.img_prefix) if osp.isdir(osp.join(self.img_prefix, d))]
        classes.sort()
        self.classes = classes
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        
        for cls_name in classes:
             cls_dir = osp.join(self.img_prefix, cls_name)
             for filename in os.listdir(cls_dir):
                  if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                       data_infos.append(dict(
                           filename=osp.join(cls_name, filename),
                           gt_label=self.class_to_idx[cls_name]
                       ))
        return data_infos

    def get_ann_info(self, idx):
         return dict(gt_label=self.data_infos[idx]['gt_label'])
