import os
import os.path as osp
from mtl.data.builder import DATASETS
from .base import BaseDataset

@DATASETS.register_module()
class PotsdamDataset(BaseDataset):
    def __init__(self, pipeline, data_root=None, img_dir='', ann_dir='', img_suffix='.png', seg_map_suffix='.png', **kwargs):
        if data_root:
             self.img_dir = osp.join(data_root, img_dir)
             self.ann_dir = osp.join(data_root, ann_dir)
        else:
             self.img_dir = img_dir
             self.ann_dir = ann_dir
             
        self.img_suffix = img_suffix
        self.seg_map_suffix = seg_map_suffix
        super(PotsdamDataset, self).__init__(pipeline, data_root, img_prefix=self.img_dir, **kwargs)

    def load_annotations(self, ann_file):
        # ann_file is not used here, we scan the directory
        data_infos = []
        if not osp.exists(self.img_dir):
             return []
             
        for filename in os.listdir(self.img_dir):
            if filename.endswith(self.img_suffix):
                img_info = dict(filename=filename)
                seg_map = filename.replace(self.img_suffix, self.seg_map_suffix)
                img_info['ann'] = dict(seg_map=seg_map)
                data_infos.append(img_info)
        return data_infos

    def get_ann_info(self, idx):
        return self.data_infos[idx]['ann']

    def prepare_train_img(self, idx):
        results = dict(img_info=self.data_infos[idx], img_prefix=self.img_prefix)
        results['seg_prefix'] = self.ann_dir
        if 'ann' in self.data_infos[idx]:
             results['ann_info'] = self.get_ann_info(idx)
        return self.pipeline(results)

    def prepare_test_img(self, idx):
        results = dict(img_info=self.data_infos[idx], img_prefix=self.img_prefix)
        results['seg_prefix'] = self.ann_dir
        return self.pipeline(results)
