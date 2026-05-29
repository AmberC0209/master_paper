from torch.utils.data import Dataset
from mtl.data.builder import PIPELINES
from .pipelines import Compose
import os.path as osp

class BaseDataset(Dataset):
    def __init__(self, pipeline, data_root=None, img_prefix='', ann_file=None, test_mode=False, classes=None):
        self.data_root = data_root
        self.img_prefix = img_prefix
        self.ann_file = ann_file
        self.test_mode = test_mode
        self.classes = classes
        
        self.data_infos = self.load_annotations(ann_file)
        
        # processing pipeline
        if pipeline is not None:
             self.pipeline = Compose(pipeline)
        else:
             self.pipeline = None

    def load_annotations(self, ann_file):
        raise NotImplementedError

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_img(idx)
        else:
            return self.prepare_train_img(idx)
            
    def prepare_train_img(self, idx):
        results = dict(img_info=self.data_infos[idx], img_prefix=self.img_prefix)
        if self.ann_file or 'ann' in self.data_infos[idx]:
             results['ann_info'] = self.get_ann_info(idx)
        return self.pipeline(results)

    def prepare_test_img(self, idx):
        results = dict(img_info=self.data_infos[idx], img_prefix=self.img_prefix)
        return self.pipeline(results)
        
    def get_ann_info(self, idx):
        return self.data_infos[idx].get('ann', None)
