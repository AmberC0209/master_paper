import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABCMeta, abstractmethod
from ..utils import BaseModule

class BaseDecodeHead(BaseModule, metaclass=ABCMeta):
    def __init__(self,
                 in_channels,
                 channels,
                 *,
                 num_classes,
                 dropout_ratio=0.1,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 in_index=-1,
                 input_transform=None,
                 loss_decode=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     loss_weight=1.0),
                 decoder_params=None,
                 ignore_index=255,
                 sampler=None,
                 align_corners=False,
                 init_cfg=dict(
                     type='Normal', std=0.01, override=dict(name='conv_seg'))):
        super(BaseDecodeHead, self).__init__(init_cfg)
        self._init_inputs(in_channels, in_index, input_transform)
        self.channels = channels
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.in_index = in_index
        
        # Placeholder for build_loss - simplistic implementation
        # self.loss_decode = build_loss(loss_decode)
        # We'll just store the config for now or implement a simple loss builder
        self.loss_decode_cfg = loss_decode
        self.ignore_index = ignore_index
        self.align_corners = align_corners
        
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

    def _init_inputs(self, in_channels, in_index, input_transform):
        self.in_channels = in_channels
        self.in_index = in_index
        self.input_transform = input_transform

    @abstractmethod
    def forward(self, inputs):
        pass

    def forward_train(self, inputs, img_metas, gt_semantic_seg, train_cfg):
        seg_logits = self.forward(inputs)
        losses = self.losses(seg_logits, gt_semantic_seg)
        return losses

    def forward_test(self, inputs, img_metas, test_cfg):
        return self.forward(inputs)

    def losses(self, seg_logit, seg_label):
        loss = dict()
        seg_logit = F.interpolate(
            input=seg_logit,
            size=seg_label.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        
        if self.loss_decode_cfg['type'] == 'CrossEntropyLoss':
            loss['loss_seg'] = F.cross_entropy(
                seg_logit,
                seg_label.squeeze(1).long(),
                ignore_index=self.ignore_index,
                weight=None) * self.loss_decode_cfg.get('loss_weight', 1.0)
        else:
            # Fallback or Todo
            loss['loss_seg'] = torch.tensor(0.0, device=seg_logit.device)
            
        return loss

class ClsHead(BaseModule):
    """Classification head.

    Args:
        loss (dict): Config of classification loss.
        topk (int | tuple): Top-k accuracy.
        init_cfg (dict, optional): The extra init config of layers.
            Defaults to None.
    """

    def __init__(self,
                 loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
                 topk=(1, ),
                 init_cfg=None):
        super(ClsHead, self).__init__(init_cfg=init_cfg)

        self.topk = topk
        self.loss_cfg = loss

    def loss(self, cls_score, gt_label, **kwargs):
        num_samples = len(cls_score)
        losses = dict()
        
        # compute loss
        if self.loss_cfg['type'] == 'CrossEntropyLoss':
             # Handle case where all labels are ignored (-100)
             # This happens in mixed batches where no classification samples are present
             ignore_index = -100
             valid_mask = (gt_label != ignore_index)
             if valid_mask.sum() > 0:
                 loss = F.cross_entropy(cls_score, gt_label, ignore_index=ignore_index) * self.loss_cfg.get('loss_weight', 1.0)
             else:
                 loss = cls_score.sum() * 0.0
        else:
            loss = torch.tensor(0.0, device=cls_score.device)

        losses['loss'] = loss
        
        # compute accuracy
        # Filter valid labels for accuracy
        ignore_index = -100
        valid_mask = (gt_label != ignore_index)
        if valid_mask.sum() > 0:
            acc = self.accuracy(cls_score[valid_mask], gt_label[valid_mask], self.topk)
        else:
            # Return 0.0 for accuracy if no valid samples
            if isinstance(self.topk, int):
                 acc = [torch.tensor(0.0, device=cls_score.device)]
            else:
                 acc = [torch.tensor(0.0, device=cls_score.device) for _ in self.topk]

        if isinstance(self.topk, tuple):
            for i, k in enumerate(self.topk):
                losses[f'accuracy_top-{k}'] = acc[i]
        else:
            losses[f'accuracy_top-{self.topk}'] = acc[0]
            
        return losses

    def forward_train(self, cls_score, gt_label, **kwargs):
        losses = self.loss(cls_score, gt_label, **kwargs)
        return losses

    def simple_test(self, cls_score, softmax=True, post_process=True):
        if softmax:
            pred = F.softmax(cls_score, dim=1) if cls_score is not None else None
        else:
            pred = cls_score

        if post_process:
            return self.post_process(pred)
        else:
            return pred

    def post_process(self, pred):
        on_trace = torch.jit.is_tracing()
        if on_trace:
            return pred
        pred = pred.argmax(dim=1)
        return pred

    def accuracy(self, pred, target, topk=1):
        """Compute accuracy of predictions.

        Args:
            pred (Tensor): The predictions.
            target (Tensor): The targets.
            topk (int | tuple): Top-k accuracy.

        Returns:
            list[float]: The top-k accuracy.
        """
        assert isinstance(topk, (int, tuple))
        if isinstance(topk, int):
            topk = (topk, )
            
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = pred.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
