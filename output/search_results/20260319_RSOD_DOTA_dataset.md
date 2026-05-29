# RSOD & DOTA 数据集相关论文检索结果

检索日期：2026-03-19

---

## 一、RSOD (Remote Sensing Object Detection) 数据集

### [1] Accurate Object Localization in Remote Sensing Images Based on Convolutional Neural Networks

**与 RSOD 的关系：** RSOD 数据集的主要原始出处论文。该论文首次构建并公开了包含 aircraft、oiltank、overpass、playground 四类目标的遥感目标检测数据集，由武汉大学 RSIA-LIESMARS 实验室发布。

**BibTeX：**
```bibtex
@article{Long2017AccurateObject,
  author    = {Long, Yang and Gong, Yiping and Xiao, Zhifeng and Liu, Qing},
  title     = {Accurate Object Localization in Remote Sensing Images Based on Convolutional Neural Networks},
  journal   = {IEEE Transactions on Geoscience and Remote Sensing},
  volume    = {55},
  number    = {5},
  pages     = {2486--2498},
  year      = {2017},
  month     = {May},
  doi       = {10.1109/TGRS.2016.2645610},
  publisher = {IEEE}
}
```

---

### [2] Elliptic Fourier Transformation-Based Histograms of Oriented Gradients for Rotationally Invariant Object Detection in Remote-Sensing Images

**与 RSOD 的关系：** RSOD 数据集的另一篇原始来源论文。该论文中部分遥感目标检测图像（aircraft 等）被用于后续 RSOD 数据集的构建。RSOD GitHub 仓库同时引用了本文与 Long et al. (2017) 作为数据集出处。

**BibTeX：**
```bibtex
@article{Xiao2015EllipticFourier,
  author    = {Xiao, Zhifeng and Liu, Qing and Tang, Gefu and Zhai, Xiaofang},
  title     = {Elliptic Fourier Transformation-Based Histograms of Oriented Gradients for Rotationally Invariant Object Detection in Remote-Sensing Images},
  journal   = {International Journal of Remote Sensing},
  volume    = {36},
  number    = {2},
  pages     = {618--644},
  year      = {2015},
  doi       = {10.1080/01431161.2014.999881},
  publisher = {Taylor \& Francis}
}
```

---

## 二、DOTA (Dataset for Object Detection in Aerial Images) 数据集

### [3] DOTA: A Large-Scale Dataset for Object Detection in Aerial Images

**与 DOTA 的关系：** DOTA v1.0 的原始论文，发表于 CVPR 2018。定义了 15 类目标的航空影像旋转框目标检测基准，包含 2806 张大尺寸航空图像和 188,282 个标注实例。

**BibTeX：**
```bibtex
@inproceedings{Xia2018DOTA,
  author    = {Xia, Gui-Song and Bai, Xiang and Ding, Jian and Zhu, Zhen and Belongie, Serge and Luo, Jiebo and Datcu, Mihai and Pelillo, Marcello and Zhang, Liangpei},
  title     = {{DOTA}: A Large-Scale Dataset for Object Detection in Aerial Images},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {3974--3983},
  year      = {2018},
  doi       = {10.1109/CVPR.2018.00418}
}
```

---

### [4] Object Detection in Aerial Images: A Large-Scale Benchmark and Challenges

**与 DOTA 的关系：** DOTA v1.5/v2.0 的后续论文，发表于 IEEE TPAMI 2022。将数据集扩展至 18 类目标（新增 airport 和 helipad）、11,268 张图像和 1,793,658 个标注实例，并提供了 10 种算法、70+ 配置的全面基线评估。DOTA v1.5 无独立论文，与 v2.0 共同在本文中描述。

**BibTeX：**
```bibtex
@article{Ding2022ObjectDetection,
  author    = {Ding, Jian and Xue, Nan and Xia, Gui-Song and Bai, Xiang and Yang, Wen and Yang, Michael Ying and Belongie, Serge and Luo, Jiebo and Datcu, Mihai and Pelillo, Marcello and Zhang, Liangpei},
  title     = {Object Detection in Aerial Images: A Large-Scale Benchmark and Challenges},
  journal   = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume    = {44},
  number    = {11},
  pages     = {7778--7796},
  year      = {2022},
  doi       = {10.1109/TPAMI.2021.3117983},
  publisher = {IEEE}
}
```

---

## 三、引用 DOTA 的重要综述论文

### [5] Remote Sensing Object Detection Meets Deep Learning: A Meta-review of Challenges and Advances

**与 DOTA 的关系：** 遥感目标检测领域最新综合性元综述，系统梳理了 300+ 篇论文，总结了多尺度检测、旋转目标检测、弱目标检测、微小目标检测和有限监督检测五大挑战，DOTA 作为核心评估基准贯穿全文。发表于 IEEE GRSM（遥感领域顶级综述期刊）。

**BibTeX：**
```bibtex
@article{Zhang2023MetaReview,
  author    = {Zhang, Xiangrong and Zhang, Tianyang and Wang, Guanchun and Zhu, Peng and Tang, Xu and Jia, Xiuping and Jiao, Licheng},
  title     = {Remote Sensing Object Detection Meets Deep Learning: A Meta-review of Challenges and Advances},
  journal   = {IEEE Geoscience and Remote Sensing Magazine},
  volume    = {11},
  number    = {4},
  pages     = {8--44},
  year      = {2023},
  month     = {Dec.},
  doi       = {10.1109/MGRS.2023.3312347},
  publisher = {IEEE}
}
```

---

### [6] Object Detection in Aerial Images Using DOTA Dataset: A Survey

**与 DOTA 的关系：** 专门以 DOTA 数据集为核心的综述论文，系统回顾了 2018-2024 年间约 110 篇基于 DOTA 的研究工作，总结了航空影像目标检测的最新进展与挑战。

**BibTeX：**
```bibtex
@article{Chen2024DOTASurvey,
  author    = {Chen, Ziyi and Wang, Huayou and Wu, Xinyuan and Wang, Jing and Lin, Xinrui and Wang, Cheng and Gao, Kyle and Chapman, Michael and Li, Dilong},
  title     = {Object Detection in Aerial Images Using {DOTA} Dataset: A Survey},
  journal   = {International Journal of Applied Earth Observation and Geoinformation},
  volume    = {134},
  pages     = {104208},
  year      = {2024},
  doi       = {10.1016/j.jag.2024.104208},
  publisher = {Elsevier}
}
```

---

## 汇总表

| 序号 | 标题（简） | 年份 | Venue | 与数据集的关系 |
|------|-----------|------|-------|---------------|
| 1 | Accurate Object Localization in RS Images Based on CNN | 2017 | IEEE TGRS | RSOD 数据集主要原始论文 |
| 2 | Elliptic Fourier-HOG for RS Object Detection | 2015 | Int. J. Remote Sens. | RSOD 数据集另一来源论文 |
| 3 | DOTA: A Large-Scale Dataset for OD in Aerial Images | 2018 | CVPR | DOTA v1.0 原始论文 |
| 4 | OD in Aerial Images: A Large-Scale Benchmark and Challenges | 2022 | IEEE TPAMI | DOTA v1.5/v2.0 论文 |
| 5 | RS Object Detection Meets DL: A Meta-review | 2023 | IEEE GRSM | 遥感目标检测元综述，DOTA 为核心基准 |
| 6 | OD in Aerial Images Using DOTA Dataset: A Survey | 2024 | JAG | 以 DOTA 为核心的专题综述 |
