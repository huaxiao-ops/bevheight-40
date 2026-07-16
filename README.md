<p align="center">

  <h1 align="center">BEVHeight (纯 CPU 推理版本)</h1>

  <p align="center">
    <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
  </p>
</p>

## 简介

这是 BEVHeight 的纯 CPU 推理版本，专为无 GPU 环境设计，支持可视化检测结果。

原始项目: https://github.com/ADLab-AutoDrive/BEVHeight

## 环境准备

```bash
# 1. 创建虚拟环境
conda create -n bevheight python=3.8 -y
conda activate bevheight

# 2. 安装 PyTorch CPU 版本
pip install torch==2.0.0+cpu torchvision==0.15.0+cpu torchaudio==2.0.0+cpu -f https://download.pytorch.org/whl/torch_stable.html

# 3. 安装 mmcv mmdet mmengine
pip install mmcv==2.0.1 mmdet==3.0.0 mmengine==0.10.7 -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 安装其他依赖
pip install llvmlite==0.31.0 numba==0.48.0 nuscenes-devkit==1.1.11 pandas==1.3.5 scikit-image==0.19.3 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install pytorch-lightning==1.5.10 torchmetrics==0.6.0 pillow==9.5.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy==1.19.5 -i https://pypi.tuna.tsinghua.edu.cn/simple --force-reinstall
```

## 数据准备

```bash
# 创建数据软连接
ln -sf /path/to/your/data/rsm_20260611_29 data/rsm_29
ln -sf /path/to/your/checkpoint/last.ckpt data/checkpoints/last.ckpt
```

## 快速开始

### 1. 可视化测试 (推荐先试)

```bash
python test.py \
    --num_samples 3 \
    --out_dir outputs/test_vis
```

会在输出目录生成：
- `XXXXXX_image.jpg`: 图像上叠加的检测结果
- `XXXXXX_bev.jpg`: BEV视图的检测结果

### 2. 完整推理与评估

```bash
python tools/evaluate_rsm29_map_recall.py \
    --split train \
    --score_thr 0.15 \
    --use_center_nms \
    --center_nms_dist car=2.0 truck=2.5 bus=3.0 bicycle=1.0 pedestrian=0.8 \
    --out_dir outputs/eval
```

## 目录结构

```
BEVHeight/
├── data/
│   ├── rsm_29 -> /path/to/data
│   └── checkpoints/
│       └── last.ckpt
├── tools/
│   ├── evaluate_rsm29_map_recall.py
│   └── visualize_rsm29_predictions.py
├── exps/
│   └── custom/
├── layers/
├── models/
├── dataset/
└── test.py (新增的推理可视化脚本)
```

## Citation

```
@inproceedings{yang2023bevheight,
  title={BEVHeight: A Robust Framework for Vision-based Roadside 3D Object Detection},
  author={Yang, Lei and Yu, Kaicheng and Tang, Tao and Li, Jun and Yuan, Kun and Wang, Li and Zhang, Xinyu and Chen, Peng},
  booktitle={CVPR},
  year={2023}
}
```
