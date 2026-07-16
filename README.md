<p align="center">

  <h1 align="center">BEVHeight: A Robust Framework for Vision-based Roadside 3D Object Detection</h1>
  <h3 align="center">纯 CPU 推理版本 (RTX40 系列适配)</h3>
  <p align="center">
    <a href="https://scholar.google.com/citations?user=EUnI2nMAAAAJ&hl=zh-CN"><strong>Lei Yang</strong></a>
    ·
    <a href="https://scholar.google.com.hk/citations?user=Jtmq_m0AAAAJ&hl=zh-CN&oi=sra"><strong>Kaicheng Yu</strong></a>
    ·
    <a href="https://scholar.google.com.hk/citations?user=1ltylFwAAAAJ&hl=zh-CN&oi=sra"><strong>Tao Tang</strong></a>
    ·
    <a href="https://www.tsinghua.edu.cn/"><strong>Jun Li</strong></a>
    ·
    <a href="https://scholar.google.com.hk/citations?user=aMnHLz4AAAAJ&hl=zh-CN&oi=ao"><strong>Kun Yuan</strong></a>
    ·
    <a href="https://scholar.google.com.hk/citations?user=kLTnwAsAAAAJ&hl=zh-CN&oi=sra"><strong>Li Wang</strong></a>
    ·
    <a href="https://scholar.google.com.hk/citations?user=0Q7pN4cAAAAJ&hl=zh-CN&oi=sra"><strong>Xinyu Zhang</strong></a>
    ·
    <a href="https://damo.alibaba.com/labs/intelligent-transportation"><strong>Peng Chen</strong></a>
  </p>


<h2 align="center">CVPR 2023</h2>
  <div align="center">
    <img src="./assets/teaser_intro.jpg" alt="Logo" width="88%">
  </div>

<p align="center">
  <br>
    <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
    <a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a>
     <a href='https://hub.docker.com/repository/docker/yanglei2024/op-bevheight/general'><img src='https://img.shields.io/badge/Docker-9cf.svg?logo=Docker' alt='Docker'></a>
    <br></br>
    <a href="https://arxiv.org/abs/2303.08498">
      <img src='https://img.shields.io/badge/Paper-PDF-green?style=for-the-badge&logo=adobeacrobatreader&logoWidth=20&logoColor=white&labelColor=66cc00&color=94DD15' alt='Paper PDF'>
    </a>
  </p>
</p>

**BEVHeight** is a new vision-based 3D object detector specially designed for roadside scenario. BEVHeight surpasses BEVDepth base-
line by a margin of 4.85% and 4.43% on **DAIR-V2X-I** and **Rope3D** benchmarks under the traditional clean settings, and by **26.88%** on robust settings where external camera parameters changes. We hope our work can shed light on studying more effective feature representation on **roadside perception**.


# News
- [2024/05] BEVHeight is integrated into **NVIDIA [DeepStream-3D](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_3D_MultiModal_Lidar_Camera_V2XFusion.html)** for sensor fusion.
- [2023/03/15] Both arXiv and codebase are released!
- [2023/02/27] BEVHeight got accepted to CVPR 2023!

# Incoming

- [ ] Release the pretrained models
- [ ] Support train and test on a custom dataset

<br>

<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#Getting Started">Getting Started</a>
    </li>
    <li>
      <a href="#Acknowledgment">Acknowledgment</a>
    </li>
    <li>
      <a href="#Citation">Citation</a>
    </li>
  </ol>
</details>

<br/>

# Getting Started

- [Installation](#installation)
- [Docker](#docker)
- [升级指南](docs/upgrade_to_40_series.md)
- [Prepare Dataset](docs/prepare_dataset.md)

# Installation

## Conda 虚拟环境安装

此版本已升级以支持 RTX 40 系列显卡 (CUDA 11.8 + PyTorch 2.0.0)。

### 第一步：创建并激活 Python 3.8 虚拟环境
```bash
conda create -n bevheight python=3.8 -y
conda activate bevheight
```

### 第二步：安装 PyTorch 2.0.0 (CUDA 11.8)
```bash
pip install torch==2.0.0+cu118 torchvision==0.15.0+cu118 torchaudio==2.0.0+cu118 -f https://download.pytorch.org/whl/cu118/torch_stable.html
```

### 第三步：安装 mmcv 和 mmdet
```bash
# 确保 pip <= 24.0（重要！）
pip install "pip<=24.0" -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install mmdet==3.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第四步：安装 mmdetection3d 和 pypcd
```bash
# 下载 mmdetection3d v1.2.0
wget https://github.com/open-mmlab/mmdetection3d/archive/refs/tags/v1.2.0.zip -O mmdetection3d-1.2.0.zip
unzip mmdetection3d-1.2.0.zip
cd mmdetection3d-1.2.0
pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
cd ..

# 下载并安装 pypcd
wget https://github.com/klintan/pypcd/archive/master.zip -O pypcd-master.zip
unzip pypcd-master.zip
cd pypcd-master
python setup.py install
cd ..
```

### 第五步：安装其他依赖（注意版本）
```bash
# 安装特定版本的包
pip install matplotlib==3.5.3 --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install llvmlite==0.31.0 nuscenes-devkit==1.1.9 pandas==1.3.5 scikit-image==0.19.3 torchmetrics==0.6.0 trimesh==3.9.3 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install "Pillow<10.0.0" -i https://pypi.tuna.tsinghua.edu.cn/simple

# 安装 PyTorch Lightning
pip install pytorch-lightning==1.5.10 -i https://pypi.tuna.tsinghua.edu.cn/simple

# 安装剩余依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第六步：安装 BEVHeight
```bash
python setup.py develop
```

# Docker

## Docker 镜像构建

**注意**: GitHub 不推荐上传大的压缩包文件。构建 Docker 镜像时需要以下两个压缩包，请自行下载：

1. `mmdetection3d-1.2.0.zip` - 从 https://github.com/open-mmlab/mmdetection3d/archive/refs/tags/v1.2.0.zip 下载
2. `pypcd-master.zip` - 从 https://github.com/klintan/pypcd/archive/master.zip 下载

将这两个 zip 文件放到项目根目录后，执行：

```bash
docker build -t bevheight:latest .
```

或者，你也可以修改 Dockerfile，让构建过程中自动下载这些压缩包。

## 使用 Docker 镜像

### 启动容器

```bash
docker run --gpus all -it --rm --ipc=host -v /path/to/your/data:/workspace/BEVHeight/data bevheight:latest
```

### 完整工作流示例（双 4090 服务器训练 DAIR 数据集）

```bash
# 1. 启动容器
docker run --gpus all -it --rm --ipc=host -v /mnt/program/workspace/DAIR-V2X-I:/workspace/BEVHeight/data bevheight:latest /bin/bash

# 2. 数据转换：DAIR 转 KITTI 格式
python scripts/data_converter/dair2kitti.py --source-root data/single-infrastructure-side --target-root data/dair-v2x-i-kitti

# 3. 数据可视化（可选）
python scripts/data_converter/visual_tools.py --data_root data/dair-v2x-i-kitti --demo_dir data/demo

# 4. 生成数据信息文件
python scripts/gen_info_dair.py

# 5. 训练（双 4090，batch size 6，20 epoch）
python exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py --amp_backend native -b 6 --gpus 2 --max_epochs 20

# 6. 评估（使用训练好的 checkpoint）
python exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py --amp_backend native -b 6 --gpus 2 -e --ckpt_path ./outputs/bev_height_lss_r50_864_1536_128x128/checkpoints/
```

---

# 使用说明

## 基础命令

### 训练
```bash
# 8 GPU 训练
python [EXP_PATH] --amp_backend native -b 8 --gpus 8

# 2 GPU 训练（双 4090）
python [EXP_PATH] --amp_backend native -b 6 --gpus 2 --max_epochs 20
```

### 评估
```bash
# 8 GPU 评估
python [EXP_PATH] --ckpt_path [CKPT_PATH] -e -b 8 --gpus 8

# 2 GPU 评估
python [EXP_PATH] --amp_backend native -b 6 --gpus 2 -e --ckpt_path ./outputs/[EXP_NAME]/checkpoints/
```

### 常用参数说明
- `--amp_backend native`: 使用 PyTorch 原生 AMP 混合精度训练
- `-b, --batch_size`: 训练的 batch size（注意：这里通常是指总的 batch size）
- `--gpus`: 使用的 GPU 数量
- `--max_epochs`: 最大训练轮数
- `-e, --evaluate`: 评估模式
- `--ckpt_path`: 检查点路径，用于评估或继续训练
# Experimental Results


- DAIR-V2X-I Dataset
<div align=left>
<table>
     <tr align=center>
        <td rowspan="3">Method</td> 
        <td rowspan="3" align=center>Config File</td> 
        <td rowspan="3" align=center>Range</td> 
        <td colspan="3" align=center>Car</td>
        <td colspan="3" align=center>Pedestrain</td>
        <td colspan="3" align=center>Cyclist</td>
        <td rowspan="3" align=center>model pth</td>
    </tr>
    <tr align=center>
        <td colspan="3" align=center>3D@0.5</td>
        <td colspan="3" align=center>3D@0.25</td>
        <td colspan="3" align=center>3D@0.25</td>
    </tr>
    <tr align=center>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
    </tr>
    <tr align=center>
        <td rowspan="4">BEVHeight</td> 
         <td><a href=exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py>R50_102</td>
        <td>[0, 102.4]</td> 
        <td>77.48</td>
        <td>65.46</td>
        <td>65.53</td>
        <td>26.86</td>
        <td>25.53</td>
        <td>25.66</td>
        <td>51.18</td>
        <td>52.43</td>
        <td>53.07</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/6998b0b000aa45a0861e/?dl=1">model</a></td>
    </tr>
    <tr align=center>
        <td><a href=exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_140.py>R50_140</td>
        <td>[0, 140.8]</td> 
        <td>80.80</td>
        <td>75.23</td>
        <td>75.31</td>
        <td>28.13</td>
        <td>26.73</td>
        <td>26.88</td>
        <td>49.63</td>
        <td>52.27</td>
        <td>52.98</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/4fa0578a8c7347ebb353/?dl=1">model</a></td>
    </tr>
    <tr align=center>
        <td><a href=exps/dair-v2x/bev_height_lss_r101_864_1536_256x256_102.py>R101_102</td>
        <td>[0, 102.4]</td> 
        <td>78.06</td>
        <td>65.94</td>
        <td>65.99</td>
        <td>40.45</td>
        <td>38.70</td>
        <td>38.82</td>
        <td>57.61</td>
        <td>59.90</td>
        <td>60.39</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/acd81d6083b742ddbb64/?dl=1">model</a></td>
    </tr>
    <tr align=center>
        <td><a href=exps/dair-v2x/bev_height_lss_r101_864_1536_256x256_140.py>R101_140</td>
        <td>[0, 140.8]</td> 
        <td>81.80</td>
        <td>76.19</td>
        <td>76.26</td>
        <td>38.79</td>
        <td>37.94</td>
        <td>38.26</td>
        <td>58.22</td>
        <td>60.49</td>
        <td>61.03</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/9a0f179055724f5db6a3/?dl=1">model</a></td>
    </tr>
<table>
</div>

- Rope3D Dataset
<td><a href="https://cloud.tsinghua.edu.cn/f/f29279cebcbd4b3c8fb6/?dl=1">hom_train.pkl</a></td> <td><a href="https://cloud.tsinghua.edu.cn/f/3a9f3c7294794456b92d/?dl=1">hom_val.pkl</a></td>

<div align=center>
<table>
     <tr align=center>
        <td rowspan="2">Method</td> 
        <td rowspan="2" align=center>Config File</td> 
        <td rowspan="2" align=center>Range</td> 
        <td colspan="3" align=center>Car | 3D@0.5</td>
        <td colspan="3" align=center>Big Vehicle | 3D@0.5</td>
        <td colspan="3" align=center>Car | 3D@0.7</td>
        <td colspan="3" align=center>Big Vehicle | 3D@0.7</td>
        <td rowspan="2" align=center>model pth</td>
    </tr>
    <tr align=center>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
        <td>Easy</td>
        <td>Mod.</td>
        <td>Hard</td>
    </tr>
    <tr align=center>
        <td rowspan="4">BEVHeight</td> 
         <td><a href=exps/rope3d/bev_height_lss_r50_864_1536_128x128_102.py>R50_102</td>
        <td>[0, 102.4]</td> 
        <td>83.49</td>
        <td>72.46</td>
        <td>70.17</td>
        <td>50.73</td>
        <td>47.81</td>
        <td>47.80</td>
        <td>48.12</td>
        <td>42.45</td>
        <td>42.34</td>
        <td>24.58</td>
        <td>26.25</td>
        <td>26.28</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/fa3e2d07d62a44b7a337/?dl=1">model</a></td>
    </tr>
    <tr align=center>
        <td><a href=exps/rope3d/bev_height_lss_r50_864_1536_128x128_140.py>R50_140</td>
        <td>[0, 140.8]</td> 
        <td>85.46</td>
        <td>79.15</td>
        <td>79.06</td>
        <td>64.38</td>
        <td>65.75</td>
        <td>65.77</td>
        <td>46.39</td>
        <td>42.85</td>
        <td>42.71</td>
        <td>27.21</td>
        <td>33.99</td>
        <td>34.03</td>
        <td><a href="https://cloud.tsinghua.edu.cn/f/343be049d5e74d14a5af/?dl=1">model</a></td>
    </tr>
</table>
</div>

# Acknowledgment
This project is not possible without the following codebases.
* [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth)
* [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X)
* [pypcd](https://github.com/dimatura/pypcd)

# Citation
If you use BEVHeight in your research, please cite our work by using the following BibTeX entry:
```
@inproceedings{yang2023bevheight,
    title={BEVHeight: A Robust Framework for Vision-based Roadside 3D Object Detection},
    author={Yang, Lei and Yu, Kaicheng and Tang, Tao and Li, Jun and Yuan, Kun and Wang, Li and Zhang, Xinyu and Chen, Peng},
    booktitle={IEEE/CVF Conf.~on Computer Vision and Pattern Recognition (CVPR)},
    month = mar,
    year={2023}
}
```
