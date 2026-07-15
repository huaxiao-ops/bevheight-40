# BEVHeight 升级指南 (支持 RTX 40 系列显卡)

本文档记录了将 BEVHeight 从原始版本升级到支持 NVIDIA RTX 40 系列显卡的所有变更。

## 升级概览

本次升级主要做了以下改动：

- **CUDA 版本**: 升级到 CUDA 11.8 (支持 RTX 40 系列)
- **PyTorch 版本**: 升级到 2.0.0
- **OpenMMLab 生态**: 升级到 mmcv 2.0.1, mmdet 3.0.0, mmengine
- **Docker 支持**: 新增 Dockerfile
- **添加 open3d>=0.10.0 到 requirements.txt** (无需再用 sed 修改 mmdetection3d)
- **多项 Bug 修复**

---

## 环境依赖升级详情

### 重要说明

本项目的 `requirements.txt` 已添加 `open3d>=0.10.0`，因此在手动安装时不再需要使用 `sed` 修改 mmdetection3d 的 requirements 文件。

- **Dockerfile 中的 `sed` 命令**: 这是用于修改 mmdetection3d 自身的依赖要求，保持不变
- **手动安装**: 直接按 README 步骤操作即可，无需修改文件

### 特定版本安装说明

以下包需要按特定版本安装，以确保兼容性：

```bash
pip install matplotlib==3.5.3 --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install llvmlite==0.31.0 nuscenes-devkit==1.1.9 pandas==1.3.5 scikit-image==0.19.3 torchmetrics==0.6.0 trimesh==3.9.3 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install "Pillow<10.0.0" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 1. requirements.txt 变化

#### 变更前:
```
numba==0.48.0
numpy==1.19.5
nuscenes-devkit
opencv-python-headless
pandas
pytorch-lightning==1.5.10
scikit-image
scipy
setuptools==59.5.0
tensorboardX
```

#### 变更后:
```
numpy==1.19.5
numba==0.48.0
llvmlite==0.31.0
nuscenes-devkit==1.1.9
opencv-python-headless==5.0.0.93
pandas==1.3.5
pytorch-lightning==1.5.10
scikit-image==0.19.3
scipy==1.10.1
setuptools==59.5.0
tensorboard==2.14.0
tensorboardX==2.6.2.2
torchmetrics==0.6.0
pyquaternion==0.9.9
trimesh==3.9.3
matplotlib==3.5.3
Pillow<10.0.0
mmcv==2.0.1
mmdet==3.0.0
mmengine==0.10.7
open3d>=0.10.0
```

### 2. 新增 Dockerfile

使用 `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04` 作为基础镜像，预装 PyTorch 2.0.0+cu118。

---

## 代码变更详情

### 1. dataset/nusc_mv_det_dataset.py

#### 变更:
- 添加 `import mmengine`
- 从 `mmdet3d.core.bbox.structures.lidar_box3d` 改为 `mmdet3d.structures.bbox_3d`
- `mmcv.load()` → `mmengine.load()`

```python
# 新增导入
import mmengine

# 修改导入路径
# from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
from mmdet3d.structures.bbox_3d import LiDARInstance3DBoxes

# 修改加载函数
self.infos = mmengine.load(info_path)  # 原来是 mmcv.load
```

### 2. evaluators/det_evaluators.py

#### 变更:
- 添加 `import mmengine`
- `mmcv.track_iter_progress()` → `mmengine.track_iter_progress()`
- `mmcv.mkdir_or_exist()` → `mmengine.mkdir_or_exist()`
- `mmcv.dump()` → `mmengine.dump()`

```python
import mmengine

# 进度条
for sample_id, det in enumerate(mmengine.track_iter_progress(results)):
    ...

# 创建目录
mmengine.mkdir_or_exist(jsonfile_prefix)

# 保存文件
mmengine.dump(nusc_submissions, res_path)
```

### 3. exps/* 实验配置文件 (共8个文件)

#### 变更:
- 添加 `import mmengine`
- `mmcv.mkdir_or_exist()` → `mmengine.mkdir_or_exist()`
- `configure_optimizers()` 重写
  - `self.model.parameters()` → `self.parameters()`
  - 返回从列表格式改为字典格式
  - 显式设置 `gamma=0.1`, `interval='epoch'`, `frequency=1`

```python
import mmengine

# 修改优化器配置
def configure_optimizers(self):
    lr = self.basic_lr_per_img * self.batch_size_per_device * self.gpus
    optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-7)
    scheduler = MultiStepLR(optimizer, milestones=[19, 23], gamma=0.1)
    return {
        'optimizer': optimizer,
        'lr_scheduler': {
            'scheduler': scheduler,
            'interval': 'epoch',
            'frequency': 1
        }
    }
```

修改的8个文件:
- `exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py`
- `exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_140.py`
- `exps/dair-v2x/bev_height_lss_r101_864_1536_256x256_102.py`
- `exps/dair-v2x/bev_height_lss_r101_864_1536_256x256_140.py`
- `exps/rope3d/bev_height_lss_r50_864_1536_128x128_102.py`
- `exps/rope3d/bev_height_lss_r50_864_1536_128x128_140.py`
- `exps/rope3d/bev_height_lss_r101_864_1536_256x256_102.py`
- `exps/rope3d/bev_height_lss_r101_864_1536_256x256_140.py`

### 4. layers/backbones/lss_fpn.py

#### 变更:
- 导入重构:
  - 添加 `from mmengine.registry import build_from_cfg`
  - 添加 `from mmdet.registry import MODELS`
  - 添加 `from mmdet3d.models.necks import SECONDFPN`
- `build_backbone()` → `build_from_cfg()`
- `build_neck()` → 直接实例化 `SECONDFPN`
- **重要**: 使用字典推导式替代 `pop('type', None)`，避免原地修改配置

```python
# 新增导入
from mmengine.registry import build_from_cfg
from mmdet.registry import MODELS
from mmdet3d.models.necks import SECONDFPN

# backbone 构建
# self.img_backbone = build_backbone(img_backbone_conf)
self.img_backbone = build_from_cfg(img_backbone_conf, MODELS)

# neck 构建（使用字典推导式，避免原地修改）
# self.img_neck = build_neck(img_neck_conf)
# img_neck_conf.pop('type', None)  # 旧方式：原地修改 ❌
neck_kwargs = {k: v for k, v in img_neck_conf.items() if k != 'type'}  # 新方式 ✅
self.img_neck = SECONDFPN(**neck_kwargs)
```

### 5. layers/heads/bev_height_head.py (最大变更文件)

#### 变更:
- 导入重构
- 添加 `get_targets()` 方法
- 添加 `get_bboxes()` 方法
- 添加 `get_task_detections()` 方法
- **关键 Bug 修复**: 添加缺失的导入，替换函数名

```python
# 导入重构
from mmdet3d.models.utils import draw_heatmap_gaussian, gaussian_radius
from mmdet.models.utils import multi_apply
from mmdet.utils import reduce_mean
from mmdet3d.models.necks import SECONDFPN
from mmengine.registry import build_from_cfg
from mmdet3d.models.layers.box3d_nms import circle_nms, nms_bev  # 新增 nms_bev
from mmdet3d.structures import xywhr2xyxyr  # 新增
from mmdet.registry import MODELS

# 新增完整的 get_targets() 方法（约40行）
def get_targets(self, gt_bboxes_3d, gt_labels_3d):
    ...

# 新增完整的 get_bboxes() 方法（约90行）
def get_bboxes(self, preds_dicts, img_metas, img=None, rescale=False):
    ...

# 新增完整的 get_task_detections() 方法（约115行）
def get_task_detections(self, num_class_with_bg, batch_cls_preds,
                        batch_reg_preds, batch_cls_labels, img_metas):
    ...

# 修复: nms_gpu 改为 nms_bev
selected = nms_bev(boxes_for_nms, top_scores, ...)

# 修复: 使用 clone() 避免原地修改标签张量
label_list = []
for j, num_class in enumerate(self.num_classes):
    label_list.append(rets[j][i][k].clone() + flag)  # 使用 clone()
    flag += num_class
labels = torch.cat([l.int() for l in label_list])
```

### 6. models/bev_height.py

#### 变更:
- 添加损失函数导入和注册
```python
from mmdet.models.losses import GaussianFocalLoss
from mmdet.models.losses import L1Loss
from mmengine.registry import MODELS

MODELS.register_module(module=GaussianFocalLoss)
MODELS.register_module(module=L1Loss)
```

### 7. ops/voxel_pooling/src/voxel_pooling_forward.cpp

#### 变更:
- CUDA 兼容性更新
```cpp
// #include <THC/THC.h>
#include <ATen/cuda/CUDAContext.h>  // 新增
#include <ATen/cuda/CUDAEvent.h>    // 新增

// extern THCState *state;
```

### 8. scripts/gen_info_dair.py

#### 变更:
- 添加 `import mmengine`
- 更新数据路径
- `mmcv.load/dump` → `mmengine.load/dump`
- `scripts.vis_utils` → `scripts.data_converter.visual_utils`

```python
import mmengine
from scripts.data_converter.visual_utils import *

infos = mmengine.load("data/single-infrastructure-side/split.json")
dair_root = "data/single-infrastructure-side"

mmengine.dump(train_infos, './data/dair-v2x-i/dair_12hz_infos_train.pkl')
mmengine.dump(val_infos, './data/dair-v2x-i/dair_12hz_infos_val.pkl')
```

### 9. scripts/gen_info_rope3d.py

#### 变更:
- 添加 `import mmengine`
- `mmcv.dump` → `mmengine.dump`

```python
import mmengine
mmengine.dump(train_infos, './data/rope3d/rope3d_12hz_infos_hom_train.pkl')
mmengine.dump(val_infos, './data/rope3d/rope3d_12hz_infos_hom_val.pkl')
```

---

## 删除的文件

- `data/rope3d` (符号链接)
- `data/rope3d-kitti` (符号链接)

---

## 新增文件

- `Dockerfile` - Docker 镜像构建文件
- `.dockerignore` - Docker 构建忽略规则

---

## 关键 Bug 修复

### Bug 1: nms_gpu 和 xywhr2xyxyr 未定义
**问题**: `get_task_detections()` 函数调用了 `nms_gpu()` 和 `xywhr2xyxyr()`，但未导入。

**修复**:
```python
from mmdet3d.models.layers.box3d_nms import circle_nms, nms_bev
from mmdet3d.structures import xywhr2xyxyr
# 使用 nms_bev 替换 nms_gpu
selected = nms_bev(boxes_for_nms, top_scores, ...)
```

### Bug 2: 配置字典原地 pop
**问题**: `img_neck_conf.pop('type', None)` 和 `bev_neck_conf.pop('type', None)` 原地修改传入的配置字典，会污染模块级默认配置。

**修复**:
```python
# 使用字典推导式，避免原地修改
neck_kwargs = {k: v for k, v in img_neck_conf.items() if k != 'type'}
self.img_neck = SECONDFPN(**neck_kwargs)
```

### Bug 3: 标签张量原地修改
**问题**: `rets[j][i][k] += flag` 原地修改标签张量，可能影响下游代码。

**修复**:
```python
# 使用 clone() 避免修改原始数据
label_list.append(rets[j][i][k].clone() + flag)
```

---

## 升级参考

本次升级参考了以下资源：
- CSDN 博客: https://blog.csdn.net/blaw_cc/article/details/145096228
- OpenMMLab 官方文档

---

## 兼容性说明

- ✅ RTX 40 系列显卡 (Ada Lovelace 架构)
- ✅ CUDA 11.8
- ✅ PyTorch 2.0.0
- ✅ mmcv 2.0.1
- ✅ mmdet 3.0.0
- ✅ mmdetection3d 1.2.0
