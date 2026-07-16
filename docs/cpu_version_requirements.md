# BEVHeight CPU 版本适配需求书（仅推理）

## 1. 项目概述

### 1.1 项目目标
将现有的 GPU 版本 BEVHeight 适配到 CPU 环境，**仅实现推理功能**，使其能够在没有 GPU 的服务器或个人电脑上正常运行，实现：
- ✅ 推理/评估
- ✅ 数据预处理
- ❌ 训练（不需要）

### 1.2 项目背景
当前 BEVHeight 版本基于：
- PyTorch 2.0.0 + CUDA 11.8
- OpenMMLab 2.x (mmcv 2.0.1, mmdet 3.0.0, mmengine)
- 自定义 CUDA 算子（voxel_pooling）
- 硬编码的 `.cuda()` 调用

### 1.3 适用场景
- 开发测试环境（无 GPU 机器）
- 演示部署（无需 GPU）
- 教学/学习场景
- 资源受限环境

---

## 2. 需求分析

### 2.1 功能需求

| 编号 | 功能 | 优先级 | 说明 |
|------|------|--------|------|
| F1 | CPU 环境检测与自动切换 | P0 | 自动检测是否有 GPU，无 GPU 时自动使用 CPU |
| F2 | voxel_pooling CPU 实现（仅 forward） | P0 | 原 CUDA 算子需要 CPU 版本实现（无需 backward） |
| F3 | 设备无关的代码重构 | P0 | 移除硬编码的 `.cuda()`，使用 `.to(device)` |
| F4 | CPU 版本 Docker 镜像 | P1 | 提供 CPU-only 的 Dockerfile |
| F5 | CPU 性能优化 | P2 | 优化推理速度（OpenMP、MKL 等） |
| F6 | CPU 预训练模型加载 | P0 | 支持将 GPU 训练的模型加载到 CPU |

### 2.2 非功能需求

| 编号 | 需求 | 优先级 | 指标 |
|------|------|--------|------|
| N1 | 正确性保证 | P0 | CPU 版本输出与 GPU 版本误差小于 1% |
| N2 | 推理速度 | P1 | 单张图片推理时间 < 5s（i7 处理器） |
| N3 | 内存占用 | P1 | 峰值内存 < 16GB |
| N4 | 兼容性 | P0 | 兼容 PyTorch CPU 版本 |

---

## 3. 技术方案（仅推理）

### 3.1 voxel_pooling CPU 实现方案（仅 forward）

**注意**：因为只需要推理，所以不需要 backward 实现！

#### 方案 A：使用 PyTorch 原生操作重写（推荐 ⭐）
- **优点**：无需编译，实现简单，可直接调用
- **实现思路**：使用 scatter_ 操作替代自定义 CUDA 算子
- **不需要**：backward 相关代码
- **参考代码**：
```python
# 伪代码（仅 forward）
def voxel_pooling_cpu(geom_xyz, input_features, voxel_num):
    batch_size = input_features.shape[0]
    num_points = input_features.shape[1]
    num_channels = input_features.shape[2]
    
    output = torch.zeros(batch_size, voxel_num[1], voxel_num[0], num_channels, 
                        device=input_features.device)
    
    # scatter_ 或循环操作（更简单）
    # ...
```

#### 方案 B：纯 Python 循环实现（快速原型）
- **优点**：最简单，完全不需要编译
- **缺点**：性能较慢，但可作为起点

#### 方案 C：使用 numba JIT 编译
- **优点**：性能较好，跨平台
- **缺点**：需要安装 numba

**推荐采用方案 A + 方案 B 混合**：先用简单循环快速跑通，有必要再优化。

### 3.2 设备管理重构

#### 统一设备管理接口

当前问题：
```python
# 硬编码的 GPU 调用（训练时使用）
sweep_imgs = sweep_imgs.cuda()
gt_boxes = [gt_box.cuda() for gt_box in gt_boxes]
```

重构为（推理模式）：
```python
# 方案：统一使用 torch.device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sweep_imgs = sweep_imgs.to(device)
gt_boxes = [gt_box.to(device) for gt_box in gt_boxes]
```

**简化**：推理模式下不需要 gt_boxes，可以进一步简化。

### 3.3 构建系统修改

因为只需要推理，可以简化：
- 不需要编译 CUDA 扩展（推理时用 PyTorch 实现替代）
- `setup.py` 可选择性编译

---

## 4. 详细实现计划（简化版）

### 4.1 阶段一：设备抽象层（预计 0.5-1 天）

#### 任务清单
- [ ] 创建 `utils/device.py` 统一设备管理
- [ ] 重构 `exps/` 下的评估相关代码
  - 将 `.cuda()` 替换为 `.to(device)`
  - 添加 `device = torch.device(...)` 初始化
- [ ] 重构 `layers/backbones/lss_fpn.py` 中的硬编码 `.cuda()`
- [ ] 更新 `tools/` 下的工具文件

#### 关键修改文件
```
exps/dair-v2x/*.py (仅修改评估部分)
exps/rope3d/*.py (仅修改评估部分)
layers/backbones/lss_fpn.py:480
tools/evaluate_rsm29_map_recall.py
tools/visualize_rsm29_predictions.py
```

### 4.2 阶段二：voxel_pooling CPU 实现（预计 1-2 天）

#### 任务清单
- [ ] 分析当前 CUDA 实现逻辑（仅 forward）
- [ ] 用 PyTorch 原生操作重写 voxel_pooling（仅 forward）
- [ ] 添加版本检测，GPU 时用 CUDA，CPU 时用 PyTorch 实现
- [ ] 不需要 backward 实现
- [ ] 编写简单测试对比 GPU 和 CPU 输出一致性

#### 修改文件
```
ops/voxel_pooling/voxel_pooling.py
```

### 4.3 阶段三：推理入口简化（预计 0.5 天）

#### 任务清单
- [ ] 创建专门的推理脚本 `tools/inference.py`
- [ ] 简化流程，移除训练相关代码
- [ ] 支持单张图片/文件夹批量推理

#### 新增文件
```
tools/inference.py
```

### 4.4 阶段四：测试与验证（预计 1 天）

#### 任务清单
- [ ] 端到端推理测试（CPU）
- [ ] 与 GPU 版本的数值一致性验证
- [ ] 内存测试
- [ ] 性能测试

### 4.5 阶段五：文档（预计 0.5 天）

#### 任务清单
- [ ] 更新 `README.md` 添加 CPU 安装说明
- [ ] 编写 CPU 版本推理教程
- [ ] 记录已知限制

---

## 简化说明

### 不需要修改的内容
- ❌ 训练相关代码（可以保留原样，但不测试）
- ❌ voxel_pooling backward 实现
- ❌ 优化器相关代码
- ❌ 数据增强（推理时不需要）

### 核心修改点
1. `ops/voxel_pooling/voxel_pooling.py` - 添加 CPU forward 实现
2. `exps/**/*.py` - 评估模式的设备抽象
3. `layers/backbones/lss_fpn.py:480` - 移除硬编码 cuda()

---

## 5. 文件清单

### 5.1 需修改的核心文件

| 文件路径 | 修改内容 |
|---------|---------|
| `ops/voxel_pooling/voxel_pooling.py` | 添加 CPU 实现，动态调度 |
| `ops/voxel_pooling/src/voxel_pooling_forward.cpp` | 可选：添加 CPU C++ 实现 |
| `layers/backbones/lss_fpn.py` | 移除硬编码的 `.cuda()` |
| `layers/heads/bev_height_head.py` | 检查是否有 GPU 硬编码 |
| `models/bev_height.py` | 检查是否有 GPU 硬编码 |
| `exps/**/*.py` | 所有实验文件设备抽象 |
| `setup.py` | 支持 CPU-only 构建 |

### 5.2 需新增的文件

| 文件路径 | 用途 |
|---------|------|
| `utils/device.py` | 统一设备管理工具 |
| `requirements-cpu.txt` | CPU 版本依赖 |
| `Dockerfile.cpu` | CPU 版本 Docker 镜像 |
| `docs/cpu_installation.md` | CPU 安装指南 |
| `tests/test_cpu_consistency.py` | GPU/CPU 一致性测试 |

---

## 6. 风险评估与应对

| 风险 | 影响 | 概率 | 应对措施 |
|------|------|------|---------|
| voxel_pooling CPU 实现速度过慢 | 推理无法使用 | 中 | 优化实现，或提供 numba 加速方案 |
| GPU/CPU 数值不一致 | 结果不可信 | 高 | 添加单元测试，误差控制在 1% 以内 |
| mmcv 不支持 CPU-only | 无法运行 | 低 | 使用 mmcv-lite 或检查兼容性 |
| 内存占用过大 | 无法运行 | 中 | 提供减小 batch size 的配置 |

---

## 7. 验收标准

### 7.1 功能验收
- [ ] CPU 环境下可成功启动
- [ ] 数据预处理流程正常
- [ ] 推理流程正常完成
- [ ] 评估流程正常完成

### 7.2 性能验收
- [ ] 单帧推理 < 5 秒（i7-12700）
- [ ] 内存占用 < 16GB
- [ ] 输出与 GPU 版本误差 < 1%

### 7.3 兼容性验收
- [ ] 支持 PyTorch CPU 版本
- [ ] 支持在没有 NVIDIA 驱动的机器上运行
- [ ] Docker CPU 镜像可正常构建和运行

---

## 8. 后续优化方向（可选）

1. **ONNX 导出**：导出模型到 ONNX，使用 ONNX Runtime 推理
2. **OpenVINO 支持**：Intel 硬件加速
3. **量化推理**：INT8 量化加速
4. **多进程并行**：数据并行提升吞吐量

---

## 简化执行路线（最小改动）

### 核心思路
只要能加载 GPU 模型到 CPU，并且 voxel_pooling 能在 CPU 上跑，推理就能工作。

### 最简方案
```python
# 推理流程
1. model = torch.load(ckpt_path, map_location='cpu')  # 直接加载到 CPU
2. 修改 voxel_pooling 支持 CPU 前向
3. 修改几处硬编码的 .cuda()
4. Done!
```

### 优先任务
1. voxel_pooling CPU 前向实现（必须）
2. voxel_num.cuda() → voxel_num.to(device)（必须）
3. 推理时的 tensor 设备处理（必须）
4. 其他可延后

---

## 附录 A：GPU 相关代码位置参考

### A.1 硬编码 .cuda() 位置

| 文件 | 行数 | 内容 |
|------|------|------|
| `exps/dair-v2x/*.py` | ~224-245 | 多处 .cuda() 调用 |
| `exps/rope3d/*.py` | ~224-245 | 多处 .cuda() 调用 |
| `exps/custom/*.py` | ~83-86 | 多处 .cuda() 调用 |
| `layers/backbones/lss_fpn.py` | 480 | `self.voxel_num.cuda()` |

### A.2 CUDA 扩展位置

- `ops/voxel_pooling/src/voxel_pooling_forward_cuda.cu` - CUDA 核函数
- `ops/voxel_pooling/src/voxel_pooling_forward.cpp` - C++ 包装

---

## 附录 B：推荐的 PyTorch CPU 优化

1. 使用 MKL-DNN
   ```bash
   conda install mkl mkl-include
   ```

2. 设置环境变量
   ```bash
   export OMP_NUM_THREADS=8
   export MKL_NUM_THREADS=8
   ```

3. 使用 torch.backends.mkldnn
   ```python
   torch.backends.mkldnn.enabled = True
   ```
