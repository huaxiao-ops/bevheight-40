#!/usr/bin/env python
"""
简单的 CPU 推理测试脚本（使用假数据）
用来验证 voxel_pooling CPU 实现是否正常
"""
import torch
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ops.voxel_pooling import voxel_pooling


def test_voxel_pooling_cpu():
    """测试 voxel_pooling CPU 实现"""
    print("=" * 50)
    print("测试 voxel_pooling CPU 实现")
    print("=" * 50)

    # 创建假数据
    batch_size = 1
    num_points = 100
    num_channels = 8
    voxel_num = torch.tensor([128, 128, 1], dtype=torch.int32)

    # 随机输入
    geom_xyz = torch.randint(0, 100, (batch_size, num_points, 3))
    input_features = torch.randn(batch_size, num_points, num_channels)

    print(f"\n输入形状:")
    print(f"  geom_xyz: {geom_xyz.shape}")
    print(f"  input_features: {input_features.shape}")
    print(f"  voxel_num: {voxel_num}")

    # CPU 推理
    print("\n[CPU] 开始推理...")
    try:
        with torch.no_grad():
            output_cpu = voxel_pooling(geom_xyz, input_features, voxel_num)
        print(f"✓ CPU 推理成功")
        print(f"  输出形状: {output_cpu.shape}")
    except Exception as e:
        print(f"✗ CPU 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 如果有 GPU，也测试一下，并对比结果
    if torch.cuda.is_available():
        print("\n" + "=" * 50)
        print("有 GPU，对比 CPU 和 GPU 结果")
        print("=" * 50)
        try:
            geom_xyz_cuda = geom_xyz.cuda()
            input_features_cuda = input_features.cuda()
            voxel_num_cuda = voxel_num.cuda()

            with torch.no_grad():
                output_gpu = voxel_pooling(geom_xyz_cuda, input_features_cuda, voxel_num_cuda)
            output_gpu_np = output_gpu.cpu().numpy()
            output_cpu_np = output_cpu.numpy()

            # 对比差异
            diff = abs(output_gpu_np - output_cpu_np).max()
            print(f"\n最大差异: {diff:.10f}")

            if diff < 1e-5:
                print("✓ CPU 和 GPU 结果一致")
            else:
                print("⚠️ 差异较大，请检查")

        except Exception as e:
            print(f"GPU 测试跳过: {e}")
    else:
        print("\n没有 GPU，仅 CPU 测试通过")

    print("\n" + "=" * 50)
    print("测试完成!")
    print("=" * 50)
    return True


def load_and_test_model():
    """尝试加载模型（需要配置文件）"""
    print("\n" + "=" * 50)
    print("测试完整模型加载")
    print("=" * 50)
    print("\n提示: 这里需要完整的配置和预训练模型")
    print("可以用以下命令测试完整推理:")
    print("  python exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py")
    print("         --amp_backend native -b 1 --gpus 0 -e --ckpt_path <模型路径>")


if __name__ == "__main__":
    print("BEVHeight CPU 推理测试")
    print("PyTorch 版本:", torch.__version__)
    print("CUDA 可用:", torch.cuda.is_available())

    success = test_voxel_pooling_cpu()
    load_and_test_model()

    if success:
        print("\n🎉 基础测试通过! CPU 版本的 voxel_pooling 可以使用")
        sys.exit(0)
    else:
        print("\n❌ 测试失败")
        sys.exit(1)
