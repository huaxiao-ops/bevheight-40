# Copyright (c) Megvii Inc. All rights reserved.
import torch


def voxel_pooling_cpu_forward(geom_xyz, input_features, voxel_num):
    """
    CPU 版本的 voxel pooling forward 实现
    Args:
        geom_xyz (Tensor): [B, N, 3], voxel 坐标 (x, y, z)
        input_features (Tensor): [B, N, C], 每个点的特征
        voxel_num (Tensor): [3], voxel 数量 (x, y, z)
    Returns:
        output_features: [B, C, H, W], BEV 特征图
    """
    geom_xyz = geom_xyz.reshape(geom_xyz.shape[0], -1, geom_xyz.shape[-1])
    input_features = input_features.reshape(
        geom_xyz.shape[0], -1, input_features.shape[-1]
    )

    batch_size = input_features.shape[0]
    num_points = input_features.shape[1]
    num_channels = input_features.shape[2]

    output_features = input_features.new_zeros(
        batch_size, voxel_num[1], voxel_num[0], num_channels
    )

    # 逐批次处理（简单实现，推理够用）
    for b in range(batch_size):
        for i in range(num_points):
            x = geom_xyz[b, i, 0].item()
            y = geom_xyz[b, i, 1].item()
            z = geom_xyz[b, i, 2].item()

            if 0 <= x < voxel_num[0] and 0 <= y < voxel_num[1] and 0 <= z < voxel_num[2]:
                output_features[b, y, x] += input_features[b, i]

    return output_features.permute(0, 3, 1, 2)


def voxel_pooling(geom_xyz, input_features, voxel_num):
    """统一的 voxel pooling 入口（CPU 专用）"""
    return voxel_pooling_cpu_forward(geom_xyz, input_features, voxel_num)
