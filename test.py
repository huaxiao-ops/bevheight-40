#!/usr/bin/env python
"""
简单的测试和可视化脚本
运行: python test.py --device cpu
"""

import argparse
import importlib.util
import os
import pickle
import sys

import cv2
import numpy as np
import torch

from dataset.nusc_mv_det_dataset import collate_fn


CLASS_NAMES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

CLASS_COLORS = {
    "car": (60, 220, 60),
    "truck": (60, 170, 255),
    "bus": (0, 215, 255),
    "bicycle": (255, 120, 40),
    "pedestrian": (255, 60, 220),
}


def load_rsm_model(exp_path, ckpt_path, data_root, device):
    spec = importlib.util.spec_from_file_location("bev_height_rsm_29_train", exp_path)
    exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp)
    model = exp.BEVHeightRSM29TrainModel(
        data_root=data_root,
        batch_size_per_device=1,
        pretrained_ckpt="",
        no_imagenet_pretrain=True,
        default_root_dir="./outputs/bev_height_rsm_29_test",
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"Loaded checkpoint: {ckpt_path}")
    model.to(device)
    model.eval()
    return model, exp


def build_dataset(exp, model, data_root, split):
    info_path = os.path.join(data_root, f"lane_infos_{split}.pkl")
    return exp._CUSTOM._BASE.NuscMVDetDataset(
        ida_aug_conf=model.ida_aug_conf,
        classes=model.class_names,
        data_root=data_root,
        info_path=info_path,
        is_train=False,
        img_conf=model.img_conf,
        num_sweeps=model.num_sweeps,
        sweep_idxes=model.sweep_idxes,
        key_idxes=model.key_idxes,
        return_depth=False,
    )


def move_to_device(batch, device):
    imgs, mats, timestamps, img_metas, gt_boxes, gt_labels = batch
    imgs = imgs.to(device)
    mats = {key: value.to(device) for key, value in mats.items()}
    return imgs, mats, timestamps, img_metas, gt_boxes, gt_labels


def decode_predictions(model, imgs, mats, img_metas, score_thr):
    with torch.no_grad():
        preds = model(imgs, mats)
        bbox_list = model.model.get_bboxes(preds, img_metas)
    result = bbox_list[0]
    if isinstance(result, dict):
        result = result.get("pts_bbox", result)
        boxes = result["boxes_3d"].tensor.detach().cpu().numpy()
        scores = result["scores_3d"].detach().cpu().numpy()
        labels = result["labels_3d"].detach().cpu().numpy()
    else:
        boxes = result[0].tensor.detach().cpu().numpy()
        scores = result[1].detach().cpu().numpy()
        labels = result[2].detach().cpu().numpy()
    keep = scores >= score_thr
    return boxes[keep], scores[keep], labels[keep]


def ego_to_image(points_ego, cam_info):
    sensor = cam_info["calibrated_sensor"]
    rot = np.asarray(sensor.get("rotation_matrix"), dtype=np.float32)
    trans = np.asarray(sensor["translation"], dtype=np.float32).reshape(3)
    sensor2ego = np.eye(4, dtype=np.float32)
    sensor2ego[:3, :3] = rot
    sensor2ego[:3, 3] = trans
    ego2sensor = np.linalg.inv(sensor2ego)

    intrinsic = np.asarray(sensor["camera_intrinsic"], dtype=np.float32)
    pts_h = np.concatenate(
        [points_ego[:, :3], np.ones((points_ego.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    pts_cam = (ego2sensor @ pts_h.T).T[:, :3]
    valid = pts_cam[:, 2] > 1e-3
    uv = np.full((points_ego.shape[0], 2), np.nan, dtype=np.float32)
    projected = (intrinsic @ pts_cam[valid].T).T
    uv[valid] = projected[:, :2] / projected[:, 2:3]
    return uv, valid


def draw_image_overlay(image, boxes, scores, labels, gt_boxes, gt_labels, cam_info):
    if len(gt_boxes):
        gt_uv, gt_valid = ego_to_image(gt_boxes[:, :3], cam_info)
        for i, (u, v) in enumerate(gt_uv):
            if not gt_valid[i] or not np.isfinite(u + v):
                continue
            label_name = CLASS_NAMES[int(gt_labels[i])]
            color = CLASS_COLORS.get(label_name, (230, 230, 230))
            cv2.circle(image, (int(u), int(v)), 8, color, 2)

    if len(boxes):
        pred_uv, pred_valid = ego_to_image(boxes[:, :3], cam_info)
        for i, (u, v) in enumerate(pred_uv):
            if not pred_valid[i] or not np.isfinite(u + v):
                continue
            label_name = CLASS_NAMES[int(labels[i])]
            color = CLASS_COLORS.get(label_name, (255, 255, 255))
            cv2.circle(image, (int(u), int(v)), 5, color, -1)
    return image


def draw_bev(boxes, scores, labels, gt_boxes, gt_labels, out_path, xlim, ylim):
    width, height = 1000, 1000
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def to_px(x, y):
        px = int((x - xlim[0]) / (xlim[1] - xlim[0]) * (width - 1))
        py = int((ylim[1] - y) / (ylim[1] - ylim[0]) * (height - 1))
        return px, py

    for x in np.arange(np.ceil(xlim[0] / 20) * 20, xlim[1] + 1, 20):
        px, _ = to_px(x, 0)
        cv2.line(canvas, (px, 0), (px, height), (220, 220, 220), 1)
    for y in np.arange(np.ceil(ylim[0] / 20) * 20, ylim[1] + 1, 20):
        _, py = to_px(0, y)
        cv2.line(canvas, (0, py), (width, py), (220, 220, 220), 1)

    for i, box in enumerate(gt_boxes):
        px, py = to_px(float(box[0]), float(box[1]))
        if 0 <= px < width and 0 <= py < height:
            name = CLASS_NAMES[int(gt_labels[i])]
            color = CLASS_COLORS.get(name, (80, 80, 80))
            cv2.circle(canvas, (px, py), 7, color, 2)

    for i, box in enumerate(boxes):
        px, py = to_px(float(box[0]), float(box[1]))
        if 0 <= px < width and 0 <= py < height:
            name = CLASS_NAMES[int(labels[i])]
            color = CLASS_COLORS.get(name, (0, 0, 0))
            cv2.circle(canvas, (px, py), 4, color, -1)

    cv2.imwrite(out_path, canvas)


def main():
    parser = argparse.ArgumentParser(description="BEVHeight CPU 推理测试")
    parser.add_argument("--data_root", default="data/rsm_29")
    parser.add_argument("--ckpt", default="data/checkpoints/last.ckpt")
    parser.add_argument("--exp", default="exps/custom/bev_height_rsm_29_train.py")
    parser.add_argument("--out_dir", default="outputs/test_vis")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--score_thr", type=float, default=0.15)
    # parser.add_argument("--device", default="cpu")  # 移除，纯 CPU 版本
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    print(f"Using device: CPU (纯 CPU 版本)")

    model, exp = load_rsm_model(args.exp, args.ckpt, args.data_root, device)
    dataset = build_dataset(exp, model, args.data_root, args.split)
    info_path = os.path.join(args.data_root, f"lane_infos_{args.split}.pkl")
    infos = pickle.load(open(info_path, "rb"))
    print(f"Dataset loaded: {len(dataset)} samples")

    for sample_idx in range(args.start_index, min(args.start_index + args.num_samples, len(dataset))):
        print(f"Processing {sample_idx}...")
        item = dataset[sample_idx]
        batch = collate_fn([item])
        imgs, mats, _, img_metas, _, _ = move_to_device(batch, device)
        boxes, scores, labels = decode_predictions(model, imgs, mats, img_metas, args.score_thr)

        info = infos[sample_idx]
        cam_name = "CAM_FRONT"
        cam_info = info["cam_infos"][cam_name]
        image_path = os.path.join(args.data_root, cam_info["filename"])
        image = cv2.imread(image_path)

        gt_boxes, gt_labels = dataset.get_gt(info, [cam_name])
        gt_boxes_np = gt_boxes.numpy() if hasattr(gt_boxes, "numpy") else np.asarray(gt_boxes)
        gt_labels_np = gt_labels.numpy() if hasattr(gt_labels, "numpy") else np.asarray(gt_labels)

        image = draw_image_overlay(image, boxes, scores, labels, gt_boxes_np, gt_labels_np, cam_info)
        stem = f"{sample_idx:06d}"
        image_out = os.path.join(args.out_dir, f"{stem}_image.jpg")
        bev_out = os.path.join(args.out_dir, f"{stem}_bev.jpg")
        cv2.imwrite(image_out, image)

        xlim, ylim = [-120.0, 200.0], [-120.0, 200.0]
        draw_bev(boxes, scores, labels, gt_boxes_np, gt_labels_np, bev_out, xlim, ylim)

        print(f"[{sample_idx}] pred={len(boxes)} gt={len(gt_boxes_np)}")
        print(f"  Saved: {image_out}")
        print(f"  Saved: {bev_out}")

    print("\nDone! Results saved to", args.out_dir)


if __name__ == "__main__":
    main()
