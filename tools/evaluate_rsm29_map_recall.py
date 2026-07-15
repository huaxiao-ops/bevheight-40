import argparse
import csv
import importlib.util
import json
import os
import pickle
from collections import defaultdict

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

EVAL_CLASS_NAMES = ["car", "truck", "bus", "bicycle", "pedestrian"]
DEFAULT_CENTER_NMS_DIST = {
    "car": 2.0,
    "truck": 2.5,
    "bus": 3.0,
    "bicycle": 1.0,
    "pedestrian": 0.8,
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
        default_root_dir="./outputs/bev_height_rsm_29_eval",
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    model.to(device)
    model.eval()
    return model, exp


def build_dataset(exp, model, data_root, split):
    info_path = os.path.join(data_root, f"lane_infos_{split}.pkl")
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"Missing info file: {info_path}")
    dataset = exp._CUSTOM._BASE.NuscMVDetDataset(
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
    infos = pickle.load(open(info_path, "rb"))
    return dataset, infos, info_path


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


def center_distance_nms(boxes, scores, labels, nms_dists):
    keep_indices = []
    for class_idx, dist_thr in nms_dists.items():
        class_indices_for_label = np.where(labels == class_idx)[0]
        if len(class_indices_for_label) == 0:
            continue
        order = class_indices_for_label[np.argsort(scores[class_indices_for_label])[::-1]]
        kept_for_class = []
        for pred_idx in order:
            center = boxes[pred_idx, :2]
            suppress = False
            for kept_idx in kept_for_class:
                if np.linalg.norm(center - boxes[kept_idx, :2]) <= dist_thr:
                    suppress = True
                    break
            if not suppress:
                kept_for_class.append(pred_idx)
        keep_indices.extend(kept_for_class)
    if not keep_indices:
        return boxes[:0], scores[:0], labels[:0]
    keep_indices = np.array(keep_indices, dtype=np.int64)
    keep_indices = keep_indices[np.argsort(scores[keep_indices])[::-1]]
    return boxes[keep_indices], scores[keep_indices], labels[keep_indices]


def parse_center_nms_dist(values):
    nms_dists = DEFAULT_CENTER_NMS_DIST.copy()
    for value in values:
        name, dist = value.split("=", 1)
        if name not in CLASS_NAMES:
            raise ValueError(f"Unknown class for center NMS: {name}")
        nms_dists[name] = float(dist)
    return {CLASS_NAMES.index(name): dist for name, dist in nms_dists.items()}


def class_indices(class_names):
    return [CLASS_NAMES.index(name) for name in class_names]


def voc_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changed = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def evaluate_class(preds_by_sample, gts_by_sample, class_idx, distance_thr):
    gt_total = 0
    matched = {}
    pred_rows = []
    for sample_idx, gt in gts_by_sample.items():
        gt_mask = gt["labels"] == class_idx
        gt_points = gt["boxes"][gt_mask, :2]
        gt_total += len(gt_points)
        matched[sample_idx] = np.zeros(len(gt_points), dtype=bool)

    for sample_idx, pred in preds_by_sample.items():
        pred_mask = pred["labels"] == class_idx
        for box, score in zip(pred["boxes"][pred_mask], pred["scores"][pred_mask]):
            pred_rows.append((float(score), sample_idx, box[:2]))

    pred_rows.sort(key=lambda row: row[0], reverse=True)
    if gt_total == 0:
        return dict(ap=None, recall=None, precision=None, gt=0, pred=len(pred_rows), tp=0, fp=len(pred_rows))

    tp = np.zeros(len(pred_rows), dtype=np.float32)
    fp = np.zeros(len(pred_rows), dtype=np.float32)

    for i, (_, sample_idx, point) in enumerate(pred_rows):
        gt = gts_by_sample[sample_idx]
        gt_mask = gt["labels"] == class_idx
        gt_points = gt["boxes"][gt_mask, :2]
        if len(gt_points) == 0:
            fp[i] = 1
            continue
        distances = np.linalg.norm(gt_points - point.reshape(1, 2), axis=1)
        order = np.argsort(distances)
        hit = None
        for gt_local_idx in order:
            if distances[gt_local_idx] <= distance_thr and not matched[sample_idx][gt_local_idx]:
                hit = gt_local_idx
                break
        if hit is None:
            fp[i] = 1
        else:
            tp[i] = 1
            matched[sample_idx][hit] = True

    if len(pred_rows) == 0:
        return dict(ap=0.0, recall=0.0, precision=0.0, gt=gt_total, pred=0, tp=0, fp=0)

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(gt_total, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    return dict(
        ap=voc_ap(recalls, precisions),
        recall=float(recalls[-1]),
        precision=float(precisions[-1]),
        gt=int(gt_total),
        pred=int(len(pred_rows)),
        tp=int(tp.sum()),
        fp=int(fp.sum()),
    )


def summarize_metrics(preds_by_sample, gts_by_sample, eval_classes, distance_thrs):
    rows = []
    for cls_name in eval_classes:
        cls_idx = CLASS_NAMES.index(cls_name)
        for thr in distance_thrs:
            metric = evaluate_class(preds_by_sample, gts_by_sample, cls_idx, thr)
            metric.update(class_name=cls_name, class_idx=cls_idx, distance_thr=thr)
            rows.append(metric)

    valid_ap = [row["ap"] for row in rows if row["ap"] is not None]
    valid_recall = [row["recall"] for row in rows if row["recall"] is not None]
    by_thr = {}
    for thr in distance_thrs:
        thr_rows = [row for row in rows if row["distance_thr"] == thr and row["ap"] is not None]
        by_thr[str(thr)] = dict(
            mAP=float(np.mean([row["ap"] for row in thr_rows])) if thr_rows else None,
            mRecall=float(np.mean([row["recall"] for row in thr_rows])) if thr_rows else None,
        )
    return dict(
        metric="center_distance_bev",
        distance_thresholds=distance_thrs,
        eval_classes=eval_classes,
        mAP=float(np.mean(valid_ap)) if valid_ap else None,
        mRecall=float(np.mean(valid_recall)) if valid_recall else None,
        by_threshold=by_thr,
        per_class=rows,
    )


def write_outputs(metrics, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "metrics_center_distance.json")
    csv_path = os.path.join(out_dir, "metrics_center_distance.csv")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "distance_thr", "ap", "recall", "precision", "gt", "pred", "tp", "fp"],
        )
        writer.writeheader()
        for row in metrics["per_class"]:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/rsm_20260611_29")
    parser.add_argument("--ckpt", default="outputs/bev_height_rsm_29_train/checkpoints/last.ckpt")
    parser.add_argument("--exp", default="exps/custom/bev_height_rsm_29_train.py")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--out_dir", default="outputs/bev_height_rsm_29_eval_train_final")
    parser.add_argument("--score_thr", type=float, default=0.0)
    parser.add_argument("--use_center_nms", action="store_true")
    parser.add_argument(
        "--center_nms_dist",
        nargs="*",
        default=[],
        help="Class-wise BEV center NMS distances, for example car=2.0 truck=2.5.",
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--distance_thrs", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, exp = load_rsm_model(args.exp, args.ckpt, args.data_root, device)
    dataset, infos, info_path = build_dataset(exp, model, args.data_root, args.split)
    num_samples = len(dataset) if args.max_samples <= 0 else min(args.max_samples, len(dataset))
    print(f"Using split={args.split}, info_path={info_path}, samples={num_samples}/{len(dataset)}")
    center_nms_dist = parse_center_nms_dist(args.center_nms_dist)
    if args.use_center_nms:
        named_nms = {CLASS_NAMES[idx]: dist for idx, dist in center_nms_dist.items()}
        print(f"Using center NMS: score_thr={args.score_thr}, distances={named_nms}")

    preds_by_sample = {}
    gts_by_sample = {}
    eval_classes = [name for name in EVAL_CLASS_NAMES if name in model.class_names]
    cam_name = "CAM_FRONT"
    for sample_idx in range(num_samples):
        item = dataset[sample_idx]
        batch = collate_fn([item])
        imgs, mats, _, img_metas, _, _ = move_to_device(batch, device)
        boxes, scores, labels = decode_predictions(model, imgs, mats, img_metas, args.score_thr)
        if args.use_center_nms:
            boxes, scores, labels = center_distance_nms(boxes, scores, labels, center_nms_dist)
        preds_by_sample[sample_idx] = {"boxes": boxes, "scores": scores, "labels": labels}

        gt_boxes, gt_labels = dataset.get_gt(infos[sample_idx], [cam_name])
        gt_boxes_np = gt_boxes.numpy() if hasattr(gt_boxes, "numpy") else np.asarray(gt_boxes)
        gt_labels_np = gt_labels.numpy() if hasattr(gt_labels, "numpy") else np.asarray(gt_labels)
        keep = np.isin(gt_labels_np, class_indices(eval_classes))
        gts_by_sample[sample_idx] = {"boxes": gt_boxes_np[keep], "labels": gt_labels_np[keep]}

        if (sample_idx + 1) % 100 == 0 or sample_idx + 1 == num_samples:
            total_pred = sum(len(v["boxes"]) for v in preds_by_sample.values())
            total_gt = sum(len(v["boxes"]) for v in gts_by_sample.values())
            print(f"Processed {sample_idx + 1}/{num_samples}: preds={total_pred}, gt={total_gt}")

    metrics = summarize_metrics(preds_by_sample, gts_by_sample, eval_classes, args.distance_thrs)
    metrics["prediction_postprocess"] = {
        "score_thr": args.score_thr,
        "center_nms_enabled": args.use_center_nms,
        "center_nms_dist": {CLASS_NAMES[idx]: dist for idx, dist in center_nms_dist.items()} if args.use_center_nms else {},
    }
    write_outputs(metrics, args.out_dir)
    print(json.dumps({k: metrics[k] for k in ["metric", "mAP", "mRecall", "by_threshold"]}, indent=2))


if __name__ == "__main__":
    main()
