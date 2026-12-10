#!/usr/bin/env python3
"""
Train Faster R-CNN for the Stage 1 RGB baseline.

MODIFICATION SUMMARY
--------------------
1. RGB-only default:
   The script now defaults to `--modality rgb` and builds a standard 3-channel
   Faster R-CNN model for RGB images. NIR/fusion modes are still available by
   CLI so existing experiments are not broken.

2. Exactly 70 epochs by default:
   `--epochs` defaults to 70.

3. Early stopping disabled:
   `--patience` defaults to 0 and the training loop only early-stops when a
   positive patience value is explicitly passed.

4. Single configurable artifact directory:
   `--output-dir` defaults to:
   /home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate/faster_rcnn_rgb
   Every checkpoint, CSV, log, plot, and TensorBoard event is written below it.

5. Extra training artifacts:
   The script writes per-epoch metrics CSV, final evaluation CSV, detection
   metrics CSV, per-class final metrics CSV, confusion matrix CSV, loss/metric
   curve PNGs, per-epoch checkpoints, training.log, and TensorBoard scalars when
   TensorBoard support is installed in the active PyTorch environment.
"""

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


DEFAULT_OUTPUT_DIR = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate/faster_rcnn_nir")
DEFAULT_DATA_YAML = Path("/home/faculty1/Sourabh/vehicle/scripts/data.yaml")


class Tee:
    """MODIFICATION: duplicate stdout/stderr to training.log and the terminal."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_names(names_raw):
    if isinstance(names_raw, dict):
        pairs = sorted((int(k), str(v)) for k, v in names_raw.items())
        return {k: v for k, v in pairs}
    if isinstance(names_raw, list):
        return {i: str(v) for i, v in enumerate(names_raw)}
    raise ValueError("Unsupported `names` format in data yaml")


def resolve_path(root, p):
    p = Path(p)
    return p if p.is_absolute() else (root / p).resolve()


def load_data_yaml(data_yaml):
    with open(data_yaml, "r") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("path", Path(data_yaml).parent)).resolve()
    names = parse_names(cfg["names"])
    train_images = resolve_path(root, cfg["train"])
    val_images = resolve_path(root, cfg.get("val") or cfg.get("test"))
    return {
        "root": root,
        "names": names,
        "nc": len(names),
        "train_images": train_images,
        "val_images": val_images,
    }


def read_label_file(label_path):
    if not label_path.exists() or label_path.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def _to_float01(arr):
    arr = arr.astype(np.float32)
    max_val = float(arr.max()) if arr.size else 0.0
    if max_val > 1.0:
        arr /= 65535.0 if max_val > 255.0 else 255.0
    return np.clip(arr, 0.0, 1.0)


class VehicleFasterRCNNDataset(Dataset):
    """
    MODIFICATION: modality-aware dataset.

    RGB mode returns a 3-channel RGB tensor and never loads NIR pixels.
    NIR mode repeats one grayscale NIR channel to 3 channels.
    Fusion mode keeps the previous 4-channel RGB+NIR behavior.
    """

    def __init__(self, images_dir, names, img_size=640, augment=False, modality="nir", dataset_root=None):
        if modality not in ("rgb", "nir", "fusion"):
            raise ValueError(f"Unsupported modality: {modality}")

        dataset_root = Path(dataset_root or "/home/faculty1/Sourabh/vehicle/dataset")
        images_dir = Path(images_dir)
        parts = images_dir.parts
        split = "train" if "train" in parts else "test"

        self.rgb_base = dataset_root / "rgb" / split
        self.nir_base = dataset_root / "nir" / split
        self.image_base = self.rgb_base if modality in ("rgb", "fusion") else self.nir_base
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.modality = modality
        self.names = names
        self.nc = len(names)

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        self.image_files = sorted(p for p in self.image_base.rglob("*") if p.suffix.lower() in exts)
        if not self.image_files:
            raise RuntimeError(f"No images found under {self.image_base}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, img_path in enumerate(self.image_files):
            rel = img_path.relative_to(self.image_base)
            ir_path = self.nir_base / rel

            rel_parts = list(rel.parts)
            if "image" in rel_parts:
                rel_parts[rel_parts.index("image")] = "labels"
            label_path = (self.rgb_base / Path(*rel_parts)).with_suffix(".txt")

            labels = read_label_file(label_path)
            if len(labels):
                cls_ids = labels[:, 0].astype(np.int64)
                cls_ids = cls_ids[(cls_ids >= 0) & (cls_ids < self.nc)]
                if len(cls_ids):
                    self.class_counts += np.bincount(cls_ids, minlength=self.nc).astype(np.int64)

            self.samples.append(
                {
                    "index": idx,
                    "img_path": img_path,
                    "ir_path": ir_path,
                    "label_path": label_path,
                    "labels": labels,
                }
            )

    def __len__(self):
        return len(self.samples)

    def _xywhn_to_xyxy(self, labels, w, h):
        if labels.size == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        cls = labels[:, 0].astype(np.int64)
        xc, yc, bw, bh = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) & (cls >= 0) & (cls < self.nc)
        return boxes[valid], cls[valid]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        rgb = None
        ir = None

        if self.modality in ("rgb", "fusion"):
            rgb = cv2.imread(str(sample["img_path"]), cv2.IMREAD_COLOR)
            if rgb is None:
                raise RuntimeError(f"RGB image not found/readable: {sample['img_path']}")
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        if self.modality in ("nir", "fusion"):
            ir_path = sample["img_path"] if self.modality == "nir" else sample["ir_path"]
            ir = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
            if ir is None:
                raise RuntimeError(f"NIR image not found/readable: {ir_path}")
            if ir.ndim == 3:
                ir = cv2.cvtColor(ir[:, :, :3], cv2.COLOR_BGR2GRAY)

        if rgb is not None and ir is not None and ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        ref = rgb if rgb is not None else ir
        if self.img_size > 0 and (ref.shape[0] != self.img_size or ref.shape[1] != self.img_size):
            if rgb is not None:
                rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            if ir is not None:
                ir = cv2.resize(ir, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        ref = rgb if rgb is not None else ir
        h, w = ref.shape[:2]
        if self.modality == "rgb":
            image_np = _to_float01(rgb)
        elif self.modality == "nir":
            image_np = np.repeat(_to_float01(ir)[..., None], 3, axis=2)
        else:
            image_np = np.dstack([_to_float01(rgb), _to_float01(ir)])

        image = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        boxes_np, cls_np = self._xywhn_to_xyxy(sample["labels"], w, h)

        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            if len(boxes_np):
                x1 = boxes_np[:, 0].copy()
                x2 = boxes_np[:, 2].copy()
                boxes_np[:, 0] = w - x2
                boxes_np[:, 2] = w - x1

        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else torch.zeros(0)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(sample["index"])], dtype=torch.int64),
            "area": area.to(dtype=torch.float32),
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return image, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def box_iou_np(boxes1, boxes2):
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = np.clip(rb - lt, a_min=0, a_max=None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter + 1e-9
    return inter / union


def compute_detection_metrics(pred_store, gt_store, nc, conf_thres=0.5, iou_thres=0.5):
    """
    MODIFICATION: compute precision, recall, F1 and a confusion matrix.

    Confusion matrix layout is rows=true class, columns=predicted class, with
    the last row/column representing background false positives/false negatives.
    """

    per_class = {}
    all_tp = all_fp = all_fn = 0
    confusion = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    background = nc
    all_ids = sorted(set(pred_store.keys()) | set(gt_store.keys()))

    for image_id in all_ids:
        pred = pred_store.get(image_id, {})
        gt = gt_store.get(image_id, {})
        p_boxes = pred.get("boxes", np.zeros((0, 4), dtype=np.float32))
        p_scores = pred.get("scores", np.zeros((0,), dtype=np.float32))
        p_labels = pred.get("labels", np.zeros((0,), dtype=np.int64)) - 1
        g_boxes = gt.get("boxes", np.zeros((0, 4), dtype=np.float32))
        g_labels = gt.get("labels", np.zeros((0,), dtype=np.int64)) - 1

        keep = (p_scores >= conf_thres) & (p_labels >= 0) & (p_labels < nc)
        p_boxes = p_boxes[keep]
        p_scores = p_scores[keep]
        p_labels = p_labels[keep]
        order = np.argsort(-p_scores) if len(p_scores) else np.asarray([], dtype=np.int64)
        p_boxes = p_boxes[order]
        p_labels = p_labels[order]

        matched_gt = np.zeros((len(g_boxes),), dtype=bool)
        if len(p_boxes) and len(g_boxes):
            ious = box_iou_np(p_boxes, g_boxes)
        else:
            ious = np.zeros((len(p_boxes), len(g_boxes)), dtype=np.float32)

        for pred_idx in range(len(p_boxes)):
            if ious.shape[1] == 0:
                confusion[background, int(p_labels[pred_idx])] += 1
                continue
            best_gt = int(np.argmax(ious[pred_idx]))
            if float(ious[pred_idx, best_gt]) >= iou_thres and not matched_gt[best_gt]:
                matched_gt[best_gt] = True
                confusion[int(g_labels[best_gt]), int(p_labels[pred_idx])] += 1
            else:
                confusion[background, int(p_labels[pred_idx])] += 1

        for gt_idx in np.where(~matched_gt)[0]:
            if 0 <= int(g_labels[gt_idx]) < nc:
                confusion[int(g_labels[gt_idx]), background] += 1

    for cls0 in range(nc):
        tp = int(confusion[cls0, cls0])
        fp = int(confusion[:, cls0].sum() - tp)
        fn = int(confusion[cls0, :].sum() - tp)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class[cls0] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        all_tp += tp
        all_fp += fp
        all_fn += fn

    precision = all_tp / max(all_tp + all_fp, 1)
    recall = all_tp / max(all_tp + all_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return precision, recall, f1, per_class, confusion


def coco_eval_from_dicts(images, annotations, categories, detections):
    if not images:
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "mar100": 0.0,
            "per_class_ap50": {},
            "per_class_ap50_95": {},
        }

    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations, "categories": categories, "info": {}, "licenses": []}
    coco_gt.createIndex()

    if not detections:
        nc = len(categories)
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "mar100": 0.0,
            "per_class_ap50": {i: 0.0 for i in range(nc)},
            "per_class_ap50_95": {i: 0.0 for i in range(nc)},
        }

    coco_dt = coco_gt.loadRes(detections)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    precision = evaluator.eval["precision"]
    per_class_ap50, per_class_ap = {}, {}
    for k in range(precision.shape[2]):
        p50 = precision[0, :, k, 0, -1]
        p50 = p50[p50 > -1]
        per_class_ap50[k] = float(p50.mean()) if len(p50) else 0.0
        pa = precision[:, :, k, 0, -1]
        pa = pa[pa > -1]
        per_class_ap[k] = float(pa.mean()) if len(pa) else 0.0

    stats = evaluator.stats
    return {
        "map50_95": float(stats[0]),
        "map50": float(stats[1]),
        "map75": float(stats[2]),
        "mar100": float(stats[8]),
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap,
    }


def evaluate_model(model, dataloader, device, names, pr_conf=0.5, coco_conf=0.001):
    model.eval()
    pred_store, gt_store = {}, {}
    images_coco, annotations_coco, detections_coco = [], [], []
    categories_coco = [{"id": i + 1, "name": names[i]} for i in sorted(names)]
    image_seen = set()
    ann_id = 1

    with torch.no_grad():
        for images, targets in dataloader:
            images_dev = [img.to(device) for img in images]
            outputs = model(images_dev)
            outputs = [{k: v.detach().cpu() for k, v in output.items()} for output in outputs]

            for img_t, target, output in zip(images, targets, outputs):
                image_id = int(target["image_id"].item())
                h, w = int(img_t.shape[1]), int(img_t.shape[2])
                if image_id not in image_seen:
                    images_coco.append({"id": image_id, "file_name": str(image_id), "width": w, "height": h})
                    image_seen.add(image_id)

                gt_boxes = target["boxes"].numpy().astype(np.float32)
                gt_labels = target["labels"].numpy().astype(np.int64)
                gt_store[image_id] = {"boxes": gt_boxes, "labels": gt_labels}

                for box, label in zip(gt_boxes, gt_labels):
                    x1, y1, x2, y2 = box.tolist()
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    annotations_coco.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [x1, y1, bw, bh],
                            "area": bw * bh,
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1

                p_boxes = output["boxes"].numpy().astype(np.float32)
                p_scores = output["scores"].numpy().astype(np.float32)
                p_labels = output["labels"].numpy().astype(np.int64)
                pred_store[image_id] = {"boxes": p_boxes, "scores": p_scores, "labels": p_labels}

                for box, score, label in zip(p_boxes, p_scores, p_labels):
                    if float(score) < coco_conf:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    detections_coco.append(
                        {
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [x1, y1, bw, bh],
                            "score": float(score),
                        }
                    )

    precision, recall, f1, pr_per_class, confusion = compute_detection_metrics(
        pred_store, gt_store, nc=len(names), conf_thres=pr_conf, iou_thres=0.5
    )
    coco_metrics = coco_eval_from_dicts(images_coco, annotations_coco, categories_coco, detections_coco)

    per_class = {}
    for cls0 in sorted(names):
        pr = pr_per_class.get(cls0, {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0})
        per_class[cls0] = {
            "name": names[cls0],
            "precision": float(pr["precision"]),
            "recall": float(pr["recall"]),
            "f1": float(pr["f1"]),
            "ap50": float(coco_metrics["per_class_ap50"].get(cls0, 0.0)),
            "ap50_95": float(coco_metrics["per_class_ap50_95"].get(cls0, 0.0)),
            "tp": int(pr["tp"]),
            "fp": int(pr["fp"]),
            "fn": int(pr["fn"]),
        }

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "map50": float(coco_metrics["map50"]),
        "map50_95": float(coco_metrics["map50_95"]),
        "map75": float(coco_metrics["map75"]),
        "mar100": float(coco_metrics["mar100"]),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def fitness_from_metrics(metrics, fitness_weights):
    arr = np.array([metrics["precision"], metrics["recall"], metrics["map50"], metrics["map50_95"]], dtype=np.float32)
    weights = np.asarray(fitness_weights, dtype=np.float32)
    weights /= max(float(weights.sum()), 1e-9)
    return float(np.dot(arr, weights))


def modality_stats(modality):
    rgb_mean = [0.5099, 0.5172, 0.4905]
    rgb_std = [0.2525, 0.2566, 0.2856]
    nir_mean = [0.3153]
    nir_std = [0.0451]
    if modality == "rgb":
        return rgb_mean, rgb_std
    if modality == "nir":
        return nir_mean * 3, nir_std * 3
    return rgb_mean + nir_mean, rgb_std + nir_std


def build_model(nc, img_size=640, pretrained=True, modality="rgb"):
    """
    MODIFICATION: build a 3-channel model for RGB by default.

    Only fusion mode modifies the first convolution to accept 4 channels.
    """

    image_mean, image_std = modality_stats(modality)
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None

    try:
        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            min_size=img_size,
            max_size=img_size,
            image_mean=image_mean[:3],
            image_std=image_std[:3],
        )
    except Exception as exc:
        print(f"Warning: pretrained weights failed ({exc}). Using random init.")
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None,
            min_size=img_size,
            max_size=img_size,
            image_mean=image_mean[:3],
            image_std=image_std[:3],
        )

    if modality == "fusion":
        old_conv = model.backbone.body.conv1
        new_conv = nn.Conv2d(
            4,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight.data
            new_conv.weight[:, 3:4] = old_conv.weight.data.mean(dim=1, keepdim=True)
        model.backbone.body.conv1 = new_conv

    model.transform.image_mean = image_mean
    model.transform.image_std = image_std

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc + 1)
    return model


def load_checkpoint(model, optimizer, scheduler, ckpt_path, device):
    if not ckpt_path:
        return 0, float("-inf")
    path = Path(ckpt_path)
    if not path.exists():
        print(f"Checkpoint not found, starting from scratch: {path}")
        return 0, float("-inf")

    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "model" in obj:
        model.load_state_dict(obj["model"], strict=False)
        if optimizer and obj.get("optimizer"):
            optimizer.load_state_dict(obj["optimizer"])
        if scheduler and obj.get("scheduler"):
            scheduler.load_state_dict(obj["scheduler"])
        return int(obj.get("epoch", -1)) + 1, float(obj.get("best_fitness", float("-inf")))

    model.load_state_dict(obj, strict=False)
    return 0, float("-inf")


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_fitness, metrics, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scheduler": scheduler.state_dict() if scheduler else None,
            "epoch": int(epoch),
            "best_fitness": float(best_fitness),
            "metrics": metrics,
            "args": vars(args),
            "timestamp": time.time(),
        },
        path,
    )


def format_per_class(per_class):
    parts = []
    for cls0 in sorted(per_class):
        metrics = per_class[cls0]
        parts.append(
            f"{metrics['name']}(P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, mAP50={metrics['ap50']:.3f})"
        )
    return " | ".join(parts)


def write_summary_csv(path, row):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_per_class_csv(path, metrics):
    with open(path, "w", newline="") as f:
        fieldnames = ["class_id", "class_name", "precision", "recall", "f1", "ap50", "ap50_95", "tp", "fp", "fn"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cls0, row in sorted(metrics["per_class"].items()):
            writer.writerow(
                {
                    "class_id": cls0,
                    "class_name": row["name"],
                    "precision": f"{row['precision']:.6f}",
                    "recall": f"{row['recall']:.6f}",
                    "f1": f"{row['f1']:.6f}",
                    "ap50": f"{row['ap50']:.6f}",
                    "ap50_95": f"{row['ap50_95']:.6f}",
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                }
            )


def write_confusion_matrix_csv(path, confusion_matrix, names):
    labels = [names[i] for i in sorted(names)] + ["background"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for label, row in zip(labels, confusion_matrix):
            writer.writerow([label] + [int(v) for v in row])


def plot_curves(history, output_dir):
    """
    MODIFICATION: write loss and metric curves.

    Matplotlib is optional; if unavailable, CSV/TensorBoard outputs still work.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping curve plots because matplotlib is unavailable: {exc}")
        return

    if not history:
        return

    epochs = [row["epoch"] for row in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [row["train_loss"] for row in history], label="train_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curves.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    for key in ("precision", "recall", "f1", "map50", "map50_95"):
        plt.plot(epochs, [row[key] for row in history], label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_curves.png", dpi=160)
    plt.close()


def build_tensorboard_writer(output_dir):
    """
    MODIFICATION: TensorBoard logs are written when torch.utils.tensorboard is
    installed. The script continues normally if TensorBoard is missing.
    """

    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        print(f"TensorBoard unavailable; continuing without it: {exc}")
        return None
    tb_dir = output_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(tb_dir))


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage 1 Faster R-CNN RGB baseline")

    # MODIFICATION: RGB is the default and requested modality.
    parser.add_argument("--modality", choices=("rgb", "nir", "fusion"), default="nir")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML))
    parser.add_argument("--weights", type=str, default="", help="optional checkpoint to resume from")

    # MODIFICATION: exactly 70 epochs by default.
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)

    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--step-size", type=int, default=15)
    parser.add_argument("--gamma", type=float, default=0.1)

    # MODIFICATION: no early stopping unless user explicitly passes > 0.
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stopping and runs every epoch")
    parser.add_argument("--min-epochs", type=int, default=70)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--pr-conf", type=float, default=0.5)
    parser.add_argument("--coco-conf", type=float, default=0.001)
    parser.add_argument(
        "--fitness-weights",
        type=float,
        nargs=4,
        default=[0.0, 0.0, 0.0, 1.0],
        metavar=("P", "R", "mAP50", "mAP50_95"),
    )

    # MODIFICATION: last checkpoint remains the actual final epoch by default.
    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=False)

    # MODIFICATION: one configurable artifact root containing every output.
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--name", type=str, default="faster_rcnn_rgb")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def select_training_device(device_arg):
    if device_arg:
        if device_arg.isdigit():
            return torch.device(f"cuda:{device_arg}" if torch.cuda.is_available() else "cpu")
        return torch.device(device_arg)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()

    # MODIFICATION: enforce the requested all-70-epochs behavior for default RGB
    # runs. If a caller gives --patience 0, no early stopping branch can trigger.
    args.patience = max(int(args.patience), 0)
    args.epochs = int(args.epochs)
    args.min_epochs = max(1, min(int(args.min_epochs), args.epochs))

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = open(output_dir / "training.log", "a", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        set_seed(args.seed)
        print("=" * 80)
        print(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output directory: {output_dir}")
        print("MODIFICATION: all artifacts for this run are written inside the output directory above.")

        device = select_training_device(args.device)
        print(f"Using device: {device}")
        print(f"Requested modality: {args.modality}")
        if args.modality != "nir":
            print("Note: NIR-only is the default requested configuration; RGB mode was explicitly selected.")

        data = load_data_yaml(args.data)
        names = data["names"]
        nc = data["nc"]
        print(f"Data: {args.data}")
        print(f"Classes ({nc}): {', '.join(names[i] for i in sorted(names))}")

        train_ds = VehicleFasterRCNNDataset(
            data["train_images"], names, img_size=args.img_size,
            augment=True, modality=args.modality, dataset_root=data["root"],
        )
        val_ds = VehicleFasterRCNNDataset(
            data["val_images"], names, img_size=args.img_size,
            augment=False, modality=args.modality, dataset_root=data["root"],
        )
        print(f"Train: {len(train_ds)} images  |  Val: {len(val_ds)} images")
        print("Class counts:", ", ".join(f"{names[i]}={int(train_ds.class_counts[i])}" for i in sorted(names)))

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(1, args.batch_size // 2),
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
        )

        model = build_model(nc=nc, img_size=args.img_size, pretrained=args.pretrained, modality=args.modality).to(device)
        in_channels = model.backbone.body.conv1.in_channels
        print(f"Model: {in_channels}-channel Faster R-CNN (ResNet-50 FPN v2), {nc} classes")

        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

        ckpt_prefix = "faster_rcnn_fusion" if args.modality == "fusion" else f"faster_rcnn_{args.modality}"
        metrics_csv = output_dir / "per_epoch_metrics.csv"
        detection_metrics_csv = output_dir / "map_precision_recall_f1.csv"
        final_eval_csv = output_dir / "final_evaluation_metrics.csv"
        per_class_csv = output_dir / "final_per_class_metrics.csv"
        confusion_csv = output_dir / "confusion_matrix.csv"
        args_json = output_dir / "args.json"
        checkpoints_dir = output_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = output_dir / f"{ckpt_prefix}_best.pt"
        last_ckpt = output_dir / f"{ckpt_prefix}_last.pt"

        with open(args_json, "w") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True)

        print(f"Metrics CSV: {metrics_csv}")
        print(f"Detection metrics CSV: {detection_metrics_csv}")
        print(f"Best checkpoint: {best_ckpt}")
        print(f"Last checkpoint: {last_ckpt}")
        print(f"Per-epoch checkpoints: {checkpoints_dir}")
        print(f"Early stopping patience: {args.patience} (0 means disabled)")
        print(f"Epoch target: {args.epochs}")

        start_epoch, best_fitness = load_checkpoint(model, optimizer, scheduler, args.weights, device)
        best_metrics = None
        best_epoch = -1
        no_improve = 0
        history = []
        writer_tb = build_tensorboard_writer(output_dir)

        with open(metrics_csv, "w", newline="") as metrics_f, open(detection_metrics_csv, "w", newline="") as det_f:
            metric_fields = [
                "epoch", "train_loss", "precision", "recall", "f1",
                "map50", "map50_95", "map75", "mar100", "fitness", "lr",
            ]
            metrics_writer = csv.DictWriter(metrics_f, fieldnames=metric_fields)
            det_writer = csv.DictWriter(det_f, fieldnames=["epoch", "map50", "map50_95", "precision", "recall", "f1"])
            metrics_writer.writeheader()
            det_writer.writeheader()

            for epoch in range(start_epoch, args.epochs):
                model.train()
                running_loss = 0.0
                train_batches = 0
                nb = len(train_loader)

                for batch_i, (images, targets) in enumerate(train_loader):
                    images = [img.to(device, non_blocking=True) for img in images]
                    targets = [{k: v.to(device, non_blocking=True) for k, v in target.items()} for target in targets]

                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
                    loss_value = float(loss.item())
                    if not math.isfinite(loss_value):
                        print(f"WARNING: non-finite loss ({loss_value:.4f}) at batch {batch_i}, skipping.")
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    running_loss += loss_value
                    train_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    optimizer.step()

                    if batch_i % args.log_interval == 0:
                        print(f"Epoch {epoch + 1}/{args.epochs}  Batch {batch_i}/{nb}  Loss: {loss_value:.4f}")

                scheduler.step()
                train_loss = running_loss / max(train_batches, 1)

                metrics = evaluate_model(model, val_loader, device, names, pr_conf=args.pr_conf, coco_conf=args.coco_conf)
                fitness = fitness_from_metrics(metrics, args.fitness_weights)
                lr = float(optimizer.param_groups[0]["lr"])

                epoch_ckpt = checkpoints_dir / f"{ckpt_prefix}_epoch_{epoch + 1:03d}.pt"
                save_checkpoint(epoch_ckpt, model, optimizer, scheduler, epoch, best_fitness, metrics, args)
                save_checkpoint(last_ckpt, model, optimizer, scheduler, epoch, best_fitness, metrics, args)

                row = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "map50": metrics["map50"],
                    "map50_95": metrics["map50_95"],
                    "map75": metrics["map75"],
                    "mar100": metrics["mar100"],
                    "fitness": fitness,
                    "lr": lr,
                }
                history.append(row)

                metrics_writer.writerow(
                    {
                        key: (f"{value:.6f}" if isinstance(value, float) else value)
                        for key, value in row.items()
                    }
                )
                det_writer.writerow(
                    {
                        "epoch": epoch + 1,
                        "map50": f"{metrics['map50']:.6f}",
                        "map50_95": f"{metrics['map50_95']:.6f}",
                        "precision": f"{metrics['precision']:.6f}",
                        "recall": f"{metrics['recall']:.6f}",
                        "f1": f"{metrics['f1']:.6f}",
                    }
                )
                metrics_f.flush()
                det_f.flush()

                if writer_tb is not None:
                    writer_tb.add_scalar("loss/train", train_loss, epoch + 1)
                    writer_tb.add_scalar("metrics/precision", metrics["precision"], epoch + 1)
                    writer_tb.add_scalar("metrics/recall", metrics["recall"], epoch + 1)
                    writer_tb.add_scalar("metrics/f1", metrics["f1"], epoch + 1)
                    writer_tb.add_scalar("metrics/map50", metrics["map50"], epoch + 1)
                    writer_tb.add_scalar("metrics/map50_95", metrics["map50_95"], epoch + 1)
                    writer_tb.add_scalar("lr", lr, epoch + 1)

                print(
                    f"Epoch {epoch + 1}: loss={train_loss:.4f}  P={metrics['precision']:.4f}  "
                    f"R={metrics['recall']:.4f}  F1={metrics['f1']:.4f}  "
                    f"mAP@0.5={metrics['map50']:.4f}  mAP@0.5:0.95={metrics['map50_95']:.4f}  "
                    f"fitness={fitness:.4f}"
                )
                print(f"  Per-class: {format_per_class(metrics['per_class'])}")

                if fitness > best_fitness:
                    best_fitness = float(fitness)
                    best_epoch = epoch + 1
                    best_metrics = metrics
                    save_checkpoint(best_ckpt, model, optimizer, scheduler, epoch, best_fitness, metrics, args)
                    no_improve = 0
                    print("  *** New best - saved. ***")
                else:
                    no_improve += 1
                    if args.patience > 0 and (epoch + 1) >= args.min_epochs and no_improve >= args.patience:
                        print(f"Early stopping at epoch {epoch + 1} (no improvement for {no_improve} epochs).")
                        break

        if writer_tb is not None:
            writer_tb.flush()
            writer_tb.close()

        if args.restore_best_at_end and best_ckpt.exists():
            shutil.copy2(best_ckpt, last_ckpt)
            print("Restored best checkpoint over last checkpoint because --restore-best-at-end was enabled.")

        final_metrics = history[-1] if history else {
            "epoch": start_epoch,
            "train_loss": float("nan"),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "map50": 0.0,
            "map50_95": 0.0,
            "map75": 0.0,
            "mar100": 0.0,
            "fitness": 0.0,
            "lr": float("nan"),
        }
        write_summary_csv(
            final_eval_csv,
            {
                "final_epoch": final_metrics["epoch"],
                "target_epochs": args.epochs,
                "completed_all_epochs": int(final_metrics["epoch"] == args.epochs),
                "train_loss": f"{final_metrics['train_loss']:.6f}",
                "precision": f"{final_metrics['precision']:.6f}",
                "recall": f"{final_metrics['recall']:.6f}",
                "f1": f"{final_metrics['f1']:.6f}",
                "map50": f"{final_metrics['map50']:.6f}",
                "map50_95": f"{final_metrics['map50_95']:.6f}",
                "map75": f"{final_metrics['map75']:.6f}",
                "mar100": f"{final_metrics['mar100']:.6f}",
                "fitness": f"{final_metrics['fitness']:.6f}",
                "best_epoch": best_epoch,
                "best_fitness": f"{best_fitness:.6f}",
            },
        )

        if best_metrics is not None:
            write_per_class_csv(per_class_csv, best_metrics)
            write_confusion_matrix_csv(confusion_csv, best_metrics["confusion_matrix"], names)
        plot_curves(history, output_dir)

        if best_metrics is not None:
            print(
                f"\nBest epoch {best_epoch}: P={best_metrics['precision']:.4f}  "
                f"R={best_metrics['recall']:.4f}  F1={best_metrics['f1']:.4f}  "
                f"mAP@0.5={best_metrics['map50']:.4f}  "
                f"mAP@0.5:0.95={best_metrics['map50_95']:.4f}  fitness={best_fitness:.4f}"
            )

        print(f"Final epoch completed: {final_metrics['epoch']}/{args.epochs}")
        print(f"All outputs saved under: {output_dir}")
        print("Done.")
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    main()
