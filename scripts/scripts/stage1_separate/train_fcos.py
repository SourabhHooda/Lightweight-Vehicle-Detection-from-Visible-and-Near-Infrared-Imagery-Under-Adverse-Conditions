#!/usr/bin/env python3
"""
Train FCOS on the same RGB+IR (4-channel) fusion dataset.

Example:
python train_fcos.py \
  --data /home/deepak/camo/fused.yaml \
  --weights /home/deepak/camo/fcos_best.pt \
  --epochs 50 --batch-size 4 --img-size 640 --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import copy
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models.detection import (
    FCOS_ResNet50_FPN_Weights,
    fcos_resnet50_fpn,
)
from torchvision.models.detection.fcos import FCOSClassificationHead

import gpu_utils


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def has_non_finite_tensors(*tensors):
    for tensor in tensors:
        if tensor is None:
            continue
        if isinstance(tensor, torch.Tensor):
            if not torch.isfinite(tensor).all().item():
                return True
        elif isinstance(tensor, dict):
            for value in tensor.values():
                if has_non_finite_tensors(value):
                    return True
        elif isinstance(tensor, (list, tuple)):
            for value in tensor:
                if has_non_finite_tensors(value):
                    return True
    return False


def increment_path(path, exist_ok=False):
    path = Path(path)
    if exist_ok or not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return path
    for i in range(2, 9999):
        p = Path(f"{path}{i}")
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
            return p
    raise RuntimeError(f"Could not create unique output directory from: {path}")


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


class FusionFCOSDataset(Dataset):
    """
    Dataset that returns:
      image: torch.float32 tensor [3,H,W] for RGB or [4,H,W] for RGB+IR fusion
      target: torchvision detection target dict
    """

    def __init__(self, images_dir, names, img_size=640, augment=False, modality="nir"):
        # Vehicle dataset: rgb/{split}/{cond}/image/{scene}/frame.png
        # NIR:           nir/{split}/{cond}/image/{scene}/frame.png
        # Label:         rgb/{split}/{cond}/labels/{scene}/frame.txt
        _DATASET_ROOT = Path("/home/faculty1/Sourabh/vehicle/dataset")
        images_dir = Path(images_dir)
        parts = images_dir.parts
        split = "train" if "train" in parts else "test"
        self.rgb_base = _DATASET_ROOT / "rgb" / split
        self.nir_base = _DATASET_ROOT / "nir" / split
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.names = names
        self.nc = len(names)
        self.modality = str(modality).lower()
        if self.modality not in {"rgb", "rgb_ir"}:
            raise ValueError(f"Unsupported modality: {modality}")

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.image_files = sorted(p for p in self.rgb_base.rglob("*") if p.suffix.lower() in exts)
        if not self.image_files:
            raise RuntimeError(f"No images found under {{self.rgb_base}}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, img_path in enumerate(self.image_files):
            # Resolve NIR: replace rgb_base → nir_base (same relative path)
            rel = img_path.relative_to(self.rgb_base)
            ir_path = self.nir_base / rel
            # Resolve label: replace /image/ → /labels/ in relative path, .txt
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
        xc = labels[:, 1]
        yc = labels[:, 2]
        bw = labels[:, 3]
        bh = labels[:, 4]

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
        s = self.samples[idx]
        rgb = cv2.imread(str(s["img_path"]), cv2.IMREAD_COLOR)
        if rgb is None:
            raise RuntimeError(f"RGB image not found/readable: {s['img_path']}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        ir = cv2.imread(str(s["ir_path"]), cv2.IMREAD_GRAYSCALE)
        if ir is None:
            raise RuntimeError(f"IR image not found/readable: {s['ir_path']}")
        if ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        if self.img_size > 0 and (rgb.shape[0] != self.img_size or rgb.shape[1] != self.img_size):
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            ir = cv2.resize(ir, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        h, w = rgb.shape[:2]
        if self.modality == "rgb_ir":
            fused = np.dstack([rgb, ir]).astype(np.float32) / 255.0
            image = torch.from_numpy(fused).permute(2, 0, 1).contiguous()
        else:
            image = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()

        boxes_np, cls_np = self._xywhn_to_xyxy(s["labels"], w, h)
        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            if len(boxes_np):
                x1 = boxes_np[:, 0].copy()
                x2 = boxes_np[:, 2].copy()
                boxes_np[:, 0] = w - x2
                boxes_np[:, 2] = w - x1

        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        # Torchvision detection models expect labels in [1..num_classes], 0 is background.
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else torch.zeros(0, dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(s["index"])], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return image, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_minority_sampler(dataset, class_counts, power=1.0, max_weight=8.0):
    """
    Build a weighted sampler that oversamples images containing minority classes.
    Returns (sampler, sample_weights, class_weights) or (None, ... ) when not needed.
    """
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    nonzero = counts > 0
    if nonzero.sum() < 2:
        sample_weights = np.ones(len(dataset), dtype=np.float64)
        class_weights = {int(i): 1.0 for i in range(len(counts))}
        return None, sample_weights, class_weights

    power = max(float(power), 0.0)
    max_weight = max(float(max_weight), 1.0)
    ref = float(counts[nonzero].max())
    class_weights_arr = np.ones_like(counts, dtype=np.float64)
    class_weights_arr[nonzero] = np.power(ref / counts[nonzero], power)
    class_weights_arr = np.clip(class_weights_arr, 1.0, max_weight)

    sample_weights = np.ones(len(dataset), dtype=np.float64)
    for i, s in enumerate(dataset.samples):
        labels = s.get("labels", np.zeros((0, 5), dtype=np.float32))
        if labels.size == 0:
            continue
        cls_ids = labels[:, 0].astype(np.int64)
        cls_ids = cls_ids[(cls_ids >= 0) & (cls_ids < dataset.nc)]
        if cls_ids.size == 0:
            continue
        sample_weights[i] = float(class_weights_arr[np.unique(cls_ids)].max())

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
    class_weights = {int(i): float(class_weights_arr[i]) for i in range(len(class_weights_arr))}
    return sampler, sample_weights, class_weights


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


def compute_pr_metrics(pred_store, gt_store, nc, conf_thres=0.5, iou_thres=0.5):
    per_class = {}
    all_tp = all_fp = all_fn = 0
    all_ids = sorted(set(pred_store.keys()) | set(gt_store.keys()))

    for cls0 in range(nc):
        cls_label = cls0 + 1
        tp = fp = fn = 0
        for image_id in all_ids:
            p = pred_store.get(image_id, {})
            g = gt_store.get(image_id, {})
            p_boxes = p.get("boxes", np.zeros((0, 4), dtype=np.float32))
            p_scores = p.get("scores", np.zeros((0,), dtype=np.float32))
            p_labels = p.get("labels", np.zeros((0,), dtype=np.int64))
            g_boxes = g.get("boxes", np.zeros((0, 4), dtype=np.float32))
            g_labels = g.get("labels", np.zeros((0,), dtype=np.int64))

            pred_mask = (p_labels == cls_label) & (p_scores >= conf_thres)
            gt_mask = g_labels == cls_label
            preds = p_boxes[pred_mask]
            scores = p_scores[pred_mask]
            gts = g_boxes[gt_mask]

            if len(preds):
                order = np.argsort(-scores)
                preds = preds[order]

            matched = np.zeros((len(gts),), dtype=bool)
            if len(preds):
                ious = box_iou_np(preds, gts) if len(gts) else np.zeros((len(preds), 0), dtype=np.float32)
                for i in range(len(preds)):
                    if len(gts) == 0:
                        fp += 1
                        continue
                    best_j = int(np.argmax(ious[i])) if ious.shape[1] else -1
                    best_iou = float(ious[i, best_j]) if best_j >= 0 else 0.0
                    if best_j >= 0 and best_iou >= iou_thres and not matched[best_j]:
                        matched[best_j] = True
                        tp += 1
                    else:
                        fp += 1
            fn += int((~matched).sum())

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class[cls0] = {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}
        all_tp += tp
        all_fp += fp
        all_fn += fn

    p = all_tp / max(all_tp + all_fp, 1)
    r = all_tp / max(all_tp + all_fn, 1)
    return p, r, per_class


def coco_eval_from_dicts(images, annotations, categories, detections):
    if len(images) == 0:
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "mar100": 0.0,
            "per_class_ap50": {},
            "per_class_ap50_95": {},
        }

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "info": {},
        "licenses": [],
    }
    coco_gt.createIndex()

    if len(detections) == 0:
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "mar100": 0.0,
            "per_class_ap50": {i: 0.0 for i in range(len(categories))},
            "per_class_ap50_95": {i: 0.0 for i in range(len(categories))},
        }

    coco_dt = coco_gt.loadRes(detections)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    precision = coco_eval.eval["precision"]  # [TxRxKxAxM]
    per_class_ap50 = {}
    per_class_ap = {}
    for k in range(precision.shape[2]):
        p50 = precision[0, :, k, 0, -1]
        p50 = p50[p50 > -1]
        per_class_ap50[k] = float(p50.mean()) if len(p50) else 0.0

        p_all = precision[:, :, k, 0, -1]
        p_all = p_all[p_all > -1]
        per_class_ap[k] = float(p_all.mean()) if len(p_all) else 0.0

    return {
        "map50_95": float(stats[0]),
        "map50": float(stats[1]),
        "map75": float(stats[2]),
        "mar100": float(stats[8]),
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap,
    }


def evaluate_model(
    model,
    dataloader,
    device,
    names,
    pr_conf=0.5,
    coco_conf=0.001,
):
    model.eval()

    pred_store = {}
    gt_store = {}
    images_coco = []
    annotations_coco = []
    detections_coco = []
    categories_coco = [{"id": i + 1, "name": names[i]} for i in sorted(names)]
    image_seen = set()
    ann_id = 1

    with torch.no_grad():
        for images, targets in dataloader:
            images_dev = [img.to(device) for img in images]
            outputs = model(images_dev)
            outputs = [{k: v.detach().cpu() for k, v in o.items()} for o in outputs]

            for img_t, tgt, out in zip(images, targets, outputs):
                image_id = int(tgt["image_id"].item())
                h, w = int(img_t.shape[1]), int(img_t.shape[2])
                if image_id not in image_seen:
                    images_coco.append({"id": image_id, "file_name": str(image_id), "width": w, "height": h})
                    image_seen.add(image_id)

                gt_boxes = tgt["boxes"].cpu().numpy().astype(np.float32)
                gt_labels = tgt["labels"].cpu().numpy().astype(np.int64)
                gt_store[image_id] = {"boxes": gt_boxes, "labels": gt_labels}
                for box, label in zip(gt_boxes, gt_labels):
                    x1, y1, x2, y2 = box.tolist()
                    bw = max(0.0, x2 - x1)
                    bh = max(0.0, y2 - y1)
                    annotations_coco.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [float(x1), float(y1), float(bw), float(bh)],
                            "area": float(bw * bh),
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1

                p_boxes = out["boxes"].cpu().numpy().astype(np.float32)
                p_scores = out["scores"].cpu().numpy().astype(np.float32)
                p_labels = out["labels"].cpu().numpy().astype(np.int64)
                pred_store[image_id] = {"boxes": p_boxes, "scores": p_scores, "labels": p_labels}

                for box, score, label in zip(p_boxes, p_scores, p_labels):
                    if float(score) < float(coco_conf):
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    bw = max(0.0, x2 - x1)
                    bh = max(0.0, y2 - y1)
                    detections_coco.append(
                        {
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [float(x1), float(y1), float(bw), float(bh)],
                            "score": float(score),
                        }
                    )

    p, r, pr_per_class = compute_pr_metrics(pred_store, gt_store, nc=len(names), conf_thres=pr_conf, iou_thres=0.5)
    coco_metrics = coco_eval_from_dicts(images_coco, annotations_coco, categories_coco, detections_coco)

    per_class = {}
    for cls0 in sorted(names):
        pr = pr_per_class.get(cls0, {"precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0})
        ap50 = coco_metrics["per_class_ap50"].get(cls0, 0.0)
        ap = coco_metrics["per_class_ap50_95"].get(cls0, 0.0)
        per_class[cls0] = {
            "name": names[cls0],
            "precision": float(pr["precision"]),
            "recall": float(pr["recall"]),
            "ap50": float(ap50),
            "ap50_95": float(ap),
            "tp": int(pr["tp"]),
            "fp": int(pr["fp"]),
            "fn": int(pr["fn"]),
        }

    return {
        "precision": float(p),
        "recall": float(r),
        "map50": float(coco_metrics["map50"]),
        "map50_95": float(coco_metrics["map50_95"]),
        "mar100": float(coco_metrics["mar100"]),
        "per_class": per_class,
    }


def fitness_from_metrics(metrics, fitness_weights):
    arr = np.array(
        [
            float(metrics["precision"]),
            float(metrics["recall"]),
            float(metrics["map50"]),
            float(metrics["map50_95"]),
        ],
        dtype=np.float32,
    )
    fw = np.asarray(fitness_weights, dtype=np.float32).reshape(-1)
    fw = fw / max(float(fw.sum()), 1e-9)
    return float(np.dot(arr, fw))


def apply_guard_penalty(fitness, metrics, guard_class_id=None, guard_floor=0.0, guard_penalty=0.0):
    if guard_class_id is None or guard_floor <= 0:
        return float(fitness), None, 0.0
    cls = int(guard_class_id)
    cls_metrics = metrics["per_class"].get(cls, {})
    recall = float(cls_metrics.get("recall", 0.0))
    if recall < float(guard_floor):
        gap = float(guard_floor) - recall
        penalty = float(guard_penalty) * gap
        return float(fitness) - penalty, recall, penalty
    return float(fitness), recall, 0.0


def patch_first_conv_to_input_channels(model, in_channels):
    conv = model.backbone.body.conv1
    if conv.in_channels == in_channels:
        return
    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        if in_channels == 4 and conv.in_channels == 3:
            new_conv.weight[:, :3] = conv.weight.clone()
            new_conv.weight[:, 3:4] = conv.weight.mean(dim=1, keepdim=True)
        elif in_channels == 3 and conv.in_channels == 4:
            new_conv.weight.copy_(conv.weight[:, :3])
        else:
            new_conv.weight.copy_(conv.weight[:, : min(in_channels, conv.in_channels)])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    model.backbone.body.conv1 = new_conv


def set_backbone_trainable(model, trainable=True):
    for p in model.backbone.parameters():
        p.requires_grad = bool(trainable)


def build_model(nc, img_size=640, pretrained=True, modality="rgb"):
    if modality == "rgb_ir":
        image_mean = [0.5099, 0.5172, 0.4905, 0.3153]
        image_std = [0.2525, 0.2566, 0.2856, 0.0451]
        in_channels = 4
    else:
        image_mean = [0.485, 0.456, 0.406]
        image_std = [0.229, 0.224, 0.225]
        in_channels = 3

    weights = FCOS_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    try:
        model = fcos_resnet50_fpn(
            weights=weights,
            min_size=img_size,
            max_size=img_size,
            image_mean=image_mean,
            image_std=image_std,
        )
    except Exception as e:
        if not pretrained:
            raise
        print(f"Warning: failed to load pretrained FCOS weights ({e}). Falling back to random init.")
        model = fcos_resnet50_fpn(
            weights=None,
            min_size=img_size,
            max_size=img_size,
            image_mean=image_mean,
            image_std=image_std,
        )

    patch_first_conv_to_input_channels(model, in_channels)
    in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = FCOSClassificationHead(in_channels, num_anchors, nc + 1)
    return model


def load_checkpoint(model, optimizer, scheduler, ckpt_path, device):
    if not ckpt_path:
        return 0, float("-inf")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and "model" in obj:
        model.load_state_dict(obj["model"], strict=False)
        if optimizer is not None and "optimizer" in obj:
            optimizer.load_state_dict(obj["optimizer"])
        if scheduler is not None and "scheduler" in obj:
            scheduler.load_state_dict(obj["scheduler"])
        start_epoch = int(obj.get("epoch", -1)) + 1
        best_fitness = float(obj.get("best_fitness", float("-inf")))
        return start_epoch, best_fitness
    # Raw state_dict fallback
    model.load_state_dict(obj, strict=False)
    return 0, float("-inf")


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_fitness, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_fitness": float(best_fitness),
        "metrics": metrics,
        "timestamp": time.time(),
    }
    torch.save(payload, path)


def format_per_class(per_class):
    parts = []
    for cls0 in sorted(per_class):
        m = per_class[cls0]
        parts.append(
            f"{m['name']}(P={m['precision']:.3f}, R={m['recall']:.3f}, "
            f"mAP50={m['ap50']:.3f})"
        )
    return " | ".join(parts)


def train(args):
    set_seed(args.seed)
    data = load_data_yaml(args.data)
    names = data["names"]
    nc = data["nc"]
    args.patience = max(int(args.patience), 0)
    args.min_epochs = max(1, min(int(args.min_epochs), int(args.epochs)))
    args.pr_conf = float(np.clip(float(args.pr_conf), 0.0, 1.0))
    args.coco_conf = max(float(args.coco_conf), 0.0)
    args.oversample_power = max(float(args.oversample_power), 0.0)
    args.oversample_max_weight = max(float(args.oversample_max_weight), 1.0)

    _dev = args.device
    if _dev and _dev.isdigit():
        _dev = f"cuda:{_dev}"
    device = torch.device(_dev if _dev else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    gpu_utils.setup_gpu(device)

    train_ds = FusionFCOSDataset(data["train_images"], names, img_size=args.img_size, augment=True, modality=args.modality)
    val_ds = FusionFCOSDataset(data["val_images"], names, img_size=args.img_size, augment=False, modality=args.modality)
    print(f"Train images: {len(train_ds)}  Val images: {len(val_ds)}")

    class_counts = train_ds.class_counts.astype(np.int64)
    print("Class counts:", ", ".join(f"{names[i]}={int(class_counts[i])}" for i in sorted(names)))

    train_sampler = None
    if args.oversample_minority:
        train_sampler, sample_weights, class_weights = build_minority_sampler(
            train_ds,
            class_counts=class_counts,
            power=args.oversample_power,
            max_weight=args.oversample_max_weight,
        )
        if train_sampler is not None:
            print(
                "Minority oversampling enabled:",
                ", ".join(f"{names[i]}x{class_weights[i]:.2f}" for i in sorted(names)),
            )
            print(
                "  Sample-weight range:",
                f"min={float(sample_weights.min()):.2f}, "
                f"max={float(sample_weights.max()):.2f}, "
                f"mean={float(sample_weights.mean()):.2f}",
            )
        else:
            print("Minority oversampling skipped: not enough non-empty classes to rebalance.")
    else:
        print("Minority oversampling disabled.")

    _pin = device.type == "cuda"
    _persist = args.workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=_pin,
        persistent_workers=_persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size // 2),
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=_pin,
        persistent_workers=_persist,
    )

    model = build_model(nc=nc, img_size=args.img_size, pretrained=args.pretrained, modality=args.modality)
    model.to(device)
    gpu_utils.vram_report(model, device, label="model loaded")

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    start_epoch, loaded_best = load_checkpoint(model, optimizer, scheduler, args.weights, device)
    best_fitness = float(loaded_best)
    # AMP: GradScaler keeps FP16 backward numerically stable
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    save_dir = increment_path(Path(args.project) / args.name, exist_ok=args.exist_ok)
    metrics_csv = save_dir / "fcos_train_metrics.csv"
    print(f"Run dir: {save_dir}")
    print(f"Metrics CSV: {metrics_csv}")

    guard_class_id = args.guard_class_id
    if guard_class_id is None and args.auto_guard_minority and nc > 1:
        nonzero = np.where(class_counts > 0)[0]
        if len(nonzero) > 1:
            guard_class_id = int(nonzero[np.argmin(class_counts[nonzero])])
            print(
                f"Auto-selected guard class: {names[guard_class_id]} "
                f"(id={guard_class_id}, count={int(class_counts[guard_class_id])})"
            )
    if guard_class_id is not None and args.guard_class_recall_floor > 0:
        print(
            f"Guard enabled: class={names.get(guard_class_id, guard_class_id)} "
            f"(id={guard_class_id}), floor={args.guard_class_recall_floor:.3f}, "
            f"penalty={args.guard_class_penalty:.3f}"
        )
    else:
        print("Guard disabled.")
    print(f"Eval config: pr_conf={args.pr_conf:.3f}, coco_conf={args.coco_conf:.4f}")
    print(f"Early-stop config: min_epochs={args.min_epochs}, patience={args.patience}")

    best_metrics = None
    best_epoch = -1
    no_improve = 0
    best_ckpt = Path(args.best_ckpt)
    last_ckpt = Path(args.last_ckpt)
    run_best_ckpt = save_dir / "fcos_best.pt"
    run_last_ckpt = save_dir / "fcos_last.pt"

    with open(metrics_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "precision",
                "recall",
                "map50",
                "map50_95",
                "fitness",
                "lr",
            ]
        )

        if args.eval_initial:
            init_metrics = evaluate_model(
                model=model,
                dataloader=val_loader,
                device=device,
                names=names,
                pr_conf=args.pr_conf,
                coco_conf=args.coco_conf,
            )
            init_fitness = fitness_from_metrics(init_metrics, args.fitness_weights)
            init_fitness, guard_recall, guard_pen = apply_guard_penalty(
                init_fitness,
                init_metrics,
                guard_class_id=guard_class_id,
                guard_floor=args.guard_class_recall_floor,
                guard_penalty=args.guard_class_penalty,
            )
            if guard_pen > 0:
                print(
                    f"Initial checkpoint guard penalty ({names[guard_class_id]} recall={guard_recall:.3f} "
                    f"< {args.guard_class_recall_floor:.3f}): -{guard_pen:.4f}"
                )
            best_fitness = init_fitness
            best_metrics = init_metrics
            best_epoch = start_epoch
            save_checkpoint(best_ckpt, model, optimizer, scheduler, epoch=start_epoch - 1, best_fitness=best_fitness, metrics=init_metrics)
            save_checkpoint(run_best_ckpt, model, optimizer, scheduler, epoch=start_epoch - 1, best_fitness=best_fitness, metrics=init_metrics)
            print(
                f"Initial baseline: P={init_metrics['precision']:.4f}, R={init_metrics['recall']:.4f}, "
                f"mAP@0.5={init_metrics['map50']:.4f}, mAP@0.5:0.95={init_metrics['map50_95']:.4f}, "
                f"fitness={best_fitness:.4f}"
            )
            print(f"  Initial per-class: {format_per_class(init_metrics['per_class'])}")

        for epoch in range(start_epoch, args.epochs):
            freeze_now = epoch < args.freeze_backbone_epochs
            set_backbone_trainable(model, trainable=not freeze_now)
            if freeze_now:
                print(f"Epoch {epoch + 1}: backbone frozen (head-only warm start)")
            elif epoch == args.freeze_backbone_epochs:
                print(f"Epoch {epoch + 1}: backbone unfrozen (full fine-tuning)")

            model.train()
            running_loss = 0.0
            valid_batches = 0
            nb = len(train_loader)
            for i, (images, targets) in enumerate(train_loader):
                prev_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                images  = [img.to(device, non_blocking=True) for img in images]
                targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

                with torch.autocast("cuda", enabled=device.type == "cuda"):
                    loss_dict = model(images, targets)
                    loss = sum(loss for loss in loss_dict.values())

                loss_value = float(loss.detach().float().cpu().item())
                if not math.isfinite(loss_value) or has_non_finite_tensors(loss, loss_dict):
                    print(
                        f"WARNING: non-finite loss ({loss_value:.4f}) at batch {i}; restoring previous model state and reducing LR."
                    )
                    model.load_state_dict(prev_state, strict=False)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = max(param_group["lr"] * 0.1, 1e-6)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                running_loss += loss_value
                valid_batches += 1

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()

                if i % args.log_interval == 0:
                    print(f"Epoch {epoch + 1}/{args.epochs}, Batch {i}/{nb}, Loss: {loss_value:.4f}")

            scheduler.step()
            train_loss = running_loss / max(valid_batches, 1)

            metrics = evaluate_model(
                model=model,
                dataloader=val_loader,
                device=device,
                names=names,
                pr_conf=args.pr_conf,
                coco_conf=args.coco_conf,
            )
            fitness = fitness_from_metrics(metrics, args.fitness_weights)
            fitness, guard_recall, guard_pen = apply_guard_penalty(
                fitness,
                metrics,
                guard_class_id=guard_class_id,
                guard_floor=args.guard_class_recall_floor,
                guard_penalty=args.guard_class_penalty,
            )
            if guard_pen > 0:
                print(
                    f"  Guard penalty applied ({names[guard_class_id]} recall={guard_recall:.3f} "
                    f"< {args.guard_class_recall_floor:.3f}): -{guard_pen:.4f} fitness"
                )

            lr = float(optimizer.param_groups[0]["lr"])
            save_checkpoint(last_ckpt, model, optimizer, scheduler, epoch=epoch, best_fitness=best_fitness, metrics=metrics)
            save_checkpoint(run_last_ckpt, model, optimizer, scheduler, epoch=epoch, best_fitness=best_fitness, metrics=metrics)

            print(
                f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, "
                f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, "
                f"mAP@0.5={metrics['map50']:.4f}, mAP@0.5:0.95={metrics['map50_95']:.4f}"
            )
            print(f"  Per-class: {format_per_class(metrics['per_class'])}")
            gpu_utils.vram_report(model, device, label=f"epoch {epoch + 1}")

            writer.writerow(
                [
                    epoch + 1,
                    f"{train_loss:.6f}",
                    f"{metrics['precision']:.6f}",
                    f"{metrics['recall']:.6f}",
                    f"{metrics['map50']:.6f}",
                    f"{metrics['map50_95']:.6f}",
                    f"{fitness:.6f}",
                    f"{lr:.10f}",
                ]
            )
            f.flush()

            if fitness > best_fitness:
                best_fitness = float(fitness)
                best_epoch = epoch + 1
                best_metrics = metrics
                save_checkpoint(best_ckpt, model, optimizer, scheduler, epoch=epoch, best_fitness=best_fitness, metrics=metrics)
                save_checkpoint(run_best_ckpt, model, optimizer, scheduler, epoch=epoch, best_fitness=best_fitness, metrics=metrics)
                print("Best model saved.")
                no_improve = 0
            else:
                no_improve += 1
                if args.patience > 0 and (epoch + 1) >= args.min_epochs and no_improve >= args.patience:
                    print(
                        f"Early stopping at epoch {epoch + 1}: no fitness improvement in "
                        f"{args.patience} consecutive epochs."
                    )
                    break

    if args.restore_best_at_end and best_ckpt.exists():
        shutil.copy2(best_ckpt, last_ckpt)
        shutil.copy2(best_ckpt, run_last_ckpt)
        print("Restored best checkpoint into last checkpoint path(s).")

    if best_metrics is not None:
        print(
            f"Best epoch {best_epoch}: P={best_metrics['precision']:.4f}, R={best_metrics['recall']:.4f}, "
            f"mAP@0.5={best_metrics['map50']:.4f}, mAP@0.5:0.95={best_metrics['map50_95']:.4f}, "
            f"fitness={best_fitness:.4f}"
        )
        print(f"  Best per-class: {format_per_class(best_metrics['per_class'])}")
    print(f"Best checkpoint: {best_ckpt}")
    print("Training complete.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/data.yaml")
    parser.add_argument("--weights", type=str, default="", help="optional checkpoint to resume/fine-tune from")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16, help="16 fits A5000 32GB at 640px")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)

    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--step-size", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.1)

    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="early-stop patience (0 disables early stopping for fixed-epoch benchmarking)",
    )
    parser.add_argument("--min-epochs", type=int, default=20, help="minimum epochs before early stopping can trigger")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--modality", type=str, default="rgb", choices=["rgb", "rgb_ir"], help="rgb uses 3-channel images; rgb_ir uses RGB+IR fusion")

    parser.add_argument(
        "--pr-conf",
        type=float,
        default=0.5,
        help="conf threshold for P/R computation (lower tends to improve recall)",
    )
    parser.add_argument("--coco-conf", type=float, default=0.001, help="conf threshold for COCO detections")
    parser.add_argument(
        "--fitness-weights",
        type=float,
        nargs=4,
        default=[0.0, 0.0, 0.0, 1.0],
        metavar=("P", "R", "mAP50", "mAP50_95"),
    )

    parser.add_argument("--guard-class-id", type=int, default=None, help="0-based class id to guard")
    parser.add_argument("--guard-class-recall-floor", type=float, default=0.0)
    parser.add_argument("--guard-class-penalty", type=float, default=0.0)
    parser.add_argument("--auto-guard-minority", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--oversample-minority", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--oversample-power", type=float, default=1.0, help="inverse-frequency oversampling strength")
    parser.add_argument("--oversample-max-weight", type=float, default=8.0, help="cap for per-sample oversampling weight")

    parser.add_argument("--eval-initial", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--project", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate/fcos_nir")
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--exist-ok", action="store_true", default=True)
    parser.add_argument("--best-ckpt", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate/fcos_nir/fcos_best.pt")
    parser.add_argument("--last-ckpt", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate/fcos_nir/fcos_last.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
