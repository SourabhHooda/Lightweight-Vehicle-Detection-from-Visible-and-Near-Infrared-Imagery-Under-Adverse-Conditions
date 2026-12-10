#!/usr/bin/env python3
"""
Stage 2 input-level (early) fusion: Deformable DETR on RGB+NIR concatenated
as a single 4-channel input.

Unlike the old version of this script (which trained separate 3-channel RGB
and IR/NIR models one after another, no channel concatenation at all), this
trains one model whose first conv layer accepts 4 channels: RGB (3) dstacked
with grayscale NIR (1). The fusion dataset/model-patching recipe is ported
from the already-validated `stage1_separate/train_def_detr.py` (`--modality
fusion`); the LR warmup + cosine schedule, differential backbone/head LR,
gradient accumulation, and extra augmentation from the previous version of
this script are kept.

Note: batch-size=16 was requested but confirmed (smoke-tested directly) to
OOM this model on this 32GB GPU at 640px, consuming ~29GB before crashing —
same ceiling already documented for the single-modality stage1 script
(batch=8 confirmed working there). Defaults here are batch-size=8 with
accum-steps=2, giving the same effective batch of 16 via gradient
accumulation (confirmed to fit in ~20GB reserved) without changing the
requested effective batch size.

Usage:
  python train_def_detr_rgb_ir.py --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import csv
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

import gpu_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_names(names_raw):
    if isinstance(names_raw, dict):
        return {int(k): str(v) for k, v in sorted((int(k), str(v)) for k, v in names_raw.items())}
    if isinstance(names_raw, list):
        return {i: str(v) for i, v in enumerate(names_raw)}
    raise ValueError("Unsupported `names` format")


def resolve_path(root, p):
    p = Path(p)
    return p if p.is_absolute() else (root / p).resolve()


def load_data_yaml(data_yaml):
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("path", Path(data_yaml).parent)).resolve()
    names = parse_names(cfg["names"])
    return {
        "root": root,
        "names": names,
        "nc": len(names),
        "train_images": resolve_path(root, cfg["train"]),
        "val_images":   resolve_path(root, cfg.get("val") or cfg.get("test")),
    }


def read_label_file(label_path):
    if not label_path.exists() or label_path.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                rows.append([float(x) for x in parts[:5]])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def _to_float01(arr):
    arr = arr.astype(np.float32)
    mx = arr.max() if arr.size else 0.0
    if mx > 1.0:
        arr = arr / (255.0 if mx <= 255 else 65535.0)
    return np.clip(arr, 0.0, 1.0)


# ── Dataset: true 4-channel RGB+NIR early fusion ──────────────────────────────

class FusionDeformableDETRDataset(Dataset):
    """Pairs each RGB image under `dataset/rgb/<split>/...` with the NIR image
    at the same relative path under `dataset/nir/<split>/...` and returns a
    4-channel [R,G,B,NIR] tensor in [0,1] (optionally normalized)."""

    def __init__(self, rgb_images_dir, names, img_size=640, augment=False,
                 normalize=True, mean=None, std=None, dataset_root=None):
        dataset_root = Path(dataset_root or "/home/faculty1/Sourabh/vehicle/dataset")
        rgb_images_dir = Path(rgb_images_dir)
        split = "train" if "train" in rgb_images_dir.parts else "test"

        self.rgb_base  = dataset_root / "rgb" / split
        self.nir_base  = dataset_root / "nir" / split
        self.img_size  = int(img_size)
        self.augment   = bool(augment)
        self.normalize = bool(normalize)
        self.names     = names
        self.nc        = len(names)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std  = torch.as_tensor(std,  dtype=torch.float32).view(-1, 1, 1)

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self.image_files = sorted(p for p in self.rgb_base.rglob("*") if p.suffix.lower() in exts)
        if not self.image_files:
            raise RuntimeError(f"No images found under {self.rgb_base}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, img_path in enumerate(self.image_files):
            rel = img_path.relative_to(self.rgb_base)
            ir_path = self.nir_base / rel

            rel_parts = list(rel.parts)
            if "image" in rel_parts:
                rel_parts[rel_parts.index("image")] = "labels"
            label_path = (self.rgb_base / Path(*rel_parts)).with_suffix(".txt")

            labels = read_label_file(label_path)
            if len(labels):
                ids = labels[:, 0].astype(np.int64)
                ids = ids[(ids >= 0) & (ids < self.nc)]
                if len(ids):
                    self.class_counts += np.bincount(ids, minlength=self.nc)
            self.samples.append({"index": idx, "img_path": img_path, "ir_path": ir_path,
                                  "label_path": label_path, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def _xywhn_to_xyxy(self, labels, w, h):
        if labels.size == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        cls = labels[:, 0].astype(np.int64)
        xc, yc, bw, bh = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
        x1 = np.clip((xc - bw / 2) * w, 0, w - 1)
        y1 = np.clip((yc - bh / 2) * h, 0, h - 1)
        x2 = np.clip((xc + bw / 2) * w, 0, w - 1)
        y2 = np.clip((yc + bh / 2) * h, 0, h - 1)
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) \
                & (cls >= 0) & (cls < self.nc)
        return boxes[valid], cls[valid]

    def __getitem__(self, idx):
        s = self.samples[idx]

        rgb = cv2.imread(str(s["img_path"]), cv2.IMREAD_COLOR)
        if rgb is None:
            raise RuntimeError(f"RGB image not found/readable: {s['img_path']}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        ir = cv2.imread(str(s["ir_path"]), cv2.IMREAD_UNCHANGED)
        if ir is None:
            raise RuntimeError(f"NIR image not found/readable: {s['ir_path']}")
        if ir.ndim == 3:
            ir = cv2.cvtColor(ir[:, :, :3], cv2.COLOR_BGR2GRAY)

        if ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        rgb = _to_float01(rgb)
        ir  = _to_float01(ir)

        if self.img_size > 0 and (rgb.shape[0] != self.img_size or rgb.shape[1] != self.img_size):
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            ir  = cv2.resize(ir,  (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        img = np.dstack([rgb, ir]).astype(np.float32)  # HWC, 4 channels, [0,1]
        h, w = img.shape[:2]
        boxes_np, cls_np = self._xywhn_to_xyxy(s["labels"], w, h)

        if self.augment:
            # Horizontal flip
            if random.random() < 0.5:
                img = img[:, ::-1, :].copy()
                if len(boxes_np):
                    x1 = boxes_np[:, 0].copy()
                    x2 = boxes_np[:, 2].copy()
                    boxes_np[:, 0] = w - x2
                    boxes_np[:, 2] = w - x1

            # Scale jitter (random crop + resize back), applied identically to RGB+NIR
            if random.random() < 0.3:
                scale = random.uniform(0.7, 1.0)
                ch, cw = int(h * scale), int(w * scale)
                y0 = random.randint(0, h - ch)
                x0 = random.randint(0, w - cw)
                img = cv2.resize(img[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_LINEAR)
                if len(boxes_np):
                    boxes_np[:, 0] = np.clip((boxes_np[:, 0] - x0) / scale, 0, w - 1)
                    boxes_np[:, 1] = np.clip((boxes_np[:, 1] - y0) / scale, 0, h - 1)
                    boxes_np[:, 2] = np.clip((boxes_np[:, 2] - x0) / scale, 0, w - 1)
                    boxes_np[:, 3] = np.clip((boxes_np[:, 3] - y0) / scale, 0, h - 1)
                    valid = (boxes_np[:, 2] > boxes_np[:, 0]) & (boxes_np[:, 3] > boxes_np[:, 1])
                    boxes_np, cls_np = boxes_np[valid], cls_np[valid]

            # Colour jitter on the RGB channels only — leave the NIR channel untouched
            if random.random() < 0.5:
                img[..., :3] = img[..., :3] * random.uniform(0.7, 1.3)
                img[..., :3] = np.clip(img[..., :3] + random.uniform(-0.1, 0.1), 0.0, 1.0)

        image = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        if self.normalize:
            image = (image - self.mean) / self.std

        boxes  = torch.as_tensor(boxes_np, dtype=torch.float32)
        # labels stored as 1..nc (shifted +1 so 0 can be "background" / no-object)
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)
        area   = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                  if len(boxes) else torch.zeros(0))
        target = {
            "boxes":    boxes,
            "labels":   labels,
            "image_id": torch.tensor([int(s["index"])], dtype=torch.int64),
            "area":     area,
            "iscrowd":  torch.zeros(len(labels), dtype=torch.int64),
        }
        return image, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


# ── Helper: XYXY ↔ CxCyWH normalised ─────────────────────────────────────────

def _xyxy_to_cxcywh_norm(boxes_xyxy, h, w):
    x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack([cx, cy, bw, bh], dim=-1)


def _pred_boxes_to_xyxy_abs(pred_boxes_cxcywh, h, w):
    cx, cy, bw, bh = pred_boxes_cxcywh.unbind(-1)
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


# ── Metrics ───────────────────────────────────────────────────────────────────

def box_iou_np(boxes1, boxes2):
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[:, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter + 1e-9
    return inter / union


def compute_pr_metrics(pred_store, gt_store, nc, conf_thres=0.05, iou_thres=0.5):
    per_class = {}
    all_tp = all_fp = all_fn = 0
    all_ids = sorted(set(pred_store) | set(gt_store))

    for cls0 in range(nc):
        cls_label = cls0 + 1
        tp = fp = fn = 0
        for image_id in all_ids:
            p = pred_store.get(image_id, {})
            g = gt_store.get(image_id, {})
            p_boxes  = p.get("boxes",  np.zeros((0, 4), np.float32))
            p_scores = p.get("scores", np.zeros((0,),   np.float32))
            p_labels = p.get("labels", np.zeros((0,),   np.int64))
            g_boxes  = g.get("boxes",  np.zeros((0, 4), np.float32))
            g_labels = g.get("labels", np.zeros((0,),   np.int64))

            pred_mask = (p_labels == cls_label) & (p_scores >= conf_thres)
            gt_mask   = g_labels == cls_label
            preds = p_boxes[pred_mask]
            gts   = g_boxes[gt_mask]
            scores = p_scores[pred_mask]

            if len(preds):
                preds = preds[np.argsort(-scores)]

            matched = np.zeros(len(gts), dtype=bool)
            if len(preds):
                ious = box_iou_np(preds, gts) if len(gts) else np.zeros((len(preds), 0))
                for i in range(len(preds)):
                    if not len(gts):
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

        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        per_class[cls0] = {"precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}
        all_tp += tp; all_fp += fp; all_fn += fn

    p = all_tp / max(all_tp + all_fp, 1)
    r = all_tp / max(all_tp + all_fn, 1)
    return p, r, per_class


def coco_eval_from_dicts(images, annotations, categories, detections):
    empty = {"map50_95": 0.0, "map50": 0.0, "map75": 0.0, "mar100": 0.0,
             "per_class_ap50": {}, "per_class_ap50_95": {}}
    if not images:
        return empty

    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "annotations": annotations,
                       "categories": categories, "info": {}, "licenses": []}
    coco_gt.createIndex()

    if not detections:
        empty["per_class_ap50"]    = {i: 0.0 for i in range(len(categories))}
        empty["per_class_ap50_95"] = {i: 0.0 for i in range(len(categories))}
        return empty

    coco_dt   = coco_gt.loadRes(detections)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats     = coco_eval.stats
    precision = coco_eval.eval["precision"]
    per_class_ap50 = {}
    per_class_ap   = {}
    for k in range(precision.shape[2]):
        p50 = precision[0, :, k, 0, -1]; p50 = p50[p50 > -1]
        per_class_ap50[k] = float(p50.mean()) if len(p50) else 0.0
        pa  = precision[:, :, k, 0, -1]; pa = pa[pa > -1]
        per_class_ap[k]   = float(pa.mean()) if len(pa) else 0.0

    return {"map50_95": float(stats[0]), "map50": float(stats[1]),
            "map75": float(stats[2]),    "mar100": float(stats[8]),
            "per_class_ap50": per_class_ap50, "per_class_ap50_95": per_class_ap}


def evaluate_model(model, dataloader, device, names, nc, pr_conf=0.05, coco_conf=0.001):
    model.eval()
    pred_store   = {}
    gt_store     = {}
    images_coco  = []
    ann_coco     = []
    det_coco     = []
    cats_coco    = [{"id": i + 1, "name": names[i]} for i in sorted(names)]
    seen         = set()
    ann_id       = 1

    with torch.no_grad():
        for images, targets in dataloader:
            pixel_values = torch.stack(images, dim=0).to(device)
            h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

            outputs = model(pixel_values=pixel_values)
            logits  = outputs.logits          # [B, Q, nc] or [B, Q, nc+1]
            pred_bx = outputs.pred_boxes      # [B, Q, 4] cx cy w h norm

            for b, tgt in enumerate(targets):
                image_id = int(tgt["image_id"].item())
                if image_id not in seen:
                    images_coco.append({"id": image_id, "file_name": str(image_id),
                                        "width": w, "height": h})
                    seen.add(image_id)

                # GT
                gt_boxes  = tgt["boxes"].cpu().numpy().astype(np.float32)
                gt_labels = tgt["labels"].cpu().numpy().astype(np.int64)
                gt_store[image_id] = {"boxes": gt_boxes, "labels": gt_labels}
                for box, lbl in zip(gt_boxes, gt_labels):
                    x1, y1, x2, y2 = box.tolist()
                    ann_coco.append({"id": ann_id, "image_id": image_id,
                                     "category_id": int(lbl),
                                     "bbox": [x1, y1, max(0., x2-x1), max(0., y2-y1)],
                                     "area": max(0., x2-x1) * max(0., y2-y1),
                                     "iscrowd": 0})
                    ann_id += 1

                # Predictions
                lg = logits[b]
                if lg.shape[-1] == nc + 1:
                    scores_per_q = F.softmax(lg, dim=-1)
                    scores, cls0 = scores_per_q[:, :-1].max(dim=-1)  # drop no-object
                else:
                    scores_per_q = torch.sigmoid(lg)
                    scores, cls0 = scores_per_q.max(dim=-1)

                # Convert predicted boxes to absolute xyxy
                bx_xyxy = _pred_boxes_to_xyxy_abs(pred_bx[b].cpu(), h, w)
                bx_np   = bx_xyxy.numpy().astype(np.float32)
                sc_np   = scores.cpu().numpy().astype(np.float32)
                lb_np   = (cls0.cpu().numpy() + 1).astype(np.int64)  # shift to 1-indexed

                # Clip boxes
                bx_np[:, 0] = np.clip(bx_np[:, 0], 0, w)
                bx_np[:, 1] = np.clip(bx_np[:, 1], 0, h)
                bx_np[:, 2] = np.clip(bx_np[:, 2], 0, w)
                bx_np[:, 3] = np.clip(bx_np[:, 3], 0, h)

                pred_store[image_id] = {"boxes": bx_np, "scores": sc_np, "labels": lb_np}
                for box, score, lbl in zip(bx_np, sc_np, lb_np):
                    if float(score) < coco_conf:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    det_coco.append({"image_id": image_id, "category_id": int(lbl),
                                     "bbox": [x1, y1, max(0., x2-x1), max(0., y2-y1)],
                                     "score": float(score)})

    p, r, pr_cls = compute_pr_metrics(pred_store, gt_store, nc=nc, conf_thres=pr_conf)
    coco_m = coco_eval_from_dicts(images_coco, ann_coco, cats_coco, det_coco)

    per_class = {}
    for cls0 in sorted(names):
        pr   = pr_cls.get(cls0, {"precision": 0., "recall": 0., "tp": 0, "fp": 0, "fn": 0})
        ap50 = coco_m["per_class_ap50"].get(cls0, 0.)
        ap   = coco_m["per_class_ap50_95"].get(cls0, 0.)
        per_class[cls0] = {"name": names[cls0], "precision": float(pr["precision"]),
                            "recall": float(pr["recall"]), "ap50": float(ap50),
                            "ap50_95": float(ap), "tp": int(pr["tp"]),
                            "fp": int(pr["fp"]), "fn": int(pr["fn"])}

    return {"precision": float(p), "recall": float(r),
            "map50": float(coco_m["map50"]), "map50_95": float(coco_m["map50_95"]),
            "mar100": float(coco_m["mar100"]), "per_class": per_class}


def fitness_from_metrics(metrics, fitness_weights):
    arr = np.array([metrics["precision"], metrics["recall"],
                    metrics["map50"], metrics["map50_95"]], dtype=np.float32)
    fw = np.asarray(fitness_weights, dtype=np.float32)
    fw = fw / max(fw.sum(), 1e-9)
    return float(np.dot(arr, fw))


# ── Model: 4-channel first conv, pretrained RGB weights transplanted ─────────

def patch_first_conv_to_4ch(model):
    conv = model.model.backbone.model.conv1
    if conv.in_channels == 4:
        return
    new_conv = nn.Conv2d(
        4, conv.out_channels, kernel_size=conv.kernel_size,
        stride=conv.stride, padding=conv.padding, bias=conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = conv.weight.clone()
        new_conv.weight[:, 3:4] = conv.weight.mean(dim=1, keepdim=True)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    model.model.backbone.model.conv1 = new_conv


def fusion_stats():
    rgb_mean = [0.5099, 0.5172, 0.4905]
    rgb_std  = [0.2525, 0.2566, 0.2856]
    nir_mean = [0.3153]
    nir_std  = [0.0451]
    return rgb_mean + nir_mean, rgb_std + nir_std


def build_model(nc, names, pretrained=True):
    model_name = "SenseTime/deformable-detr"
    id2label = {int(i): str(names[i]) for i in sorted(names)}
    label2id = {str(names[i]): int(i) for i in sorted(names)}
    cfg = DeformableDetrConfig.from_pretrained(model_name)
    cfg.num_labels = int(nc)
    cfg.id2label = id2label
    cfg.label2id = label2id

    if pretrained:
        model = DeformableDetrForObjectDetection.from_pretrained(
            model_name, config=cfg, ignore_mismatched_sizes=True,
        )
    else:
        model = DeformableDetrForObjectDetection(cfg)

    model.config.id2label = id2label
    model.config.label2id = label2id
    patch_first_conv_to_4ch(model)
    return model


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_checkpoint(model, optimizer, scheduler, ckpt_path, device):
    if not ckpt_path:
        return 0, float("-inf")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"Checkpoint not found, starting from scratch: {ckpt_path}")
        return 0, float("-inf")
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and "model" in obj:
        model.load_state_dict(obj["model"], strict=False)
        if optimizer is not None and obj.get("optimizer"):
            optimizer.load_state_dict(obj["optimizer"])
        if scheduler is not None and obj.get("scheduler"):
            scheduler.load_state_dict(obj["scheduler"])
        return int(obj.get("epoch", -1)) + 1, float(obj.get("best_fitness", float("-inf")))
    model.load_state_dict(obj, strict=False)
    return 0, float("-inf")


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_fitness, metrics):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "epoch": int(epoch), "best_fitness": float(best_fitness),
        "metrics": metrics, "timestamp": time.time(),
    }, path)


def format_per_class(per_class):
    return " | ".join(
        f"{m['name']}(P={m['precision']:.3f}, R={m['recall']:.3f}, mAP50={m['ap50']:.3f})"
        for m in (per_class[k] for k in sorted(per_class))
    )


# ── Cosine LR with linear warmup ──────────────────────────────────────────────

def cosine_warmup_lr(optimizer, step, total_steps, warmup_steps, base_lr, min_lr=1e-7):
    if step < warmup_steps:
        lr = base_lr * step / max(warmup_steps, 1)
    else:
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr * pg.get("lr_scale", 1.0)
    return lr


# ── Training ───────────────────────────────────────────────────────────────────

def train(args, device):
    data = load_data_yaml(args.data)
    names = data["names"]
    nc = data["nc"]
    print("=== Deformable DETR early (input-level) fusion: RGB+NIR, 4-channel ===")
    print(f"Data yaml: {args.data}")
    print(f"Classes ({nc}): {', '.join(names[i] for i in sorted(names))}")

    mean, std = fusion_stats()

    train_ds = FusionDeformableDETRDataset(
        data["train_images"], names, img_size=args.img_size, augment=True,
        normalize=args.normalize, mean=mean, std=std, dataset_root=data["root"],
    )
    val_ds = FusionDeformableDETRDataset(
        data["val_images"], names, img_size=args.img_size, augment=False,
        normalize=args.normalize, mean=mean, std=std, dataset_root=data["root"],
    )
    print(f"Train images: {len(train_ds)}  Val images: {len(val_ds)}")
    print("Class counts:", ", ".join(f"{names[i]}={int(train_ds.class_counts[i])}" for i in sorted(names)))

    _pin     = device.type == "cuda"
    _persist = _pin and args.workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=_pin, persistent_workers=_persist,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, args.batch_size // 2), shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=_pin, persistent_workers=_persist,
    )

    model = build_model(nc=nc, names=names, pretrained=args.pretrained).to(device)
    in_channels = model.model.backbone.model.conv1.in_channels
    print(f"Model: {in_channels}-channel Deformable DETR, {nc} classes")
    gpu_utils.vram_report(model, device, label="model loaded")
    amp_on = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_on)

    # Separate LR for backbone (10x lower) vs head
    backbone_params = list(model.model.backbone.parameters())
    backbone_ids    = {id(p) for p in backbone_params}
    head_params     = [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad]
    backbone_params = [p for p in backbone_params if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1, "lr_scale": 0.1},
            {"params": head_params,     "lr": args.lr,        "lr_scale": 1.0},
        ],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = output_dir / "def_detr_fusion_best.pt"
    last_ckpt = output_dir / "def_detr_fusion_last.pt"
    csv_path  = output_dir / "def_detr_fusion_train_metrics.csv"

    start_epoch, best_fitness = load_checkpoint(model, optimizer, None, args.weights, device)

    total_steps   = args.epochs * len(train_loader) // max(args.accum_steps, 1)
    warmup_steps  = max(1, int(total_steps * args.warmup_fraction))
    global_step   = start_epoch * len(train_loader) // max(args.accum_steps, 1)

    best_metrics = None
    best_epoch   = -1
    no_improve   = 0

    args.patience    = max(int(args.patience), 0)
    args.min_epochs  = max(1, min(int(args.min_epochs), int(args.epochs)))
    args.pr_conf     = float(np.clip(float(args.pr_conf), 0., 1.))
    args.coco_conf   = max(float(args.coco_conf), 0.)

    print(f"Output dir: {output_dir} | warmup_steps={warmup_steps} total_steps={total_steps}")
    print(f"pr_conf={args.pr_conf:.3f}  coco_conf={args.coco_conf}")
    print(f"Early-stop config: min_epochs={args.min_epochs}, patience={args.patience}")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "precision", "recall",
                         "map50", "map50_95", "fitness", "lr"])

        for epoch in range(start_epoch, args.epochs):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            nb = len(train_loader)

            for i, (images, targets) in enumerate(train_loader):
                pixel_values = torch.stack(images, dim=0).to(device, non_blocking=True)
                h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

                hf_labels = []
                for img_t, t in zip(images, targets):
                    boxes_xyxy = t["boxes"].to(device, non_blocking=True)
                    labels0    = (t["labels"].to(device, non_blocking=True) - 1).long().clamp(0, nc - 1)
                    boxes_norm = _xyxy_to_cxcywh_norm(boxes_xyxy, h, w)
                    hf_labels.append({"class_labels": labels0, "boxes": boxes_norm})

                with torch.autocast("cuda", enabled=amp_on):
                    out  = model(pixel_values=pixel_values, labels=hf_labels)
                    loss = out.loss / args.accum_steps

                loss_value = float(out.loss.item())
                if not math.isfinite(loss_value):
                    print(f"WARNING: non-finite loss ({loss_value:.4f}) at batch {i}, skipping.")
                    optimizer.zero_grad(set_to_none=True)
                    continue
                running_loss += loss_value
                scaler.scale(loss).backward()

                if (i + 1) % args.accum_steps == 0 or (i + 1) == nb:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                    global_step += 1
                    cosine_warmup_lr(optimizer, global_step, total_steps, warmup_steps, args.lr)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if i % args.log_interval == 0:
                    print(f"Epoch {epoch+1}/{args.epochs} Batch {i}/{nb} "
                          f"loss={loss_value:.4f} lr={optimizer.param_groups[1]['lr']:.2e}")

            train_loss = running_loss / max(nb, 1)

            metrics = evaluate_model(
                model=model, dataloader=val_loader, device=device,
                names=names, nc=nc, pr_conf=args.pr_conf, coco_conf=args.coco_conf,
            )
            fitness = fitness_from_metrics(metrics, args.fitness_weights)
            lr_now  = float(optimizer.param_groups[1]["lr"])

            save_checkpoint(last_ckpt, model, optimizer, None, epoch, best_fitness, metrics)

            print(
                f"Epoch {epoch+1}: loss={train_loss:.4f} "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"mAP@0.5={metrics['map50']:.4f} mAP@0.5:0.95={metrics['map50_95']:.4f}"
            )
            print(f"  Per-class: {format_per_class(metrics['per_class'])}")
            gpu_utils.vram_report(model, device, label=f"epoch {epoch + 1}")

            writer.writerow([epoch + 1, f"{train_loss:.6f}", f"{metrics['precision']:.6f}",
                             f"{metrics['recall']:.6f}", f"{metrics['map50']:.6f}",
                             f"{metrics['map50_95']:.6f}", f"{fitness:.6f}", f"{lr_now:.10f}"])
            f.flush()

            if fitness > best_fitness:
                best_fitness = float(fitness)
                best_epoch   = epoch + 1
                best_metrics = metrics
                save_checkpoint(best_ckpt, model, optimizer, None, epoch, best_fitness, metrics)
                no_improve = 0
                print(f"Best model saved (fitness={best_fitness:.4f})")
            else:
                no_improve += 1
                if args.patience > 0 and (epoch + 1) >= args.min_epochs and no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch + 1}.")
                    break

    if args.restore_best_at_end and best_ckpt.exists():
        shutil.copy2(best_ckpt, last_ckpt)
        print("Restored best checkpoint into last checkpoint.")

    if best_metrics:
        print(
            f"Best epoch {best_epoch}: "
            f"P={best_metrics['precision']:.4f} R={best_metrics['recall']:.4f} "
            f"mAP@0.5={best_metrics['map50']:.4f} fitness={best_fitness:.4f}"
        )
        print(f"  Best per-class: {format_per_class(best_metrics['per_class'])}")
    print(f"Best checkpoint: {best_ckpt}")
    print("Training completed.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/faculty1/Sourabh/vehicle/scripts/data.yaml")
    parser.add_argument("--weights", default="", help="optional checkpoint to resume/fine-tune from")

    parser.add_argument("--epochs",     type=int,   default=70)
    parser.add_argument("--batch-size", type=int,   default=8,
                         help="physical batch per step; confirmed max that fits a 32GB GPU at 640px for "
                              "4-channel Deformable DETR (batch=16 OOMs at ~29GB, smoke-tested directly) — "
                              "combined with --accum-steps=2 this gives an effective batch of 16")
    parser.add_argument("--img-size",   type=int,   default=640)
    parser.add_argument("--workers",    type=int,   default=16)
    parser.add_argument("--device",     type=str,   default="0")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--log-interval", type=int, default=100)

    parser.add_argument("--lr",           type=float, default=5e-06)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--warmup-fraction", type=float, default=0.05,
                        help="fraction of total steps used for linear LR warmup")
    parser.add_argument("--accum-steps", type=int, default=2,
                        help="gradient accumulation steps (effective batch = batch*accum = 16 by default)")

    parser.add_argument("--patience",   type=int,   default=0,
                         help="0 disables early stopping (fixed-epoch benchmarking)")
    parser.add_argument("--min-epochs", type=int,   default=20)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize",  action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--pr-conf",    type=float, default=0.05)
    parser.add_argument("--coco-conf",  type=float, default=0.001)
    parser.add_argument(
        "--fitness-weights", type=float, nargs=4, default=[0.0, 0.0, 0.0, 1.0],
        metavar=("P", "R", "mAP50", "mAP50_95"),
    )

    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage2/def_rtdetr_fusion")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device:
        device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_utils.setup_gpu(device)

    train(args, device)


if __name__ == "__main__":
    main()
