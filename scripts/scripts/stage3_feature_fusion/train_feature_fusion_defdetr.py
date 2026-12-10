#!/usr/bin/env python3
"""
Feature-Level (Mid-Fusion) Training for Deformable DETR.

This is a REWRITE. The previous version hand-rolled the entire transformer
(encoder/decoder/deformable-attention/Hungarian matcher/loss) from scratch and
never converged — loss climbed and mAP stayed at 0. Every other feature-fusion
script in this repo wraps a REAL pretrained detector and uses its native loss
(RT-DETR → ultralytics RTDETR, FCOS/Faster R-CNN/RetinaNet → torchvision,
input-fusion Deformable DETR → HuggingFace). This version follows that pattern.

Architecture (true feature-level fusion):
  RGB  → ResNet50 (HF Deformable DETR backbone)  → C3,C4,C5  ─┐
  LWIR → ResNet50 (independent copy)             → C3,C4,C5  ─┤
                                          CrossModalSEFusion (per scale, channels preserved)
                                                              ↓
            REAL HuggingFace Deformable DETR encoder/decoder + Hungarian loss
                                                              ↓
                                          Detection (humans + animals)

Implementation strategy:
  We load a real `DeformableDetrForObjectDetection.from_pretrained(...)` and
  replace ONLY its conv backbone with a dual-stream fused backbone returning the
  same (feature_map, mask) structure. The position embedding, input projections,
  multi-scale deformable-attention encoder/decoder, and the native loss (with
  auxiliary decoder supervision) are all left completely intact. The model is fed
  a 6-channel `pixel_values` (RGB[0:3] + IR[3:6] concat); the dual-stream backbone
  splits it, runs both ResNet streams, and fuses per scale.

Usage:
  python train_feature_fusion_defdetr.py --epochs 70 --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import copy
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

import gpu_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection

from feature_fusion_modules import CrossModalSEFusion

NC = 9
NAMES = {
    0: "autorickshaw", 1: "bicycle", 2: "bus", 3: "car", 4: "caravan",
    5: "motorcycle", 6: "trailer", 7: "truck", 8: "vehicle_fallback",
}
RGB_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/train/images")
RGB_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/val/images")
IR_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/train/images")
IR_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/val/images")

# Normalization: RGB uses ImageNet stats (backbone is ImageNet-pretrained);
# replicated-grayscale IR uses neutral 0.5/0.25 (matches train_def_detr_rgb_ir.py).
RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
IR_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
IR_STD = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    raise RuntimeError(f"Could not create unique dir from: {path}")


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
    img = arr.astype(np.float32)
    mx = img.max()
    if mx > 1.0:
        img = img / (255.0 if mx <= 255 else 65535.0)
    return np.clip(img, 0.0, 1.0)


# ── Dataset ───────────────────────────────────────────────────────────────────

class DualModalDETRDataset(Dataset):
    """Returns (rgb_tensor[3,H,W], ir_tensor[3,H,W], target) — both normalized."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, rgb_dir, ir_dir, names, img_size=640, augment=False):
        self.rgb_dir = Path(rgb_dir)
        self.ir_dir = Path(ir_dir)
        self.labels_dir = self.rgb_dir.parent / "labels"
        self.names = names
        self.nc = len(names)
        self.img_size = int(img_size)
        self.augment = augment

        rgb_files = sorted(p for p in self.rgb_dir.rglob("*")
                           if p.suffix.lower() in self.IMAGE_EXTS)
        if not rgb_files:
            raise RuntimeError(f"No images in {self.rgb_dir}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, rgb_path in enumerate(rgb_files):
            rel = rgb_path.relative_to(self.rgb_dir)
            lp = self.labels_dir / rel.with_suffix(".txt")
            ir_path = self.ir_dir / rel
            if not ir_path.exists():
                for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                    alt = self.ir_dir / rel.with_suffix(ext)
                    if alt.exists():
                        ir_path = alt
                        break
            labels = read_label_file(lp)
            if len(labels):
                ids = labels[:, 0].astype(np.int64)
                ids = ids[(ids >= 0) & (ids < self.nc)]
                if len(ids):
                    self.class_counts += np.bincount(ids, minlength=self.nc)
            self.samples.append({"index": idx, "rgb_path": rgb_path,
                                 "ir_path": ir_path, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def _load_rgb(self, path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read RGB: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return _to_float01(img)

    def _load_ir(self, path):
        ir = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if ir is None:
            raise RuntimeError(f"Cannot read IR: {path}")
        if ir.ndim == 3:
            ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
        ir = _to_float01(ir)
        return np.stack([ir, ir, ir], axis=-1)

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
        rgb = self._load_rgb(s["rgb_path"])
        ir = self._load_ir(s["ir_path"])

        sz = self.img_size
        if sz > 0:
            if rgb.shape[:2] != (sz, sz):
                rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
            if ir.shape[:2] != (sz, sz):
                ir = cv2.resize(ir, (sz, sz), interpolation=cv2.INTER_LINEAR)

        h, w = rgb.shape[:2]
        boxes_np, cls_np = self._xywhn_to_xyxy(s["labels"], w, h)

        if self.augment:
            # Synchronized horizontal flip
            if random.random() < 0.5:
                rgb = rgb[:, ::-1, :].copy()
                ir = ir[:, ::-1, :].copy()
                if len(boxes_np):
                    x1 = boxes_np[:, 0].copy()
                    x2 = boxes_np[:, 2].copy()
                    boxes_np[:, 0] = w - x2
                    boxes_np[:, 2] = w - x1
            # Synchronized scale jitter (random crop + resize back)
            if random.random() < 0.3:
                scale = random.uniform(0.7, 1.0)
                ch, cw = int(h * scale), int(w * scale)
                y0 = random.randint(0, h - ch)
                x0 = random.randint(0, w - cw)
                rgb = cv2.resize(rgb[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_LINEAR)
                ir = cv2.resize(ir[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_LINEAR)
                if len(boxes_np):
                    boxes_np[:, 0] = np.clip((boxes_np[:, 0] - x0) / scale, 0, w - 1)
                    boxes_np[:, 1] = np.clip((boxes_np[:, 1] - y0) / scale, 0, h - 1)
                    boxes_np[:, 2] = np.clip((boxes_np[:, 2] - x0) / scale, 0, w - 1)
                    boxes_np[:, 3] = np.clip((boxes_np[:, 3] - y0) / scale, 0, h - 1)
                    valid = (boxes_np[:, 2] > boxes_np[:, 0]) & (boxes_np[:, 3] > boxes_np[:, 1])
                    boxes_np, cls_np = boxes_np[valid], cls_np[valid]
            # Color jitter (RGB only)
            if random.random() < 0.5:
                rgb = rgb * random.uniform(0.7, 1.3)
                rgb = np.clip(rgb + random.uniform(-0.1, 0.1), 0.0, 1.0).astype(np.float32)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
        ir_t = torch.from_numpy(np.ascontiguousarray(ir)).permute(2, 0, 1).float()
        rgb_t = (rgb_t - RGB_MEAN) / RGB_STD
        ir_t = (ir_t - IR_MEAN) / IR_STD

        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)  # 1..nc (0 = no-object)
        area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if len(boxes) else torch.zeros(0))
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(s["index"])], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return rgb_t, ir_t, target


def collate_fn(batch):
    rgbs, irs, targets = zip(*batch)
    return list(rgbs), list(irs), list(targets)


# ── Dual-stream fused backbone ────────────────────────────────────────────────

class DualStreamConvEncoder(nn.Module):
    """
    Drop-in replacement for HF `DeformableDetrConvEncoder`.

    Runs two independent ResNet streams (RGB + IR) and fuses their multi-scale
    feature maps with CrossModalSEFusion (channels preserved), returning the same
    `List[(feature_map, mask)]` structure HF expects. The model is fed a 6-channel
    `pixel_values` (RGB[0:3] + IR[3:6]); this module splits it back.
    """

    def __init__(self, rgb_encoder, ir_encoder, channel_sizes, reduction=16):
        super().__init__()
        self.rgb_encoder = rgb_encoder
        self.ir_encoder = ir_encoder
        # One CM-SE fusion per backbone scale (512, 1024, 2048 for ResNet50)
        self.fusions = nn.ModuleList(
            [CrossModalSEFusion(c, reduction) for c in channel_sizes]
        )
        # Preserve the attribute the rest of the HF model reads.
        self.intermediate_channel_sizes = list(channel_sizes)

    def forward(self, pixel_values, pixel_mask):
        rgb = pixel_values[:, :3]
        ir = pixel_values[:, 3:6]
        rgb_out = self.rgb_encoder(rgb, pixel_mask)   # [(feat,mask), ...]
        ir_out = self.ir_encoder(ir, pixel_mask)
        fused = []
        for lvl, ((f_rgb, mask), (f_ir, _)) in enumerate(zip(rgb_out, ir_out)):
            fused.append((self.fusions[lvl](f_rgb, f_ir), mask))
        return fused


def build_dual_stream_model(nc, names, pretrained=True):
    model_name = "SenseTime/deformable-detr"
    if pretrained:
        model = DeformableDetrForObjectDetection.from_pretrained(
            model_name, num_labels=nc, ignore_mismatched_sizes=True,
        )
    else:
        cfg = DeformableDetrConfig.from_pretrained(model_name)
        cfg.num_labels = int(nc)
        model = DeformableDetrForObjectDetection(cfg)

    model.config.id2label = {int(i): str(names[i]) for i in sorted(names)}
    model.config.label2id = {str(names[i]): int(i) for i in sorted(names)}

    # Swap the single-stream backbone for a dual-stream fused one.
    orig_backbone = model.model.backbone
    channel_sizes = list(orig_backbone.intermediate_channel_sizes)  # [512,1024,2048]
    ir_backbone = copy.deepcopy(orig_backbone)  # independent IR stream, same init
    model.model.backbone = DualStreamConvEncoder(
        rgb_encoder=orig_backbone, ir_encoder=ir_backbone, channel_sizes=channel_sizes,
    )
    return model


# ── Helper: XYXY → CxCyWH normalised ──────────────────────────────────────────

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


# ── Metrics (COCO + simple PR) ────────────────────────────────────────────────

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
            p_boxes = p.get("boxes", np.zeros((0, 4), np.float32))
            p_scores = p.get("scores", np.zeros((0,), np.float32))
            p_labels = p.get("labels", np.zeros((0,), np.int64))
            g_boxes = g.get("boxes", np.zeros((0, 4), np.float32))
            g_labels = g.get("labels", np.zeros((0,), np.int64))
            pred_mask = (p_labels == cls_label) & (p_scores >= conf_thres)
            gt_mask = g_labels == cls_label
            preds = p_boxes[pred_mask]
            gts = g_boxes[gt_mask]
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
        rec = tp / max(tp + fn, 1)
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
        empty["per_class_ap50"] = {i: 0.0 for i in range(len(categories))}
        empty["per_class_ap50_95"] = {i: 0.0 for i in range(len(categories))}
        return empty
    coco_dt = coco_gt.loadRes(detections)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = coco_eval.stats
    precision = coco_eval.eval["precision"]
    per_class_ap50 = {}
    per_class_ap = {}
    for k in range(precision.shape[2]):
        p50 = precision[0, :, k, 0, -1]; p50 = p50[p50 > -1]
        per_class_ap50[k] = float(p50.mean()) if len(p50) else 0.0
        pa = precision[:, :, k, 0, -1]; pa = pa[pa > -1]
        per_class_ap[k] = float(pa.mean()) if len(pa) else 0.0
    return {"map50_95": float(stats[0]), "map50": float(stats[1]),
            "map75": float(stats[2]), "mar100": float(stats[8]),
            "per_class_ap50": per_class_ap50, "per_class_ap50_95": per_class_ap}


@torch.no_grad()
def evaluate_model(model, dataloader, device, names, nc, pr_conf=0.05, coco_conf=0.001):
    model.eval()
    pred_store, gt_store = {}, {}
    images_coco, ann_coco, det_coco = [], [], []
    cats_coco = [{"id": i + 1, "name": names[i]} for i in sorted(names)]
    seen, ann_id = set(), 1
    max_fg_scores, n_preds_total = [], 0

    for rgb_imgs, ir_imgs, targets in dataloader:
        rgb = torch.stack(rgb_imgs, dim=0).to(device)
        ir = torch.stack(ir_imgs, dim=0).to(device)
        pixel_values = torch.cat([rgb, ir], dim=1)  # 6-channel
        h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits        # [B, Q, nc]
        pred_bx = outputs.pred_boxes   # [B, Q, 4] cx cy w h norm

        for b, tgt in enumerate(targets):
            image_id = int(tgt["image_id"].item())
            if image_id not in seen:
                images_coco.append({"id": image_id, "file_name": str(image_id),
                                    "width": w, "height": h})
                seen.add(image_id)
            gt_boxes = tgt["boxes"].cpu().numpy().astype(np.float32)
            gt_labels = tgt["labels"].cpu().numpy().astype(np.int64)
            gt_store[image_id] = {"boxes": gt_boxes, "labels": gt_labels}
            for box, lbl in zip(gt_boxes, gt_labels):
                x1, y1, x2, y2 = box.tolist()
                ann_coco.append({"id": ann_id, "image_id": image_id,
                                 "category_id": int(lbl),
                                 "bbox": [x1, y1, max(0., x2-x1), max(0., y2-y1)],
                                 "area": max(0., x2-x1) * max(0., y2-y1), "iscrowd": 0})
                ann_id += 1

            # Deformable DETR uses sigmoid focal loss with exactly `nc` class logits
            # (no background column). Score each class independently and take the best
            # class per query over ALL nc classes — never drop the last one.
            scores_per_q = logits[b].sigmoid()          # [Q, nc]
            scores, cls0 = scores_per_q.max(dim=-1)      # best class per query
            bx_xyxy = _pred_boxes_to_xyxy_abs(pred_bx[b].cpu(), h, w)
            bx_np = bx_xyxy.numpy().astype(np.float32)
            sc_np = scores.cpu().numpy().astype(np.float32)
            lb_np = (cls0.cpu().numpy() + 1).astype(np.int64)
            bx_np[:, 0] = np.clip(bx_np[:, 0], 0, w)
            bx_np[:, 1] = np.clip(bx_np[:, 1], 0, h)
            bx_np[:, 2] = np.clip(bx_np[:, 2], 0, w)
            bx_np[:, 3] = np.clip(bx_np[:, 3], 0, h)
            pred_store[image_id] = {"boxes": bx_np, "scores": sc_np, "labels": lb_np}
            if len(sc_np):
                max_fg_scores.append(float(sc_np.max()))
            n_preds_total += len(sc_np)
            for box, score, lbl in zip(bx_np, sc_np, lb_np):
                if float(score) < coco_conf:
                    continue
                x1, y1, x2, y2 = box.tolist()
                det_coco.append({"image_id": image_id, "category_id": int(lbl),
                                 "bbox": [x1, y1, max(0., x2-x1), max(0., y2-y1)],
                                 "score": float(score)})

    p, r, pr_cls = compute_pr_metrics(pred_store, gt_store, nc=nc, conf_thres=pr_conf)
    coco_m = coco_eval_from_dicts(images_coco, ann_coco, cats_coco, det_coco)
    avg_max = float(sum(max_fg_scores) / max(len(max_fg_scores), 1))
    print(f"  [diag] imgs={len(pred_store)} total_preds={n_preds_total} avg_max_fg={avg_max:.4f}")

    per_class = {}
    for cls0 in sorted(names):
        pr = pr_cls.get(cls0, {"precision": 0., "recall": 0., "tp": 0, "fp": 0, "fn": 0})
        per_class[cls0] = {"name": names[cls0], "precision": float(pr["precision"]),
                           "recall": float(pr["recall"]),
                           "ap50": float(coco_m["per_class_ap50"].get(cls0, 0.)),
                           "ap50_95": float(coco_m["per_class_ap50_95"].get(cls0, 0.))}
    return {"precision": float(p), "recall": float(r),
            "map50": float(coco_m["map50"]), "map50_95": float(coco_m["map50_95"]),
            "mar100": float(coco_m["mar100"]), "per_class": per_class}


def format_per_class(per_class):
    return " | ".join(
        f"{m['name']}(P={m['precision']:.3f}, R={m['recall']:.3f}, mAP50={m['ap50']:.3f})"
        for m in (per_class[k] for k in sorted(per_class))
    )


def cosine_warmup_lr(optimizer, step, total_steps, warmup_steps, base_lr, min_lr=1e-7):
    if step < warmup_steps:
        lr = base_lr * step / max(warmup_steps, 1)
    else:
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr * pg.get("lr_scale", 1.0)
    return lr


# ── Training ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Feature-level fusion: Deformable DETR (real HF model)")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--pr-conf", type=float, default=0.05)
    parser.add_argument("--coco-conf", type=float, default=0.001)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-dir", type=str,
                        default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3/defrtdetr_stage3")
    parser.add_argument("--output-root", default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3")
    parser.add_argument("--exist-ok", action="store_true", default=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available()
                          else (args.device if not args.device.isdigit() else "cpu"))
    gpu_utils.setup_gpu(device)

    save_dir = increment_path(Path(args.save_dir), exist_ok=args.exist_ok)
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*64}")
    print("Feature-Level Fusion: Deformable DETR (dual-stream, real HF model)")
    print(f"Device: {device} | Epochs: {args.epochs} | Batch: {args.batch} x accum {args.accum_steps}")
    print(f"Run dir: {save_dir}")
    print(f"{'='*64}\n")

    train_ds = DualModalDETRDataset(RGB_TRAIN, IR_TRAIN, NAMES, args.img_size, augment=True)
    val_ds = DualModalDETRDataset(RGB_TEST, IR_TEST, NAMES, args.img_size, augment=False)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")
    print("Class counts:", ", ".join(f"{NAMES[i]}={int(train_ds.class_counts[i])}" for i in sorted(NAMES)))

    _pin = device.type == "cuda"
    _persist = _pin and args.workers > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate_fn,
                              pin_memory=_pin, persistent_workers=_persist)
    val_loader = DataLoader(val_ds, batch_size=max(1, args.batch), shuffle=False,
                            num_workers=args.workers, collate_fn=collate_fn,
                            pin_memory=_pin, persistent_workers=_persist)

    model = build_dual_stream_model(nc=NC, names=NAMES, pretrained=args.pretrained).to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} | Trainable: {trainable:,}")
    gpu_utils.vram_report(model, device, label="model loaded")

    amp_on = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_on)

    # Backbone (both streams) at 0.1x LR; fusion + transformer + heads at base LR.
    backbone_params = list(model.model.backbone.rgb_encoder.parameters()) + \
        list(model.model.backbone.ir_encoder.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad]
    backbone_params = [p for p in backbone_params if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1, "lr_scale": 0.1},
            {"params": head_params,     "lr": args.lr,        "lr_scale": 1.0},
        ],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader) // max(args.accum_steps, 1)
    warmup_steps = max(1, int(total_steps * args.warmup_fraction))
    global_step = 0

    best_ckpt = Path(args.output_root) / "def_detr_feature_fusion_best.pt"
    run_best = save_dir / "def_detr_feature_fusion_best.pt"
    csv_path = save_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "precision", "recall",
                                "map50", "map50_95", "lr"])

    best_map50 = 0.0
    best_epoch = -1
    print(f"warmup_steps={warmup_steps} total_steps={total_steps}\n")

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        nb = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()

        for i, (rgb_imgs, ir_imgs, targets) in enumerate(train_loader):
            rgb = torch.stack(rgb_imgs, dim=0).to(device, non_blocking=True)
            ir = torch.stack(ir_imgs, dim=0).to(device, non_blocking=True)
            pixel_values = torch.cat([rgb, ir], dim=1)
            h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])

            hf_labels = []
            for t in targets:
                boxes_xyxy = t["boxes"].to(device, non_blocking=True)
                labels0 = (t["labels"].to(device, non_blocking=True) - 1).long().clamp(0, NC - 1)
                boxes_norm = _xyxy_to_cxcywh_norm(boxes_xyxy, h, w)
                hf_labels.append({"class_labels": labels0, "boxes": boxes_norm})

            with torch.autocast("cuda", enabled=amp_on):
                out = model(pixel_values=pixel_values, labels=hf_labels)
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
                print(f"Ep {epoch+1}/{args.epochs} Batch {i}/{nb} "
                      f"loss={loss_value:.4f} lr={optimizer.param_groups[1]['lr']:.2e}")

        train_loss = running_loss / max(nb, 1)

        do_eval = ((epoch + 1) % args.eval_interval == 0) or (epoch + 1 == args.epochs)
        if do_eval:
            metrics = evaluate_model(model, val_loader, device, NAMES, NC,
                                     pr_conf=args.pr_conf, coco_conf=args.coco_conf)
        else:
            metrics = {"precision": 0, "recall": 0, "map50": 0, "map50_95": 0,
                       "mar100": 0, "per_class": {}}

        lr_now = float(optimizer.param_groups[1]["lr"])
        elapsed = time.time() - t0
        print(f"[def_detr_ff] Epoch {epoch+1}: loss={train_loss:.4f} "
              f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
              f"mAP@0.5={metrics['map50']:.4f} mAP@0.5:0.95={metrics['map50_95']:.4f} | {elapsed:.1f}s")
        if metrics["per_class"]:
            print(f"  Per-class: {format_per_class(metrics['per_class'])}")
        gpu_utils.vram_report(model, device, label=f"epoch {epoch+1}")

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{train_loss:.6f}",
                                    f"{metrics['precision']:.6f}", f"{metrics['recall']:.6f}",
                                    f"{metrics['map50']:.6f}", f"{metrics['map50_95']:.6f}",
                                    f"{lr_now:.10f}"])

        if metrics["map50"] > best_map50:
            best_map50 = metrics["map50"]
            best_epoch = epoch + 1
            ckpt = {"epoch": epoch + 1, "model_state": model.state_dict(),
                    "metrics": metrics, "args": vars(args)}
            torch.save(ckpt, best_ckpt)
            torch.save(ckpt, run_best)
            print(f"  → Best model (mAP50={best_map50:.4f}) saved to {best_ckpt}")

    print(f"\n{'='*64}")
    print(f"FINAL — Deformable DETR Feature-Level Fusion")
    print(f"Best mAP@0.5 = {best_map50:.4f} at epoch {best_epoch}")
    print(f"Best checkpoint: {best_ckpt}")
    print(f"{'='*64}")

    results_path = save_dir / "final_results.csv"
    with open(results_path, "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["model", "fusion_type", "best_epoch", "map50"])
        w_.writerow(["def_detr", "feature_level", best_epoch, f"{best_map50:.6f}"])
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
