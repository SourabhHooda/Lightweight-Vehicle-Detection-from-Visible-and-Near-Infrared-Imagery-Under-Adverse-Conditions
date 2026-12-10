#!/usr/bin/env python3
"""
Train Deformable DETR on the vehicle dataset. Supports three modalities via
--modality: 'rgb' (3-channel RGB), 'nir' (3-channel, NIR repeated), and
'fusion' (4-channel RGB+IR).

Example:
python train_def_detr.py \
  --modality rgb --epochs 70 --batch-size 8 --workers 16 --img-size 640 --device 0

Note: batch-size defaults to 8 (not the 16 used by lighter stage1 models) because
Deformable DETR OOMs a 32GB GPU at batch=16/640px even with AMP.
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
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection

import gpu_utils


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


class FusionDeformableDETRDataset(Dataset):
    """
    Dataset that returns:
      image: torch.float32 tensor [4,H,W]
      target: detection target dict (labels are 1..nc for eval compatibility)
    """

    def __init__(
        self,
        images_dir,
        names,
        img_size=640,
        augment=False,
        normalize=True,
        mean=None,
        std=None,
        modality="rgb",
    ):
        if modality not in ("rgb", "nir", "fusion"):
            raise ValueError(f"Unsupported modality: {modality}")
        # Vehicle dataset: rgb/{split}/{cond}/image/{scene}/frame.png
        # NIR:           nir/{split}/{cond}/image/{scene}/frame.png
        # Label:         rgb/{split}/{cond}/labels/{scene}/frame.txt
        _DATASET_ROOT = Path("/home/faculty1/Sourabh/vehicle/dataset")
        images_dir = Path(images_dir)
        # Detect split from path (train/test) and build roots
        parts = images_dir.parts
        split = "train" if "train" in parts else "test"
        self.rgb_base   = _DATASET_ROOT / "rgb" / split
        self.nir_base   = _DATASET_ROOT / "nir" / split
        self.image_base = self.rgb_base if modality in ("rgb", "fusion") else self.nir_base
        self.img_size   = int(img_size)
        self.augment    = bool(augment)
        self.modality   = modality
        self.names      = names
        self.nc         = len(names)
        self.normalize  = bool(normalize)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(-1, 1, 1) if mean is not None else None
        self.std = torch.as_tensor(std, dtype=torch.float32).view(-1, 1, 1) if std is not None else None

        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.image_files = sorted(p for p in self.image_base.rglob("*") if p.suffix.lower() in exts)
        if not self.image_files:
            raise RuntimeError(f"No images found under {self.image_base}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, img_path in enumerate(self.image_files):
            # Resolve NIR: replace rgb_base → nir_base (same relative path)
            rel = img_path.relative_to(self.image_base)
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
        rgb = None
        ir = None

        if self.modality in ("rgb", "fusion"):
            rgb = cv2.imread(str(s["img_path"]), cv2.IMREAD_COLOR)
            if rgb is None:
                raise RuntimeError(f"RGB image not found/readable: {s['img_path']}")
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        if self.modality in ("nir", "fusion"):
            ir_path = s["img_path"] if self.modality == "nir" else s["ir_path"]
            ir = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
            if ir is None:
                raise RuntimeError(f"IR image not found/readable: {ir_path}")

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
            fused = rgb.astype(np.float32) / 255.0
        elif self.modality == "nir":
            fused = np.repeat(ir.astype(np.float32)[..., None], 3, axis=2) / 255.0
        else:
            fused = np.dstack([rgb, ir]).astype(np.float32) / 255.0
        image = torch.from_numpy(fused).permute(2, 0, 1).contiguous()

        boxes_np, cls_np = self._xywhn_to_xyxy(s["labels"], w, h)
        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            if len(boxes_np):
                x1 = boxes_np[:, 0].copy()
                x2 = boxes_np[:, 2].copy()
                boxes_np[:, 0] = w - x2
                boxes_np[:, 2] = w - x1

        if self.normalize:
            image = (image - self.mean) / self.std

        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)  # 1..nc for evaluation helpers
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


def _xyxy_to_cxcywh_norm(boxes_xyxy, h, w):
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.new_zeros((0, 4))
    x1, y1, x2, y2 = boxes_xyxy.unbind(-1)
    cx = (x1 + x2) * 0.5 / float(w)
    cy = (y1 + y2) * 0.5 / float(h)
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    return torch.stack([cx, cy, bw, bh], dim=-1).clamp(0.0, 1.0)


def _pred_boxes_to_xyxy_abs(pred_boxes_cxcywh, h, w):
    # pred_boxes are normalized cx,cy,w,h in [0,1] (can spill slightly), return absolute xyxy.
    boxes = pred_boxes_cxcywh
    cx = boxes[:, 0]
    cy = boxes[:, 1]
    bw = boxes[:, 2]
    bh = boxes[:, 3]
    x1 = (cx - bw * 0.5) * float(w)
    y1 = (cy - bh * 0.5) * float(h)
    x2 = (cx + bw * 0.5) * float(w)
    y2 = (cy + bh * 0.5) * float(h)
    out = torch.stack([x1, y1, x2, y2], dim=-1)
    out[:, 0::2] = out[:, 0::2].clamp(0, max(w - 1, 0))
    out[:, 1::2] = out[:, 1::2].clamp(0, max(h - 1, 0))
    return out


def evaluate_model(model, dataloader, device, names, pr_conf=0.5, coco_conf=0.001):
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
            batch = torch.stack([img.to(device) for img in images], dim=0)
            outputs = model(pixel_values=batch)
            logits = outputs.logits.detach().cpu()         # [B,Q,C] or [B,Q,C+1]
            pred_boxes = outputs.pred_boxes.detach().cpu() # [B,Q,4] normalized cxcywh

            for img_t, tgt, lg, pb in zip(images, targets, logits, pred_boxes):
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

                # Deformable DETR usually predicts C class logits (sigmoid focal loss, no explicit background).
                # Some variants can return C+1 with an explicit no-object class; handle both safely.
                if lg.shape[-1] == len(names) + 1:
                    probs = torch.softmax(lg, dim=-1)
                    scores, labels0 = probs[:, :-1].max(dim=-1)  # drop no-object
                else:
                    probs = torch.sigmoid(lg)
                    scores, labels0 = probs.max(dim=-1)
                boxes_xyxy = _pred_boxes_to_xyxy_abs(pb, h, w)
                # Drop any predictions where the model produced NaN coordinates
                valid_preds = ~torch.isnan(boxes_xyxy).any(dim=-1)
                boxes_xyxy = boxes_xyxy[valid_preds]
                scores = scores[valid_preds]
                labels0 = labels0[valid_preds]

                p_boxes = boxes_xyxy.numpy().astype(np.float32)
                p_scores = scores.numpy().astype(np.float32)
                p_labels = (labels0.numpy().astype(np.int64) + 1)  # 1..nc for shared eval code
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


def patch_first_conv_to_4ch(model):
    conv = model.model.backbone.model.conv1
    if conv.in_channels == 4:
        return
    new_conv = nn.Conv2d(
        4,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = conv.weight.clone()
        new_conv.weight[:, 3:4] = conv.weight.mean(dim=1, keepdim=True)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    model.model.backbone.model.conv1 = new_conv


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


def build_model(nc, names, pretrained=True, modality="rgb"):
    model_name = "SenseTime/deformable-detr"
    id2label = {int(i): str(names[i]) for i in sorted(names)}
    label2id = {str(names[i]): int(i) for i in sorted(names)}
    cfg = DeformableDetrConfig.from_pretrained(model_name)
    cfg.num_labels = int(nc)
    cfg.id2label = id2label
    cfg.label2id = label2id

    if pretrained:
        model = DeformableDetrForObjectDetection.from_pretrained(
            model_name,
            config=cfg,
            ignore_mismatched_sizes=True,
        )
    else:
        model = DeformableDetrForObjectDetection(cfg)

    model.config.id2label = id2label
    model.config.label2id = label2id
    if modality == "fusion":
        patch_first_conv_to_4ch(model)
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
        if optimizer is not None and "optimizer" in obj and obj["optimizer"] is not None:
            optimizer.load_state_dict(obj["optimizer"])
        if scheduler is not None and "scheduler" in obj and obj["scheduler"] is not None:
            scheduler.load_state_dict(obj["scheduler"])
        start_epoch = int(obj.get("epoch", -1)) + 1
        best_fitness = float(obj.get("best_fitness", float("-inf")))
        return start_epoch, best_fitness
    model.load_state_dict(obj, strict=False)
    return 0, float("-inf")


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_fitness, metrics):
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

    _dev = args.device
    if _dev and _dev.isdigit():
        _dev = f"cuda:{_dev}"
    device = torch.device(_dev if _dev else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    print(f"Modality: {args.modality}")
    gpu_utils.setup_gpu(device)

    mean, std = modality_stats(args.modality)

    train_ds = FusionDeformableDETRDataset(
        data["train_images"], names, img_size=args.img_size, augment=True, normalize=args.normalize,
        mean=mean, std=std, modality=args.modality,
    )
    val_ds = FusionDeformableDETRDataset(
        data["val_images"], names, img_size=args.img_size, augment=False, normalize=args.normalize,
        mean=mean, std=std, modality=args.modality,
    )
    print(f"Train images: {len(train_ds)}  Val images: {len(val_ds)}")

    _pin = device.type == "cuda"
    _persist = args.workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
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

    model = build_model(nc=nc, names=names, pretrained=args.pretrained, modality=args.modality)
    model.to(device)
    gpu_utils.vram_report(model, device, label="model loaded")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, 0.999), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    start_epoch, loaded_best = load_checkpoint(model, optimizer, scheduler, args.weights, device)
    best_fitness = float(loaded_best)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    name = args.name or f"def_detr_{args.modality}"
    save_dir = increment_path(Path(args.project) / name, exist_ok=args.exist_ok)
    metrics_csv = save_dir / "def_detr_train_metrics.csv"
    print(f"Run dir: {save_dir}")
    print(f"Metrics CSV: {metrics_csv}")

    class_counts = train_ds.class_counts.astype(np.int64)
    print("Class counts:", ", ".join(f"{names[i]}={int(class_counts[i])}" for i in sorted(names)))
    print(f"Eval config: pr_conf={args.pr_conf:.3f}, coco_conf={args.coco_conf:.4f}")
    print(f"Early-stop config: min_epochs={args.min_epochs}, patience={args.patience}")

    best_metrics = None
    best_epoch = -1
    no_improve = 0
    global_best = args.best_ckpt or f"/home/faculty1/Sourabh/vehicle/runs/def_detr/def_detr_{args.modality}_best.pt"
    global_last = args.last_ckpt or f"/home/faculty1/Sourabh/vehicle/runs/def_detr/def_detr_{args.modality}_last.pt"
    best_ckpt = Path(global_best)
    last_ckpt = Path(global_last)
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt.parent.mkdir(parents=True, exist_ok=True)
    run_best_ckpt = save_dir / "def_detr_best.pt"
    run_last_ckpt = save_dir / "def_detr_last.pt"

    with open(metrics_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "precision", "recall", "map50", "map50_95", "fitness", "lr"])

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
            model.train()
            running_loss = 0.0
            nb = len(train_loader)

            for i, (images, targets) in enumerate(train_loader):
                pixel_values = torch.stack([img.to(device, non_blocking=True) for img in images], dim=0)

                hf_labels = []
                for img, t in zip(images, targets):
                    h, w = int(img.shape[1]), int(img.shape[2])
                    boxes_xyxy = t["boxes"].to(device, non_blocking=True)
                    labels0 = (t["labels"].to(device, non_blocking=True) - 1).long().clamp(min=0, max=nc - 1)
                    boxes_cxcywh = _xyxy_to_cxcywh_norm(boxes_xyxy, h, w)
                    hf_labels.append({"class_labels": labels0, "boxes": boxes_cxcywh})

                with torch.autocast("cuda", enabled=device.type == "cuda"):
                    outputs = model(pixel_values=pixel_values, labels=hf_labels)
                    loss = outputs.loss

                loss_value = float(loss.item())
                if not math.isfinite(loss_value):
                    print(f"WARNING: non-finite loss ({loss_value:.4f}) at batch {i}, skipping.")
                    optimizer.zero_grad(set_to_none=True)
                    continue
                running_loss += loss_value

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                scaler.step(optimizer)
                scaler.update()

                if i % args.log_interval == 0:
                    print(f"Epoch {epoch + 1}/{args.epochs}, Batch {i}/{nb}, Loss: {loss_value:.4f}")

            scheduler.step()
            train_loss = running_loss / max(nb, 1)

            metrics = evaluate_model(
                model=model,
                dataloader=val_loader,
                device=device,
                names=names,
                pr_conf=args.pr_conf,
                coco_conf=args.coco_conf,
            )
            fitness = fitness_from_metrics(metrics, args.fitness_weights)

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
    parser.add_argument(
        "--modality",
        type=str,
        choices=("rgb", "nir", "fusion"),
        default="rgb",
        help="'rgb'/'nir' train on plain 3-channel images; 'fusion' uses 4-channel RGB+IR fusion.",
    )
    parser.add_argument("--weights", type=str, default="", help="optional checkpoint to resume/fine-tune from")

    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=8, help="8 is the max that fits a 32GB GPU at 640px for Deformable DETR (batch=16 OOMs)")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)

    parser.add_argument("--lr", type=float, default=5e-06)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--step-size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)

    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="early-stop patience (0 disables early stopping for fixed-epoch benchmarking)",
    )
    parser.add_argument("--min-epochs", type=int, default=20, help="minimum epochs before early stopping can trigger")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--pr-conf", type=float, default=0.5, help="conf threshold for P/R computation")
    parser.add_argument("--coco-conf", type=float, default=0.001, help="conf threshold for COCO detections")
    parser.add_argument(
        "--fitness-weights",
        type=float,
        nargs=4,
        default=[0.0, 0.0, 0.0, 1.0],
        metavar=("P", "R", "mAP50", "mAP50_95"),
    )

    parser.add_argument("--eval-initial", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--project", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Run name under --project. Defaults to 'def_detr_<modality>' (e.g. def_detr_rgb).",
    )
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument(
        "--best-ckpt",
        type=str,
        default=None,
        help="Global best-checkpoint copy target. Defaults to runs/def_detr/def_detr_<modality>_best.pt.",
    )
    parser.add_argument(
        "--last-ckpt",
        type=str,
        default=None,
        help="Global last-checkpoint copy target. Defaults to runs/def_detr/def_detr_<modality>_last.pt.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
