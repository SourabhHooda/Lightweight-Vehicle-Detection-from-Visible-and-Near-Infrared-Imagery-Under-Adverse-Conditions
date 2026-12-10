#!/usr/bin/env python3
"""
Shared modules for multispectral feature-level fusion.

Provides:
  - DualModalDataset           : paired RGB + LWIR dataset for torchvision detectors
  - CrossModalSEFusion         : cross-modal squeeze-and-excitation attention block
  - DualStreamFPN              : dual-stream backbone wrapper with FPN
  - WeightedBoxFusion          : WBF implementation for ensemble/late fusion
  - ScenarioKFold              : scenario-aware K-fold splitter
"""

import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_label_file(label_path: Path) -> np.ndarray:
    if not label_path.exists() or label_path.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                rows.append([float(p) for p in parts[:5]])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def to_float01(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    if img.dtype == np.uint8:
        arr /= 255.0
    elif img.dtype == np.uint16:
        arr /= 65535.0
    else:
        vmax = float(np.max(arr)) if arr.size else 1.0
        if vmax > 1.0:
            arr /= max(vmax, 1e-6)
    return np.clip(arr, 0.0, 1.0)


def xywhn_to_xyxy(labels: np.ndarray, w: int, h: int, nc: int):
    if labels.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    cls = labels[:, 0].astype(np.int64)
    xc, yc, bw, bh = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
    x1 = np.clip((xc - bw / 2) * w, 0, w - 1)
    y1 = np.clip((yc - bh / 2) * h, 0, h - 1)
    x2 = np.clip((xc + bw / 2) * w, 0, w - 1)
    y2 = np.clip((yc + bh / 2) * h, 0, h - 1)
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) & (cls >= 0) & (cls < nc)
    return boxes[valid], cls[valid]


# ──────────────────────────────────────────────────────────────────────────────
# Dual-Modal Dataset (RGB + LWIR paired, for torchvision detectors)
# ──────────────────────────────────────────────────────────────────────────────

class DualModalDataset(Dataset):
    """
    Returns (rgb_tensor [3,H,W], ir_tensor [3,H,W], target_dict) for
    torchvision two-stream detectors.

    Directory layout expected:
      <rgb_images_dir>/../labels/  (YOLO format .txt)
      <ir_images_dir>  (paired IR images, same stem names)
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        rgb_images_dir: Path,
        ir_images_dir: Path,
        names: Dict[int, str],
        img_size: int = 640,
        augment: bool = False,
    ):
        self.rgb_dir = Path(rgb_images_dir)
        self.ir_dir = Path(ir_images_dir)
        self.labels_dir = self.rgb_dir.parent / "labels"
        self.names = names
        self.nc = len(names)
        self.img_size = img_size
        self.augment = augment

        rgb_files = sorted(
            p for p in self.rgb_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS
        )
        if not rgb_files:
            raise RuntimeError(f"No images in {self.rgb_dir}")

        self.samples = []
        for img_path in rgb_files:
            label_path = self.labels_dir / f"{img_path.stem}.txt"
            ir_path = self.ir_dir / img_path.name
            if not ir_path.exists():
                # try common extension fallbacks
                for ext in [".png", ".jpg", ".jpeg"]:
                    alt = self.ir_dir / (img_path.stem + ext)
                    if alt.exists():
                        ir_path = alt
                        break
            labels = read_label_file(label_path)
            self.samples.append({
                "rgb_path": img_path,
                "ir_path": ir_path,
                "label_path": label_path,
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def _load_rgb(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read RGB: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return to_float01(img)

    def _load_ir(self, path: Path) -> np.ndarray:
        ir = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if ir is None:
            raise RuntimeError(f"Cannot read IR: {path}")
        if ir.ndim == 3:
            ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
        ir = to_float01(ir)
        return np.stack([ir, ir, ir], axis=-1)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        rgb = self._load_rgb(s["rgb_path"])
        ir = self._load_ir(s["ir_path"])

        h0, w0 = rgb.shape[:2]
        if rgb.shape[:2] != (self.img_size, self.img_size):
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if ir.shape[:2] != (self.img_size, self.img_size):
            ir = cv2.resize(ir, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        h, w = rgb.shape[:2]

        # Synchronized horizontal flip augmentation
        if self.augment and random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            ir = np.fliplr(ir).copy()
            s["labels"][:, 1] = 1.0 - s["labels"][:, 1] if s["labels"].size else s["labels"][:, 1]

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float()
        ir_t = torch.from_numpy(ir).permute(2, 0, 1).float()

        boxes_np, cls_np = xywhn_to_xyxy(s["labels"], w, h, self.nc)
        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        # torchvision expects labels 1..nc (0 = background)
        labels = torch.as_tensor(cls_np + 1, dtype=torch.int64)
        area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if len(boxes) else torch.zeros(0, dtype=torch.float32))

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return rgb_t, ir_t, target


def dual_modal_collate_fn(batch):
    rgbs, irs, targets = zip(*batch)
    return list(rgbs), list(irs), list(targets)


# ──────────────────────────────────────────────────────────────────────────────
# Cross-Modal Squeeze-and-Excitation Fusion Block
# ──────────────────────────────────────────────────────────────────────────────

class CrossModalSEFusion(nn.Module):
    """
    Cross-modal SE attention: each modality's global context gates the other.
    Final fused feature = reduce(concat(rgb_attended, ir_attended)).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)

        self.rgb_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )
        self.ir_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )
        self.reduce = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        # IR context gates RGB; RGB context gates IR (cross-modal)
        rgb_w = self.rgb_gate(f_ir).view(f_rgb.shape[0], -1, 1, 1)
        ir_w = self.ir_gate(f_rgb).view(f_ir.shape[0], -1, 1, 1)
        f_rgb_att = f_rgb * rgb_w
        f_ir_att = f_ir * ir_w
        return self.reduce(torch.cat([f_rgb_att, f_ir_att], dim=1))


class MultiScaleCrossModalFusion(nn.Module):
    """Apply CrossModalSEFusion at each FPN stage independently."""

    def __init__(self, channel_sizes: Dict[str, int], reduction: int = 16):
        super().__init__()
        self.fusions = nn.ModuleDict({
            k: CrossModalSEFusion(c, reduction) for k, c in channel_sizes.items()
        })

    def forward(
        self,
        rgb_features: Dict[str, torch.Tensor],
        ir_features: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {
            k: self.fusions[k](rgb_features[k], ir_features[k])
            for k in self.fusions
        }


# ──────────────────────────────────────────────────────────────────────────────
# Dual-Stream ResNet backbone returning fused FPN features
# ──────────────────────────────────────────────────────────────────────────────

class DualStreamBackboneWithFPN(nn.Module):
    """
    Wraps two identical backbones (RGB + LWIR streams), applies
    CrossModalSEFusion at each stage, then runs FPN.

    Compatible with torchvision GeneralizedRCNN as a drop-in backbone.
    out_channels = fpn_out_channels
    """

    def __init__(
        self,
        rgb_backbone,
        ir_backbone,
        return_layers: Dict[str, str],
        in_channels_list: List[int],
        out_channels: int = 256,
        reduction: int = 16,
        extra_blocks=None,
    ):
        super().__init__()
        self.rgb_body = rgb_backbone
        self.ir_body = ir_backbone

        channel_sizes = {v: in_channels_list[i] for i, v in enumerate(return_layers.values())}
        self.cross_modal_fusion = MultiScaleCrossModalFusion(channel_sizes, reduction)

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels,
            extra_blocks=extra_blocks,
        )
        self.out_channels = out_channels
        self._return_layers = return_layers

    def _extract_features(self, body, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = {}
        for name, module in body.named_children():
            x = module(x)
            if name in self._return_layers:
                features[self._return_layers[name]] = x
        return features

    def forward(self, x_rgb: torch.Tensor, x_ir: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        # During standard single-image inference x may be (B,3,H,W) for RGB only
        # For dual-stream we need both streams; x_ir defaults to zeros if not given
        if x_ir is None:
            x_ir = torch.zeros_like(x_rgb)

        rgb_feats = self._extract_features(self.rgb_body, x_rgb)
        ir_feats = self._extract_features(self.ir_body, x_ir)
        fused = self.cross_modal_fusion(rgb_feats, ir_feats)
        return self.fpn(fused)


# ──────────────────────────────────────────────────────────────────────────────
# Weighted Box Fusion (WBF) — for ensemble / late fusion
# ──────────────────────────────────────────────────────────────────────────────

def _bbox_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter + 1e-9
    return inter / union


def weighted_box_fusion(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    labels_list: List[np.ndarray],
    weights: Optional[List[float]] = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    ensemble_weight: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Weighted Box Fusion (Solovyev et al., 2021).

    Args:
        boxes_list     : list of (N_i, 4) arrays [x1,y1,x2,y2], normalized [0,1]
        scores_list    : list of (N_i,) confidence arrays
        labels_list    : list of (N_i,) integer label arrays
        weights        : per-model weights (default: uniform)
        iou_thr        : IoU threshold for merging boxes
        skip_box_thr   : minimum confidence to include a box
        ensemble_weight: total weight of ALL models in the ensemble (sum of weights).
                         When given, uses the correct Solovyev formula
                         score = sum(w_i*s_i) / ensemble_weight, which suppresses
                         single-model FPs proportional to their weight fraction.
                         When None (default), divides by contributing weight only
                         (backward-compatible behavior for 2-model feature fusion).

    Returns:
        fused_boxes  : (M, 4)
        fused_scores : (M,)
        fused_labels : (M,)
    """
    if weights is None:
        weights = [1.0] * len(boxes_list)
    weights = np.array(weights, dtype=np.float32)

    # Collect all boxes with their model index
    all_boxes, all_scores, all_labels, all_weights = [], [], [], []
    for model_idx, (boxes, scores, labels) in enumerate(zip(boxes_list, scores_list, labels_list)):
        keep = scores >= skip_box_thr
        all_boxes.append(boxes[keep])
        all_scores.append(scores[keep])
        all_labels.append(labels[keep])
        all_weights.append(np.full(keep.sum(), weights[model_idx]))

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    all_boxes = np.concatenate(all_boxes)
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    all_weights = np.concatenate(all_weights)

    # Sort descending by score
    order = np.argsort(-all_scores)
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]
    all_labels = all_labels[order]
    all_weights = all_weights[order]

    clusters: List[List[int]] = []  # list of index groups
    cluster_labels: List[int] = []

    for i in range(len(all_boxes)):
        matched = False
        for ci, cluster in enumerate(clusters):
            if all_labels[i] != cluster_labels[ci]:
                continue
            # Compare against cluster representative (first element)
            iou = _bbox_iou(all_boxes[i], all_boxes[cluster[0]])
            if iou >= iou_thr:
                cluster.append(i)
                matched = True
                break
        if not matched:
            clusters.append([i])
            cluster_labels.append(int(all_labels[i]))

    fused_boxes, fused_scores, fused_labels = [], [], []
    for cluster, lbl in zip(clusters, cluster_labels):
        idx = np.array(cluster)
        w = all_weights[idx]
        s = all_scores[idx]
        b = all_boxes[idx]
        ws = w * s
        total = ws.sum()
        if total < 1e-9:
            continue
        fused_box = (b * ws[:, None]).sum(0) / total
        if ensemble_weight is not None and ensemble_weight > 0:
            # Solovyev formula: C' = sum(w_i * s_i) / total_ensemble_weight
            # Suppresses single-model predictions proportional to weight fraction.
            fused_score = float(total / ensemble_weight)
        else:
            weight_total = float(w.sum())
            fused_score = float(total / weight_total) if weight_total > 0 else 0.0
        fused_boxes.append(fused_box)
        fused_scores.append(fused_score)
        fused_labels.append(lbl)

    if not fused_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    return (
        np.stack(fused_boxes).astype(np.float32),
        np.array(fused_scores, dtype=np.float32),
        np.array(fused_labels, dtype=np.int64),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Scenario-Aware K-Fold Splitter
# ──────────────────────────────────────────────────────────────────────────────

class ScenarioKFold:
    """
    Splits a list of image paths into K folds at the scenario level.

    Scenario assignment:
      - If scenario_csv is given: CSV with columns [image_stem, scenario_id]
      - Otherwise: images are divided into n_scenarios equal-sized blocks
        (assumes images are ordered per scenario in the directory listing).
    """

    def __init__(
        self,
        image_paths: List[Path],
        n_folds: int = 5,
        n_scenarios: int = 16,
        scenario_csv: Optional[Path] = None,
        seed: int = 42,
    ):
        self.image_paths = image_paths
        self.n_folds = n_folds

        # Build scenario → image mapping
        if scenario_csv and Path(scenario_csv).exists():
            stem2scenario = {}
            with open(scenario_csv) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    stem2scenario[row["image_stem"]] = int(row["scenario_id"])
            scenario_to_images: Dict[int, List[Path]] = {}
            for p in image_paths:
                sid = stem2scenario.get(p.stem, -1)
                scenario_to_images.setdefault(sid, []).append(p)
        else:
            # Block-based assignment: divide sorted images into n_scenarios blocks
            n = len(image_paths)
            block = max(1, math.ceil(n / n_scenarios))
            scenario_to_images = {}
            for i, p in enumerate(image_paths):
                sid = min(i // block, n_scenarios - 1)
                scenario_to_images.setdefault(sid, []).append(p)

        # Assign scenarios to folds (round-robin after shuffling)
        all_sids = sorted(scenario_to_images.keys())
        rng = np.random.default_rng(seed)
        rng.shuffle(all_sids)

        self.folds: List[Dict] = []
        for fold_idx in range(n_folds):
            val_sids = all_sids[fold_idx::n_folds]
            train_sids = [s for s in all_sids if s not in set(val_sids)]
            train_imgs, val_imgs = [], []
            for sid in train_sids:
                train_imgs.extend(scenario_to_images[sid])
            for sid in val_sids:
                val_imgs.extend(scenario_to_images[sid])
            self.folds.append({
                "fold": fold_idx,
                "train_images": sorted(train_imgs),
                "val_images": sorted(val_imgs),
                "val_scenarios": val_sids,
                "train_scenarios": train_sids,
            })

    def __iter__(self):
        return iter(self.folds)

    def __len__(self) -> int:
        return self.n_folds


# ──────────────────────────────────────────────────────────────────────────────
# Detection Metrics (PR, mAP@0.5)
# ──────────────────────────────────────────────────────────────────────────────

def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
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


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Area under precision-recall curve (11-point interpolation)."""
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 11):
        prec_at_rec = precisions[recalls >= thr]
        ap += float(np.max(prec_at_rec)) if len(prec_at_rec) else 0.0
    return ap / 11.0


def evaluate_detections(
    pred_store: Dict,
    gt_store: Dict,
    nc: int,
    iou_thresholds: Optional[List[float]] = None,
    conf_threshold: float = 0.5,
) -> Dict:
    """
    Compute Precision, Recall, mAP@0.5, mAP@0.5:0.95 across all images.

    pred_store[image_id] = {"boxes": (N,4), "scores": (N,), "labels": (N,)}
    gt_store[image_id]   = {"boxes": (N,4), "labels": (N,)}
    Labels are 1-indexed (torchvision convention).
    """
    if iou_thresholds is None:
        iou_thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    all_ids = sorted(set(pred_store) | set(gt_store))
    ap_per_class_per_iou = {}

    for cls_label in range(1, nc + 1):
        ap_at_iou = []
        for iou_thr in iou_thresholds:
            # Collect all (score, tp/fp) pairs
            scores_list, tp_list = [], []
            n_gt = 0

            for img_id in all_ids:
                p = pred_store.get(img_id, {})
                g = gt_store.get(img_id, {})
                p_boxes = p.get("boxes", np.zeros((0, 4), dtype=np.float32))
                p_scores = p.get("scores", np.zeros((0,), dtype=np.float32))
                p_labels = p.get("labels", np.zeros((0,), dtype=np.int64))
                g_boxes = g.get("boxes", np.zeros((0, 4), dtype=np.float32))
                g_labels = g.get("labels", np.zeros((0,), dtype=np.int64))

                pmask = p_labels == cls_label
                gmask = g_labels == cls_label
                pb, ps = p_boxes[pmask], p_scores[pmask]
                gb = g_boxes[gmask]
                n_gt += len(gb)

                if len(pb) == 0:
                    continue
                order = np.argsort(-ps)
                pb, ps = pb[order], ps[order]
                matched = np.zeros(len(gb), dtype=bool)

                for i in range(len(pb)):
                    scores_list.append(float(ps[i]))
                    if len(gb) > 0:
                        ious = box_iou_matrix(pb[i:i+1], gb)[0]
                        best_j = int(np.argmax(ious))
                        if ious[best_j] >= iou_thr and not matched[best_j]:
                            matched[best_j] = True
                            tp_list.append(1)
                        else:
                            tp_list.append(0)
                    else:
                        tp_list.append(0)

            if n_gt == 0:
                ap_at_iou.append(0.0)
                continue

            if not scores_list:
                ap_at_iou.append(0.0)
                continue

            order = np.argsort(-np.array(scores_list))
            tp_arr = np.array(tp_list)[order]
            cum_tp = np.cumsum(tp_arr)
            cum_fp = np.cumsum(1 - tp_arr)
            recalls = cum_tp / max(n_gt, 1)
            precisions = cum_tp / (cum_tp + cum_fp + 1e-9)
            ap_at_iou.append(compute_ap(recalls, precisions))

        ap_per_class_per_iou[cls_label] = ap_at_iou

    # mAP@0.5 and mAP@0.5:0.95
    map50 = float(np.mean([aps[0] for aps in ap_per_class_per_iou.values()]))
    map50_95 = float(np.mean([np.mean(aps) for aps in ap_per_class_per_iou.values()]))

    # Overall P/R at IoU=0.5, conf=0.5
    tp_all = fp_all = fn_all = 0
    for img_id in all_ids:
        for cls_label in range(1, nc + 1):
            p = pred_store.get(img_id, {})
            g = gt_store.get(img_id, {})
            p_boxes = p.get("boxes", np.zeros((0, 4), np.float32))
            p_scores = p.get("scores", np.zeros((0,), np.float32))
            p_labels = p.get("labels", np.zeros((0,), np.int64))
            g_boxes = g.get("boxes", np.zeros((0, 4), np.float32))
            g_labels = g.get("labels", np.zeros((0,), np.int64))
            pmask = (p_labels == cls_label) & (p_scores >= conf_threshold)
            gmask = g_labels == cls_label
            pb = p_boxes[pmask]
            gb = g_boxes[gmask]
            matched = np.zeros(len(gb), dtype=bool)
            for i in range(len(pb)):
                if len(gb) > 0:
                    ious = box_iou_matrix(pb[i:i+1], gb)[0]
                    best_j = int(np.argmax(ious))
                    if ious[best_j] >= 0.5 and not matched[best_j]:
                        matched[best_j] = True
                        tp_all += 1
                    else:
                        fp_all += 1
                else:
                    fp_all += 1
            fn_all += int((~matched).sum())

    precision = tp_all / max(tp_all + fp_all, 1)
    recall = tp_all / max(tp_all + fn_all, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": map50,
        "mAP50_95": map50_95,
    }
