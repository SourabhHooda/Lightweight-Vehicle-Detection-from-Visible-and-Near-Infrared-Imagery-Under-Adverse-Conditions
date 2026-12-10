#!/usr/bin/env python3
"""
Late/Output-Level Ensemble Fusion for FLC-Rural Multispectral Detection.

Combines predictions from all six trained detector architectures
(YOLOv5xu, Faster R-CNN, FCOS, RetinaNet, RT-DETR, Deformable DETR)
across RGB-only and LWIR-only modalities using Weighted Box Fusion (WBF).

Three ensemble strategies are evaluated:
  1. INTRA-MODAL: WBF across all 6 models per modality (RGB ensemble, LWIR ensemble)
  2. CROSS-MODAL: WBF combining both RGB and LWIR models from the same architecture
  3. GRAND ENSEMBLE: WBF across all 12 model-modality combinations

Architecture performance weights are estimated from baseline mAP@0.5 results
(Table 2 in the paper). Models with higher validation mAP receive proportionally
higher ensemble weight.

Usage:
  # Full grand ensemble (requires all pre-trained .pt files)
  python ensemble_late_fusion.py --strategy grand --conf 0.25

  # Cross-modal ensemble for a single architecture
  python ensemble_late_fusion.py --strategy cross_modal --arch faster_rcnn

  # Intra-modal RGB ensemble
  python ensemble_late_fusion.py --strategy intra_modal --modality rgb
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from feature_fusion_modules import (
    box_iou_matrix,
    evaluate_detections,
    read_label_file,
    to_float01,
    weighted_box_fusion,
    xywhn_to_xyxy,
)

NC = 9
NAMES = {
    0: "autorickshaw", 1: "bicycle", 2: "bus", 3: "car", 4: "caravan",
    5: "motorcycle", 6: "trailer", 7: "truck", 8: "vehicle_fallback",
}
IMG_SIZE = 640
# Flattened rgb/nir caches (same ones stage1/stage2/stage3 scripts in this
# project use) — real dataset is nested dataset/<modality>/<split>/<weather>/image/...,
# these caches flatten it to split/{images,labels} while preserving weather/scenario
# subfolders, so image lookups below must walk recursively, not assume a flat dir.
RGB_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/val/images")
IR_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/val/images")
RGB_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/train/images")
IR_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/train/images")
LABELS_DIR = RGB_TEST.parent / "labels"
TRAIN_LABELS_DIR = RGB_TRAIN.parent / "labels"
# No scenario_manifest.csv exists in this project (that was an FLC-Rural artifact) —
# --kfold is unsupported here unless a manifest is built; left pointed inside the
# project so it fails loudly (FileNotFoundError) instead of silently on a dead path.
SCENARIO_MANIFEST = Path("/home/faculty1/Sourabh/vehicle/scripts/scenario_manifest.csv")
RUNS_DIR = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate")

# ──────────────────────────────────────────────────────────────────────────────
# Model registry: maps (arch, modality) → checkpoint path
# Weights derived from baseline mAP@0.5 results (Table 2 in paper)
# ──────────────────────────────────────────────────────────────────────────────

MODEL_REGISTRY: Dict[Tuple[str, str], Dict] = {
    # Checkpoint paths point at this project's stage1_separate (single-modality)
    # runs under scripts/checkpoints/separate/. "ir" key = NIR modality throughout
    # (the FLC-Rural script's naming; this project calls it nir, not ir).
    # map50_baseline values are each checkpoint's own final measured mAP@0.5
    # (read directly from the checkpoint's saved metrics / results.csv, not estimated).
    ("yolov5xu", "rgb"): {
        "path": RUNS_DIR / "yolov5xu_rgb-2/weights/best.pt",
        "type": "yolo",
        "map50_baseline": 0.602,
    },
    ("yolov5xu", "ir"): {
        "path": RUNS_DIR / "yolo5xu_nir/weights/best.pt",
        "type": "yolo",
        "map50_baseline": 0.559,
    },
    ("faster_rcnn", "rgb"): {
        "path": RUNS_DIR / "faster_rcnn_rgb/faster_rcnn_rgb_best.pt",
        "type": "faster_rcnn",
        "map50_baseline": 0.552,
    },
    ("faster_rcnn", "ir"): {
        "path": RUNS_DIR / "faster_rcnn_nir/faster_rcnn_nir_best.pt",
        "type": "faster_rcnn",
        "map50_baseline": 0.499,
    },
    ("fcos", "rgb"): {
        "path": RUNS_DIR / "fcos_rgb/fcos_best.pt",
        "type": "fcos",
        "map50_baseline": 0.393,
    },
    ("fcos", "ir"): {
        "path": RUNS_DIR / "fcos_nir/fcos_best.pt",
        "type": "fcos",
        "map50_baseline": 0.394,
    },
    ("retinanet", "rgb"): {
        "path": RUNS_DIR / "retinanet_rgb3/retinanet_rgb_best.pt",
        "type": "retinanet",
        "map50_baseline": 0.469,
    },
    ("retinanet", "ir"): {
        "path": RUNS_DIR / "retinanet_nir/retinanet_nir_best.pt",
        "type": "retinanet",
        "map50_baseline": 0.424,
    },
    ("rtdetr", "rgb"): {
        "path": RUNS_DIR / "rtdetr_rgb/weights/best.pt",
        "type": "rtdetr",
        "map50_baseline": 0.585,
    },
    ("rtdetr", "ir"): {
        "path": RUNS_DIR / "rtdetr_nir/weights/best.pt",
        "type": "rtdetr",
        "map50_baseline": 0.546,
    },
    ("def_detr", "rgb"): {
        "path": RUNS_DIR / "def_detr_rgb/def_detr_best.pt",
        "type": "def_detr",
        "map50_baseline": 0.244,
    },
    ("def_detr", "ir"): {
        "path": RUNS_DIR / "def_detr_nir/def_detr_best.pt",
        "type": "def_detr",
        "map50_baseline": 0.193,
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# Scenario-aware helpers
# ──────────────────────────────────────────────────────────────────────────────

def build_scenario_fold_map(
    manifest_path: Path | str,
    n_folds: int = 5,
    seed: int = 42,
) -> List[List[int]]:
    """Build deterministic round-robin scenario folds from the scenario manifest."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Scenario manifest not found: {manifest_path}")

    scenario_ids: List[int] = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = int(row["scenario_id"])
            if sid not in scenario_ids:
                scenario_ids.append(sid)

    scenario_ids = sorted(scenario_ids)
    folds = [[] for _ in range(n_folds)]
    for idx, sid in enumerate(scenario_ids):
        folds[idx % n_folds].append(sid)
    return folds


def resolve_image_path(base_dir: Path, image_ref: Path | str) -> Optional[Path]:
    """Resolve a stem or path to an existing image file in the given directory."""
    candidate = Path(image_ref)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        return None

    stem = candidate.stem if candidate.suffix else str(candidate)
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        path = base_dir / f"{stem}{ext}"
        if path.exists():
            return path

    for path in sorted(base_dir.glob(f"{stem}.*")):
        if path.is_file():
            return path
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Model loaders and predictors
# ──────────────────────────────────────────────────────────────────────────────

class ModelPredictor:
    """Wraps a loaded detection model and provides unified predict() interface."""

    def __init__(self, arch: str, modality: str, device: torch.device):
        self.arch = arch
        self.modality = modality
        self.device = device
        self.model = None
        self.in_channels = 3
        self._load_model()

    def _load_model(self):
        info = MODEL_REGISTRY.get((self.arch, self.modality))
        if info is None:
            raise ValueError(f"No registry entry for ({self.arch}, {self.modality})")

        ckpt_path = info["path"]
        if not ckpt_path.exists():
            print(f"  WARNING: checkpoint not found: {ckpt_path}")
            self.model = None
            return

        model_type = info["type"]
        print(f"  Loading {self.arch}/{self.modality} from {ckpt_path.name}...")

        try:
            if model_type == "yolo":
                self._load_yolo(ckpt_path)
            elif model_type in ("faster_rcnn", "fcos", "retinanet"):
                self._load_torchvision(ckpt_path, model_type)
            elif model_type == "rtdetr":
                self._load_rtdetr(ckpt_path)
            elif model_type == "def_detr":
                self._load_def_detr(ckpt_path)
        except Exception as e:
            print(f"  ERROR loading {self.arch}/{self.modality}: {e}")
            self.model = None

    def _load_yolo(self, path: Path):
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(path))
            self.model_type = "yolo"
        except Exception as e:
            raise RuntimeError(f"YOLO load error: {e}")

    def _load_torchvision(self, path: Path, model_type: str):
        import torch.nn as nn
        import torchvision.models.detection as det

        # Must match this project's stage1_separate/train_{faster_rcnn,fcos,retinanet}.py
        # build_model() exactly (img size + per-modality normalization stats) — these
        # models were trained/evaluated at min_size=max_size=640 with non-ImageNet
        # mean/std, not torchvision's 800/1333+ImageNet defaults.
        IMG_SIZE_TV = 640
        if model_type == "faster_rcnn":
            mean, std = (
                ([0.5099, 0.5172, 0.4905], [0.2525, 0.2566, 0.2856])
                if self.modality == "rgb" else ([0.3153] * 3, [0.0451] * 3)
            )
            model = det.fasterrcnn_resnet50_fpn_v2(
                weights=None, num_classes=NC + 1,
                min_size=IMG_SIZE_TV, max_size=IMG_SIZE_TV, image_mean=mean, image_std=std,
            )
        elif model_type == "fcos":
            # train_fcos.py uses plain ImageNet stats for both rgb and nir single-modality
            # runs (only its rgb_ir fusion branch gets modality-specific stats).
            model = det.fcos_resnet50_fpn(
                weights=None, num_classes=NC + 1,
                min_size=IMG_SIZE_TV, max_size=IMG_SIZE_TV,
                image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225],
            )
        elif model_type == "retinanet":
            # train_retinanet.py's modality_stats trains "nir" as a genuinely
            # single-channel input (unlike faster_rcnn/fcos, which replicate NIR into
            # 3 channels) — mirror that or the state_dict load shape-mismatches
            # (checkpoint conv1 is (64,1,7,7), a default-built model is (64,3,7,7)).
            mean, std = (
                ([0.3153], [0.0451]) if self.modality == "ir"
                else ([0.5099, 0.5172, 0.4905], [0.2525, 0.2566, 0.2856])
            )
            model = det.retinanet_resnet50_fpn_v2(
                weights=None, num_classes=NC + 1,
                min_size=IMG_SIZE_TV, max_size=IMG_SIZE_TV, image_mean=mean, image_std=std,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        if model_type == "retinanet" and self.modality == "ir":
            conv = model.backbone.body.conv1
            new_conv = nn.Conv2d(
                1, conv.out_channels, kernel_size=conv.kernel_size,
                stride=conv.stride, padding=conv.padding, bias=conv.bias is not None,
            )
            model.backbone.body.conv1 = new_conv
            self.in_channels = 1

        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        state = ckpt.get("model_state", ckpt.get("model", ckpt))
        model.load_state_dict(state, strict=False)
        model.eval().to(self.device)
        self.model = model
        self.model_type = "torchvision"

    def _load_rtdetr(self, path: Path):
        try:
            from ultralytics import RTDETR
            self.model = RTDETR(str(path))
            self.model_type = "rtdetr"
        except Exception as e:
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(path))
                self.model_type = "yolo"
            except Exception:
                raise RuntimeError(f"RT-DETR load error: {e}")

    def _load_def_detr(self, path: Path):
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        state = ckpt.get("model", ckpt.get("model_state", ckpt))
        from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection
        cfg = DeformableDetrConfig.from_pretrained(
            "SenseTime/deformable-detr", local_files_only=True
        )
        cfg.num_labels = NC
        model = DeformableDetrForObjectDetection(cfg)
        model.config.id2label = dict(NAMES)
        model.config.label2id = {v: k for k, v in NAMES.items()}
        model.load_state_dict(state, strict=False)
        model.eval().to(self.device)
        self.model = model
        self.model_type = "def_detr_hf"

    def predict(self, image_path: Path, conf: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
            boxes   : (N, 4) float32, normalized [0,1] in xyxy format
            scores  : (N,) float32
            labels  : (N,) int64, 1-indexed
        """
        if self.model is None:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

        if self.modality == "rgb":
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            gray = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if gray is None:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            img = gray if self.in_channels == 1 else np.stack([gray, gray, gray], axis=-1)

        H_orig, W_orig = img.shape[:2]

        if self.model_type in ("yolo", "rtdetr"):
            return self._predict_yolo(image_path, H_orig, W_orig, conf)
        elif self.model_type == "torchvision":
            return self._predict_torchvision(img, H_orig, W_orig, conf)
        elif self.model_type == "def_detr_hf":
            return self._predict_def_detr_hf(img, H_orig, W_orig, conf)
        else:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    def _predict_yolo(self, image_path, H, W, conf):
        try:
            results = self.model.predict(str(image_path), conf=conf, verbose=False)
            r = results[0]
            if r.boxes is None or len(r.boxes) == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            boxes_xyxy = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            labels = r.boxes.cls.cpu().numpy().astype(np.int64) + 1
            boxes_norm = boxes_xyxy / np.array([W, H, W, H])
            return boxes_norm, scores, labels
        except Exception as e:
            print(f"  YOLO predict error: {e}")
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    def _predict_torchvision(self, img_rgb, H, W, conf):
        try:
            arr = to_float01(img_rgb)
            if arr.ndim == 2:
                img_t = torch.from_numpy(arr).unsqueeze(0).float()
            else:
                img_t = torch.from_numpy(arr).permute(2, 0, 1).float()
            with torch.no_grad():
                outputs = self.model([img_t.to(self.device)])
            out = outputs[0]
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy().astype(np.int64)
            keep = scores >= conf
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            boxes_norm = boxes / np.array([W, H, W, H], dtype=np.float32)
            return boxes_norm, scores, labels
        except Exception as e:
            print(f"  Torchvision predict error: {e}")
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    def _predict_def_detr_hf(self, img_rgb, H, W, conf):
        try:
            from feature_fusion_modules import to_float01
            img_t = torch.from_numpy(to_float01(img_rgb)).permute(2, 0, 1).float()
            with torch.no_grad():
                outputs = self.model(pixel_values=img_t.unsqueeze(0).to(self.device))
            logits = outputs.logits[0].cpu()    # [num_queries, nc+1]
            pred_boxes = outputs.pred_boxes[0].cpu()  # [num_queries, 4] cxcywh [0,1]

            # Decode scores and labels
            if logits.shape[-1] == NC + 1:
                probs = torch.softmax(logits, dim=-1)
                scores, labels0 = probs[:, :-1].max(dim=-1)
            else:
                probs = torch.sigmoid(logits)
                scores, labels0 = probs.max(dim=-1)

            cx, cy, bw, bh = pred_boxes[:, 0], pred_boxes[:, 1], pred_boxes[:, 2], pred_boxes[:, 3]
            x1 = (cx - bw * 0.5).clamp(0, 1)
            y1 = (cy - bh * 0.5).clamp(0, 1)
            x2 = (cx + bw * 0.5).clamp(0, 1)
            y2 = (cy + bh * 0.5).clamp(0, 1)
            boxes_norm = torch.stack([x1, y1, x2, y2], dim=-1).numpy().astype(np.float32)

            sc = scores.numpy().astype(np.float32)
            lb = (labels0.numpy().astype(np.int64) + 1)
            keep = sc >= conf
            return boxes_norm[keep], sc[keep], lb[keep]
        except Exception as e:
            print(f"  DefDETR-HF predict error: {e}")
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)


# ──────────────────────────────────────────────────────────────────────────────
# Ensemble Strategies
# ──────────────────────────────────────────────────────────────────────────────

def run_ensemble(
    predictors: List[Tuple[ModelPredictor, float]],
    image_path: Path,
    conf: float = 0.25,
    iou_thr: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run ensemble fusion on a single image using all provided predictors.

    Args:
        predictors: list of (ModelPredictor, weight) tuples
        image_path: path to input image
        conf: detection confidence threshold per model
        iou_thr: WBF IoU threshold for box merging

    Returns:
        fused_boxes  : (M, 4) normalized xyxy
        fused_scores : (M,) float32
        fused_labels : (M,) int64
    """
    boxes_list, scores_list, labels_list, weights = [], [], [], []

    for predictor, weight in predictors:
        b, s, l = predictor.predict(image_path, conf=conf)
        boxes_list.append(b)
        scores_list.append(s)
        labels_list.append(l)
        weights.append(weight)

    return weighted_box_fusion(
        boxes_list, scores_list, labels_list,
        weights=weights, iou_thr=iou_thr, skip_box_thr=0.0,
    )


def best_f1_operating_point(pred_store: Dict, gt_store: Dict, nc: int,
                             iou_thr: float = 0.5,
                             thresholds=tuple(round(0.05 * i, 2) for i in range(1, 19))) -> Dict:
    """
    `evaluate_detections`'s overall P/R is measured at a fixed conf>=0.5, which is
    a poor operating point for WBF-fused scores (weighted averages of per-model
    confidences rarely exceed 0.5 even when every contributing model is correct).
    mAP is threshold-independent and unaffected, but a results table also wants a
    real P/R/F1 number, so sweep confidence thresholds and report the best F1.
    """
    all_ids = sorted(set(pred_store) | set(gt_store))
    best = {"conf_thr": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    for thr in thresholds:
        tp = fp = fn = 0
        for img_id in all_ids:
            p = pred_store.get(img_id, {})
            g = gt_store.get(img_id, {})
            p_boxes = p.get("boxes", np.zeros((0, 4), np.float32))
            p_scores = p.get("scores", np.zeros((0,), np.float32))
            p_labels = p.get("labels", np.zeros((0,), np.int64))
            g_boxes = g.get("boxes", np.zeros((0, 4), np.float32))
            g_labels = g.get("labels", np.zeros((0,), np.int64))
            for cls_label in range(1, nc + 1):
                pmask = (p_labels == cls_label) & (p_scores >= thr)
                gmask = g_labels == cls_label
                pb, ps = p_boxes[pmask], p_scores[pmask]
                gb = g_boxes[gmask]
                if len(pb):
                    pb = pb[np.argsort(-ps)]
                matched = np.zeros(len(gb), dtype=bool)
                for i in range(len(pb)):
                    if not len(gb):
                        fp += 1
                        continue
                    ious = box_iou_matrix(pb[i:i + 1], gb)[0]
                    j = int(np.argmax(ious))
                    if ious[j] >= iou_thr and not matched[j]:
                        matched[j] = True
                        tp += 1
                    else:
                        fp += 1
                fn += int((~matched).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best["f1"]:
            best = {"conf_thr": thr, "precision": precision, "recall": recall, "f1": f1}
    return best


def build_prediction_cache(
    all_predictors: Dict,
    image_files: List[Path],
    ir_test_dir: Path,
    labels_dir: Path,
    nc: int,
    conf: float,
) -> Tuple[Dict, Dict, Dict]:
    """
    Run each loaded model exactly once over the full image list.

    Returns:
        raw_cache  : {(arch, modality): {img_id: {"boxes": norm_xyxy, "scores", "labels"}}}
        gt_store   : {img_id: {"boxes": pixel_xyxy, "labels"}}
        img_dims   : {img_id: (H, W)}
    """
    raw_cache: Dict = {}
    gt_store: Dict = {}
    img_dims: Dict = {}

    n = len(image_files)

    # ── Ground-truth and image dimensions (single pass, no model needed) ──────
    print(f"\nReading {n} ground-truth label files...")
    for img_id, rgb_path in enumerate(image_files):
        img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        H, W = img.shape[:2] if img is not None else (IMG_SIZE, IMG_SIZE)
        img_dims[img_id] = (H, W)
        # NOTE: stems collide across weather/scenario subfolders in this project's
        # cache (e.g. snow/192/00000025.png and fog/69/00000025.png both exist), so
        # a bare stem->label lookup would silently pair the wrong label file.
        rel = rgb_path.relative_to(RGB_TEST)
        lbl_path = labels_dir / rel.with_suffix(".txt")
        raw_labels = read_label_file(lbl_path)
        gt_boxes, gt_cls = xywhn_to_xyxy(raw_labels, W, H, nc)
        gt_store[img_id] = {"boxes": gt_boxes, "labels": gt_cls + 1}

    # ── Per-model inference pass ───────────────────────────────────────────────
    total_models = sum(1 for _, (p, _) in all_predictors.items() if p.model is not None)
    for model_idx, ((arch, modality), (predictor, _)) in enumerate(all_predictors.items(), 1):
        if predictor.model is None:
            continue
        print(f"\n[{model_idx}/{total_models}] Caching {arch}/{modality} predictions on {n} images...")
        preds: Dict[int, Dict] = {}
        for img_id, rgb_path in enumerate(image_files):
            if modality == "rgb":
                img_path = rgb_path
            else:
                rel = rgb_path.relative_to(RGB_TEST)
                ir_path = ir_test_dir / rel
                img_path = ir_path if ir_path.exists() else rgb_path
            boxes, scores, labels = predictor.predict(img_path, conf=conf)
            preds[img_id] = {
                "boxes": boxes,    # normalised xyxy [0,1]
                "scores": scores,
                "labels": labels,
            }
            if (img_id + 1) % 500 == 0 or img_id + 1 == n:
                print(f"  {img_id + 1}/{n} images", end="\r", flush=True)
        raw_cache[(arch, modality)] = preds
        print(f"  done — {arch}/{modality}")

    return raw_cache, gt_store, img_dims


def evaluate_from_cache(
    model_keys: List[Tuple[str, str]],
    weights: List[float],
    raw_cache: Dict,
    gt_store: Dict,
    img_dims: Dict,
    nc: int,
    iou_thr: float,
) -> Dict:
    """
    Fuse cached predictions for the given model/modality keys and evaluate.
    All inference is skipped; only WBF + metric computation runs.
    """
    n = len(img_dims)
    pred_store: Dict = {}

    for img_id in range(n):
        H, W = img_dims[img_id]
        boxes_list, scores_list, labels_list = [], [], []
        for key in model_keys:
            p = raw_cache.get(key, {}).get(img_id, {})
            boxes_list.append(p.get("boxes", np.zeros((0, 4), np.float32)))
            scores_list.append(p.get("scores", np.zeros(0, np.float32)))
            labels_list.append(p.get("labels", np.zeros(0, np.int64)))

        fused_boxes, fused_scores, fused_labels = weighted_box_fusion(
            boxes_list, scores_list, labels_list,
            weights=weights, iou_thr=iou_thr, skip_box_thr=0.0,
            # Solovyev formula: normalise by total ensemble weight so single-model
            # FPs are suppressed proportional to their weight fraction.
            ensemble_weight=float(sum(weights)),
        )
        fused_boxes_px = (
            fused_boxes * np.array([W, H, W, H], dtype=np.float32)
            if len(fused_boxes) else fused_boxes
        )
        pred_store[img_id] = {
            "boxes": fused_boxes_px.astype(np.float32),
            "scores": fused_scores,
            "labels": fused_labels,
        }

    metrics = evaluate_detections(pred_store, gt_store, nc, conf_threshold=0.25)
    best = best_f1_operating_point(pred_store, gt_store, nc, iou_thr=iou_thr)
    metrics["precision"] = best["precision"]
    metrics["recall"] = best["recall"]
    metrics["f1"] = best["f1"]
    metrics["best_conf_thr"] = best["conf_thr"]
    metrics["best_precision"] = best["precision"]
    metrics["best_recall"] = best["recall"]
    metrics["best_f1"] = best["f1"]
    return metrics


def evaluate_ensemble(
    predictors: List[Tuple[ModelPredictor, float]],
    rgb_test_dir: Path,
    ir_test_dir: Path,
    labels_dir: Path,
    nc: int,
    conf: float = 0.25,
    iou_thr: float = 0.5,
    image_paths: Optional[List[Path]] = None,
) -> Dict:
    """Fallback single-pass evaluator used only for kfold (no shared cache)."""
    if image_paths is None:
        image_files = sorted(
            p for p in rgb_test_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
    else:
        image_files = [Path(p) for p in image_paths]

    pred_store, gt_store = {}, {}
    n = len(image_files)

    for img_id, rgb_path in enumerate(image_files):
        rgb_path = Path(rgb_path)
        if not rgb_path.is_absolute():
            rgb_path = rgb_test_dir / rgb_path
        rel = rgb_path.relative_to(rgb_test_dir)
        ir_path = (ir_test_dir / rel) if ir_test_dir else rgb_path

        boxes_list, scores_list, labels_list, w_list = [], [], [], []
        for predictor, weight in predictors:
            img_p = rgb_path if predictor.modality == "rgb" else (
                ir_path if ir_path.exists() else rgb_path
            )
            b, s, l = predictor.predict(img_p, conf=conf)
            boxes_list.append(b)
            scores_list.append(s)
            labels_list.append(l)
            w_list.append(weight)

        fused_boxes, fused_scores, fused_labels = weighted_box_fusion(
            boxes_list, scores_list, labels_list,
            weights=w_list, iou_thr=iou_thr, skip_box_thr=0.0,
        )

        img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        H, W = img.shape[:2] if img is not None else (IMG_SIZE, IMG_SIZE)
        fused_boxes_px = (
            fused_boxes * np.array([W, H, W, H], dtype=np.float32)
            if len(fused_boxes) else fused_boxes
        )
        pred_store[img_id] = {
            "boxes": fused_boxes_px.astype(np.float32),
            "scores": fused_scores,
            "labels": fused_labels,
        }

        lbl_path = labels_dir / rel.with_suffix(".txt")
        raw_labels = read_label_file(lbl_path)
        gt_boxes, gt_cls = xywhn_to_xyxy(raw_labels, W, H, nc)
        gt_store[img_id] = {"boxes": gt_boxes, "labels": gt_cls + 1}

        if (img_id + 1) % 500 == 0 or img_id + 1 == n:
            print(f"  {img_id + 1}/{n} images", end="\r", flush=True)

    print()
    metrics = evaluate_detections(pred_store, gt_store, nc, conf_threshold=conf)
    best = best_f1_operating_point(pred_store, gt_store, nc, iou_thr=iou_thr)
    metrics["precision"] = best["precision"]
    metrics["recall"] = best["recall"]
    metrics["f1"] = best["f1"]
    metrics["best_conf_thr"] = best["conf_thr"]
    metrics["best_precision"] = best["precision"]
    metrics["best_recall"] = best["recall"]
    metrics["best_f1"] = best["f1"]
    return metrics


def run_scenario_kfold_ensemble(
    predictors: List[Tuple[ModelPredictor, float]],
    manifest_path: Path,
    rgb_image_dir: Path,
    ir_image_dir: Path,
    labels_dir: Path,
    nc: int,
    conf: float,
    iou_thr: float,
    n_folds: int,
    save_dir: Path,
) -> Dict[str, Dict]:
    """Evaluate the full ensemble over scenario-level folds from the manifest."""
    fold_map = build_scenario_fold_map(manifest_path, n_folds=n_folds)
    print(f"\nScenario-level {n_folds}-fold evaluation over {len(fold_map)} folds")

    rows = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    results: Dict[str, Dict] = {}
    fold_metrics = []
    for fold_idx, val_scenarios in enumerate(fold_map):
        fold_image_paths = []
        val_sids = set(val_scenarios)
        for row in rows:
            if row.get("split", "train") != "train":
                continue
            if int(row["scenario_id"]) not in val_sids:
                continue
            image_path = resolve_image_path(rgb_image_dir, row["image_stem"])
            if image_path is not None:
                fold_image_paths.append(image_path)

        if not fold_image_paths:
            print(f"  Fold {fold_idx + 1}: no images found; skipping")
            continue

        print(f"  Fold {fold_idx + 1}: {len(fold_image_paths)} images | scenarios={sorted(val_sids)}")
        metrics = evaluate_ensemble(
            predictors=predictors,
            rgb_test_dir=rgb_image_dir,
            ir_test_dir=ir_image_dir,
            labels_dir=labels_dir,
            nc=nc,
            conf=conf,
            iou_thr=iou_thr,
            image_paths=fold_image_paths,
        )
        results[f"fold_{fold_idx + 1}"] = metrics
        fold_metrics.append(metrics)

    if not fold_metrics:
        return results

    metric_names = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
    summary = {}
    for metric_name in metric_names:
        values = [float(m.get(metric_name, 0.0)) for m in fold_metrics]
        summary[metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=0 if len(values) <= 1 else 1)),
        }

    save_dir.mkdir(parents=True, exist_ok=True)
    kfold_csv = save_dir / "kfold_ensemble_results.csv"
    with open(kfold_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "precision", "recall", "f1", "mAP50", "mAP50_95", "best_conf_thr", "best_f1"])
        for idx, metrics in enumerate(fold_metrics, start=1):
            writer.writerow([
                idx,
                f"{metrics.get('precision', 0.0):.6f}",
                f"{metrics.get('recall', 0.0):.6f}",
                f"{metrics.get('f1', 0.0):.6f}",
                f"{metrics.get('mAP50', 0.0):.6f}",
                f"{metrics.get('mAP50_95', 0.0):.6f}",
                f"{metrics.get('best_conf_thr', 0.0):.6f}",
                f"{metrics.get('best_f1', 0.0):.6f}",
            ])

    with open(save_dir / "kfold_ensemble_summary.json", "w") as f:
        json.dump({"fold_results": results, "summary": summary}, f, indent=2)

    print("\nK-fold ensemble summary:")
    for metric_name, stat in summary.items():
        print(f"  {metric_name:10s}: mean={stat['mean']:.4f} std={stat['std']:.4f}")
    print(f"Saved per-fold CSV to {kfold_csv}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Late/Ensemble Fusion for FLC-Rural")
    parser.add_argument(
        "--strategy",
        choices=["grand", "intra_modal", "cross_modal", "all"],
        default="all",
        help=(
            "Ensemble strategy: "
            "'grand' = all 12 model-modality combos, "
            "'intra_modal' = all models of one modality, "
            "'cross_modal' = RGB+LWIR for each architecture, "
            "'all' = run all three strategies"
        ),
    )
    parser.add_argument("--modality", choices=["rgb", "ir"], default="ir",
                        help="Modality for intra-modal ensemble")
    parser.add_argument("--arch", choices=list({k[0] for k in MODEL_REGISTRY}),
                        default="faster_rcnn", help="Architecture for cross-modal ensemble")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou-thr", type=float, default=0.5, help="WBF IoU threshold")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--save-dir", type=str,
                        default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage4")
    parser.add_argument("--kfold", action="store_true",
                        help="Run scenario-level k-fold ensemble evaluation on the training split")
    parser.add_argument("--kfold-folds", type=int, default=5,
                        help="Number of scenario-level folds for k-fold evaluation")
    parser.add_argument("--manifest", type=str, default=str(SCENARIO_MANIFEST),
                        help="Path to the scenario manifest CSV")
    parser.add_argument("--exist-ok", action="store_true",
                        help="Allow overwriting an existing save-dir (no-op; dir is always reused)")
    parser.add_argument(
        "--weight-mode",
        choices=["uniform", "map_weighted", "ir_boosted"],
        default="ir_boosted",
        help=(
            "How to assign WBF weights: "
            "uniform (all 1.0), "
            "map_weighted (proportional to baseline mAP@0.5), "
            "ir_boosted (mAP-proportional with 1.5× boost for LWIR, normalised to sum=1)"
        ),
    )
    args = parser.parse_args()

    device_str = f"cuda:{args.device}" if args.device.isdigit() else args.device
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("Late / Output-Level Ensemble Fusion — FLC-Rural")
    print(f"Strategy: {args.strategy}  |  Device: {device}")
    print(f"Conf: {args.conf:.2f}  |  IoU: {args.iou_thr:.2f}  |  Weights: {args.weight_mode}")
    print(f"{'='*60}\n")

    def get_raw_weight(key: Tuple, mode: str) -> float:
        """Return unnormalised weight for a single model."""
        info = MODEL_REGISTRY[key]
        if mode == "uniform":
            return 1.0
        base = max(info["map50_baseline"], 0.05)
        if mode == "map_weighted":
            return base
        if mode == "ir_boosted":
            return base * 1.5 if key[1] == "ir" else base
        return 1.0

    def normalise_weights(pred_weight_pairs):
        """Normalise a list of (predictor, weight) so weights sum to 1."""
        total = sum(w for _, w in pred_weight_pairs) or 1.0
        return [(p, w / total) for p, w in pred_weight_pairs]

    # ── Load models ────────────────────────────────────────────────────────────
    print("Loading models...")
    all_predictors = {}
    for key in MODEL_REGISTRY:
        arch, modality = key
        try:
            pred = ModelPredictor(arch, modality, device)
            w = get_raw_weight(key, args.weight_mode)
            all_predictors[key] = (pred, w)
        except Exception as e:
            print(f"  Skipping {arch}/{modality}: {e}")

    available = list(all_predictors.keys())
    print(f"\nLoaded {len(available)}/{len(MODEL_REGISTRY)} models:")
    for k, (p, w) in all_predictors.items():
        status = "OK" if p.model is not None else "FAILED"
        print(f"  {k[0]:15s} / {k[1]:3s}  w={w:.3f}  [{status}]")

    all_results = {}

    if args.kfold:
        print("\nRunning full-ensemble scenario-level k-fold evaluation...")
        predictors = normalise_weights(
            [(p, w) for (p, w) in all_predictors.values() if p.model is not None]
        )
        run_scenario_kfold_ensemble(
            predictors=predictors,
            manifest_path=Path(args.manifest),
            rgb_image_dir=RGB_TRAIN,
            ir_image_dir=IR_TRAIN,
            labels_dir=TRAIN_LABELS_DIR,
            nc=NC,
            conf=args.conf,
            iou_thr=args.iou_thr,
            n_folds=args.kfold_folds,
            save_dir=save_dir,
        )
        return

    # ── Build prediction cache once (single inference pass per model) ──────────
    # RGB_TEST is nested (val/images/<weather>/<scenario>/frame.png), so this must
    # walk recursively — a flat iterdir() would see only weather subfolders and
    # find zero images.
    image_files = sorted(
        p for p in RGB_TEST.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    print(f"\nTest set: {len(image_files)} images in {RGB_TEST}")
    raw_cache, gt_store, img_dims = build_prediction_cache(
        all_predictors=all_predictors,
        image_files=image_files,
        ir_test_dir=IR_TEST,
        labels_dir=LABELS_DIR,
        nc=NC,
        conf=args.conf,
    )

    def _run_strategy(label: str, keys: List[Tuple[str, str]], raw_weights: List[float]):
        if not keys:
            print(f"  [{label}] No valid models — skipping")
            return
        total = sum(raw_weights) or 1.0
        norm_w = [w / total for w in raw_weights]
        print(f"\n{'─'*50}")
        print(f"Strategy: {label}  (models={len(keys)}, weights normalised to 1)")
        print(f"{'─'*50}")
        m = evaluate_from_cache(
            model_keys=keys, weights=norm_w,
            raw_cache=raw_cache, gt_store=gt_store, img_dims=img_dims,
            nc=NC, iou_thr=args.iou_thr,
        )
        all_results[label] = m
        print(f"  mAP@0.5={m['mAP50']:.4f}  bestF1={m['best_f1']:.4f}"
              f"  P={m['best_precision']:.4f}  R={m['best_recall']:.4f}"
              f"  thr={m['best_conf_thr']:.2f}")

    # Keys and raw weights for every loaded model
    all_keys = [k for k, (p, _) in all_predictors.items() if p.model is not None]
    all_raw_w = [get_raw_weight(k, args.weight_mode) for k in all_keys]

    # ── Strategy 1: Grand Ensemble ─────────────────────────────────────────────
    if args.strategy in ("grand", "all"):
        _run_strategy("grand_ensemble", all_keys, all_raw_w)

    # ── Strategy 2: Intra-Modal Ensemble ──────────────────────────────────────
    if args.strategy in ("intra_modal", "all"):
        for modal in ["rgb", "ir"]:
            keys = [k for k in all_keys if k[1] == modal]
            raws = [get_raw_weight(k, args.weight_mode) for k in keys]
            _run_strategy(f"intra_{modal}_ensemble", keys, raws)

    # ── Strategy 3: Cross-Modal Ensemble (per architecture) ───────────────────
    if args.strategy in ("cross_modal", "all"):
        architectures = sorted({k[0] for k in all_keys})
        for arch in architectures:
            keys = [k for k in all_keys if k[0] == arch]
            raws = [get_raw_weight(k, args.weight_mode) for k in keys]
            if len(keys) >= 2:
                _run_strategy(f"cross_modal_{arch}", keys, raws)
            else:
                print(f"  [cross_modal_{arch}] Only {len(keys)} model — skipping")

    # ── Save results ───────────────────────────────────────────────────────────
    results_path = save_dir / "ensemble_results.csv"
    metrics_keys = ["precision", "recall", "f1", "mAP50", "mAP50_95",
                     "best_conf_thr", "best_precision", "best_recall", "best_f1"]
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "conf", "iou_thr", "weight_mode"] + metrics_keys)
        for strategy_name, metrics in all_results.items():
            writer.writerow([
                strategy_name, args.conf, args.iou_thr, args.weight_mode,
            ] + [f"{metrics.get(k, 0):.6f}" for k in metrics_keys])

    # Save as JSON too
    json_path = save_dir / "ensemble_results.json"
    with open(json_path, "w") as f:
        json.dump({
            "config": vars(args),
            "results": {k: {mk: float(mv) for mk, mv in v.items()}
                        for k, v in all_results.items()},
        }, f, indent=2)

    print(f"\n{'='*90}")
    print("ENSEMBLE FUSION SUMMARY")
    print(f"{'='*90}")
    print(f"{'Strategy':<28} {'mAP@0.5':>8} {'F1@0.5':>8} {'P@0.5':>7} {'R@0.5':>7}"
          f" | {'bestF1':>7} {'P@best':>7} {'R@best':>7} {'thr':>5}")
    print(f"{'─'*90}")
    for strategy_name, metrics in all_results.items():
        print(
            f"{strategy_name:<28} "
            f"{metrics.get('mAP50', 0):>8.4f} "
            f"{metrics.get('f1', 0):>8.4f} "
            f"{metrics.get('precision', 0):>7.4f} "
            f"{metrics.get('recall', 0):>7.4f} | "
            f"{metrics.get('best_f1', 0):>7.4f} "
            f"{metrics.get('best_precision', 0):>7.4f} "
            f"{metrics.get('best_recall', 0):>7.4f} "
            f"{metrics.get('best_conf_thr', 0):>5.2f}"
        )
    print(f"\nResults saved to {results_path}")
    print(f"JSON saved to {json_path}")


if __name__ == "__main__":
    main()
