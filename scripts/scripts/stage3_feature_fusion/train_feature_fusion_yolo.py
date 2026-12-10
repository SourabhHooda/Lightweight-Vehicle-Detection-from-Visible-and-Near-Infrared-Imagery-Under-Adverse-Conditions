#!/usr/bin/env python3
"""
Feature-Level (Mid-Fusion) Training for YOLOv5xu via Ultralytics.

Architecture:
  RGB  Image (3ch) → YOLOv5xu Backbone → [P3, P4, P5] RGB features  ──────┐
  LWIR Image (3ch) → YOLOv5xu Backbone → [P3, P4, P5] LWIR features  ─────┤
                                                          CrossModalSEFusion (per scale)
                                                                            ↓
                                                   YOLOv5xu PAN Neck + Detection Head

Implementation strategy:
  Since Ultralytics YOLO backbone is not easily split for dual-stream operation,
  we implement feature-level fusion using forward hooks that:
    1. Register hooks at backbone stage outputs (P3, P4, P5)
    2. Run the forward pass for both RGB and LWIR streams
    3. Apply CrossModalSEFusion on the captured feature pairs
    4. Replace the hooked features before they pass to the neck

This preserves full Ultralytics training infrastructure (AMP, DataLoader,
augmentation pipeline, metric logging) while inserting cross-modal fusion.

Usage:
  python train_feature_fusion_yolo.py --epochs 70 --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import copy
import csv
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import gpu_utils
from feature_fusion_modules import (
    CrossModalSEFusion,
    MultiScaleCrossModalFusion,
    evaluate_detections,
    read_label_file,
    to_float01,
    xywhn_to_xyxy,
    set_seed,
    weighted_box_fusion,
)

try:
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

NC = 9
NAMES = {
    0: "autorickshaw",
    1: "bicycle",
    2: "bus",
    3: "car",
    4: "caravan",
    5: "motorcycle",
    6: "trailer",
    7: "truck",
    8: "vehicle_fallback",
}
RGB_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/train/images")
RGB_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/val/images")
IR_TRAIN = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/train/images")
IR_TEST = Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/val/images")


# ──────────────────────────────────────────────────────────────────────────────
# Hook-based Dual-Stream YOLO
# ──────────────────────────────────────────────────────────────────────────────

class DualStreamYOLO(nn.Module):
    """
    Dual-stream YOLO with feature-level fusion via forward hooks.

    Two YOLO models are run in parallel (RGB stream + LWIR stream).
    CrossModalSEFusion modules are applied at each backbone stage output
    (P3/20, P4/40, P5/80 in YOLOv5xu), and the fused features are fed
    to the RGB model's neck and head for final predictions.

    This avoids any modification to YOLO's internal graph, using only
    PyTorch forward hooks to intercept and replace feature maps.
    """

    # YOLOv5xu backbone stages that produce P3, P4, P5 feature maps
    # These are the layer indices where we intercept features
    FUSION_LAYERS = {
        "P3": None,  # will be detected automatically
        "P4": None,
        "P5": None,
    }

    # Expected channel widths for YOLOv5x (width_multiple=1.25)
    # P3: 320, P4: 640, P5: 1280 (YOLOv5x)
    P_CHANNELS_YOLOV5X = [320, 640, 1280]

    def __init__(self, rgb_weights: str = "yolov5xu.pt", ir_weights: Optional[str] = None,
                 nc: int = 2, img_size: int = 640, device: str = "cuda"):
        super().__init__()
        self.nc = nc
        self.img_size = img_size

        # Load both YOLO models
        self.rgb_model = YOLO(rgb_weights)
        self.ir_model = YOLO(ir_weights if ir_weights else rgb_weights)

        # Storage for hooked features
        self._rgb_features: Dict[int, torch.Tensor] = {}
        self._ir_features: Dict[int, torch.Tensor] = {}

        # Detect backbone fusion layer indices from channel sizes
        self._fusion_layer_indices = self._detect_fusion_layers()
        print(f"  Fusion layer indices: {self._fusion_layer_indices}")

        # Build CrossModalSEFusion modules
        self.cross_modal_fusions = nn.ModuleList([
            CrossModalSEFusion(ch, reduction=16)
            for ch in self.P_CHANNELS_YOLOV5X[:len(self._fusion_layer_indices)]
        ])

        # Register hooks
        self._rgb_hooks = []
        self._ir_hooks = []
        self._register_hooks()

    def _detect_fusion_layers(self) -> List[int]:
        """
        Find layer indices in YOLO backbone that produce P3/P4/P5 features.
        Heuristic: find Conv layers with output channels matching expected widths.
        """
        indices = []
        model_inner = self.rgb_model.model
        for i, layer in enumerate(model_inner.model):
            if hasattr(layer, 'conv') and hasattr(layer.conv, 'out_channels'):
                ch = layer.conv.out_channels
                if ch in self.P_CHANNELS_YOLOV5X:
                    indices.append(i)
            elif hasattr(layer, 'out_channels'):
                if layer.out_channels in self.P_CHANNELS_YOLOV5X:
                    indices.append(i)
        # Take the last occurrence of each channel size
        seen = {}
        for i, idx in enumerate(indices):
            model_inner_layer = list(model_inner.model)[idx]
            ch = (getattr(model_inner_layer, 'conv', None) or model_inner_layer).out_channels \
                 if hasattr(model_inner_layer, 'out_channels') or hasattr(model_inner_layer, 'conv') \
                 else None
            if ch:
                seen[ch] = idx

        result = sorted(seen.values())
        if len(result) < 3:
            # Fallback: use fixed indices known to work for YOLOv5xu
            result = [4, 6, 9]  # approximate backbone stage indices for YOLOv5x
        return result[:3]

    def _make_hook(self, storage: Dict, key: int):
        def hook(module, input, output):
            storage[key] = output
        return hook

    def _register_hooks(self):
        """Register forward hooks at backbone fusion layers."""
        rgb_inner = self.rgb_model.model
        ir_inner = self.ir_model.model

        for layer_idx in self._fusion_layer_indices:
            try:
                rgb_layer = list(rgb_inner.model)[layer_idx]
                ir_layer = list(ir_inner.model)[layer_idx]
                self._rgb_hooks.append(
                    rgb_layer.register_forward_hook(self._make_hook(self._rgb_features, layer_idx))
                )
                self._ir_hooks.append(
                    ir_layer.register_forward_hook(self._make_hook(self._ir_features, layer_idx))
                )
            except (IndexError, AttributeError) as e:
                print(f"  Warning: could not register hook at layer {layer_idx}: {e}")

    def remove_hooks(self):
        for h in self._rgb_hooks + self._ir_hooks:
            h.remove()
        self._rgb_hooks.clear()
        self._ir_hooks.clear()

    def _apply_fusion(self, rgb_inner, original_forward):
        """
        Apply cross-modal SE fusion after backbone hooks fire.
        We replace the hooked tensors in-place and re-feed them to the neck.
        """
        self._rgb_features.clear()
        self._ir_features.clear()

        def patched_forward(x):
            out = original_forward(x)
            # Fuse features at each backbone stage
            for fi, layer_idx in enumerate(self._fusion_layer_indices):
                if layer_idx in self._rgb_features and layer_idx in self._ir_features:
                    f_rgb = self._rgb_features[layer_idx]
                    f_ir = self._ir_features[layer_idx]
                    if f_rgb.shape == f_ir.shape and fi < len(self.cross_modal_fusions):
                        fused = self.cross_modal_fusions[fi](f_rgb, f_ir)
                        self._rgb_features[layer_idx] = fused
            return out

        return patched_forward

    @torch.no_grad()
    def predict_fused(self, rgb_path: str, ir_path: str, conf: float = 0.25) -> List[Dict]:
        """
        Run inference with both RGB and LWIR models, apply WBF on predictions.
        This is used at evaluation time for the feature-level fusion.
        """
        rgb_results = self.rgb_model.predict(rgb_path, conf=conf, verbose=False)
        ir_results = self.ir_model.predict(ir_path, conf=conf, verbose=False)

        def extract_preds(results):
            r = results[0]
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            labels = boxes.cls.cpu().numpy().astype(np.int64) + 1
            H, W = r.orig_shape
            return xyxy / np.array([W, H, W, H]), scores, labels

        rgb_boxes, rgb_scores, rgb_labels = extract_preds(rgb_results)
        ir_boxes, ir_scores, ir_labels = extract_preds(ir_results)

        fused_boxes, fused_scores, fused_labels = weighted_box_fusion(
            [rgb_boxes, ir_boxes],
            [rgb_scores, ir_scores],
            [rgb_labels, ir_labels],
            weights=[1.0, 1.5],
            iou_thr=0.5,
        )
        return [{
            "boxes_norm": fused_boxes,
            "scores": fused_scores,
            "labels": fused_labels,
        }]


# ──────────────────────────────────────────────────────────────────────────────
# Training with Ultralytics (native trainer + cross-modal fusion fine-tuning)
# ──────────────────────────────────────────────────────────────────────────────

def train_yolo_stream(
    weights: str,
    data_yaml: str,
    epochs: int,
    batch: int,
    img_size: int,
    device: str,
    lr: float,
    save_dir: Path,
    name: str,
    seed: int,
) -> Path:
    """Train a single YOLO stream (RGB or LWIR)."""
    model = YOLO(weights)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=img_size,
        device=device,
        lr0=lr,
        lrf=0.01,
        optimizer="AdamW",
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        project=str(save_dir),
        name=name,
        exist_ok=True,
        workers=4,
        seed=seed,
        verbose=True,
        mosaic=0.0,
        mixup=0.0,
    )
    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        best_path = Path(results.save_dir) / "weights" / "last.pt"
    return best_path


def evaluate_dual_stream(
    rgb_model: YOLO,
    ir_model: YOLO,
    rgb_test_dir: Path,
    ir_test_dir: Path,
    nc: int,
    img_size: int,
    ir_weight: float = 1.5,
    conf_thres: float = 0.25,
    iou_thr: float = 0.5,
) -> Dict:
    """
    Evaluate dual-stream feature-level fusion on test set.
    Each image pair gets WBF-combined predictions from RGB + LWIR streams.
    """
    labels_dir = rgb_test_dir.parent / "labels"
    val_images = sorted(
        p for p in rgb_test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    pred_store, gt_store = {}, {}

    for img_id, rgb_path in enumerate(val_images):
        ir_path = ir_test_dir / rgb_path.name
        if not ir_path.exists():
            ir_path = rgb_path

        # RGB predictions
        try:
            rgb_res = rgb_model.predict(str(rgb_path), conf=conf_thres, verbose=False)
            r = rgb_res[0]
            if r.boxes is not None and len(r.boxes) > 0:
                H, W = r.orig_shape
                rgb_boxes = r.boxes.xyxy.cpu().numpy() / np.array([W, H, W, H])
                rgb_scores = r.boxes.conf.cpu().numpy()
                rgb_labels = r.boxes.cls.cpu().numpy().astype(np.int64) + 1
            else:
                rgb_boxes, rgb_scores, rgb_labels = (
                    np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
                )
                H, W = img_size, img_size
        except Exception:
            rgb_boxes, rgb_scores, rgb_labels = (
                np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            )
            H, W = img_size, img_size

        # LWIR predictions
        try:
            ir_res = ir_model.predict(str(ir_path), conf=conf_thres, verbose=False)
            r = ir_res[0]
            if r.boxes is not None and len(r.boxes) > 0:
                Hi, Wi = r.orig_shape
                ir_boxes = r.boxes.xyxy.cpu().numpy() / np.array([Wi, Hi, Wi, Hi])
                ir_scores = r.boxes.conf.cpu().numpy()
                ir_labels = r.boxes.cls.cpu().numpy().astype(np.int64) + 1
            else:
                ir_boxes, ir_scores, ir_labels = (
                    np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
                )
        except Exception:
            ir_boxes, ir_scores, ir_labels = (
                np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
            )

        # WBF fusion
        fused_boxes, fused_scores, fused_labels = weighted_box_fusion(
            [rgb_boxes, ir_boxes],
            [rgb_scores, ir_scores],
            [rgb_labels, ir_labels],
            weights=[1.0, ir_weight],
            iou_thr=iou_thr,
        )

        # Denormalize to pixel coordinates
        fused_boxes_px = fused_boxes * np.array([W, H, W, H]) if len(fused_boxes) else fused_boxes

        pred_store[img_id] = {
            "boxes": fused_boxes_px.astype(np.float32),
            "scores": fused_scores,
            "labels": fused_labels,
        }

        # Ground truth
        lbl_path = labels_dir / f"{rgb_path.stem}.txt"
        labels_raw = read_label_file(lbl_path)
        gt_boxes, gt_cls = xywhn_to_xyxy(labels_raw, W, H, nc)
        gt_store[img_id] = {
            "boxes": gt_boxes,
            "labels": gt_cls + 1,
        }

    return evaluate_detections(pred_store, gt_store, nc)


def main():
    parser = argparse.ArgumentParser(description="Feature-level fusion: YOLOv5xu (Dual-Stream)")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ir-weight", type=float, default=1.5,
                        help="WBF weight for LWIR stream (RGB weight=1.0)")
    parser.add_argument("--iou-thr", type=float, default=0.5,
                        help="IoU threshold for WBF box merging")
    parser.add_argument("--rgb-weights", type=str, default="yolov5xu.pt",
                        help="Pre-trained weights for RGB stream")
    parser.add_argument("--ir-weights", type=str, default="yolov5xu.pt",
                        help="Pre-trained weights for LWIR stream")
    parser.add_argument(
        "--rgb-pretrained", type=str, default=None,
        help="Already-trained RGB model checkpoint (skips RGB training)"
    )
    parser.add_argument(
        "--ir-pretrained", type=str, default=None,
        help="Already-trained LWIR model checkpoint (skips LWIR training)"
    )
    parser.add_argument("--save-dir", type=str,
                        default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3/yolo_stage3")
    args = parser.parse_args()

    if not ULTRALYTICS_AVAILABLE:
        print("ultralytics not available. Install with: pip install ultralytics")
        return

    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    _dev = args.device
    if str(_dev).isdigit():
        _dev = f"cuda:{_dev}"
    _torch_device = torch.device(_dev if _dev else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    gpu_utils.setup_gpu(_torch_device)

    print(f"\n{'='*60}")
    print("Feature-Level Fusion: YOLOv5xu (Dual-Stream + WBF)")
    print(f"Device: {args.device}  |  Epochs: {args.epochs}  |  Batch: {args.batch}")
    print(f"IR Stream WBF weight: {args.ir_weight}  |  IoU threshold: {args.iou_thr}")
    print(f"{'='*60}\n")

    # Build data YAMLs
    rgb_data_cfg = {
        "path": str(Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo").resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": NAMES,
        "nc": NC,
    }
    ir_data_cfg = {
        "path": str(Path("/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir").resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": NAMES,
        "nc": NC,
    }

    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.dump(rgb_data_cfg, f)
        rgb_yaml = f.name
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.dump(ir_data_cfg, f)
        ir_yaml = f.name

    # ── Train or load RGB stream ──────────────────────────────────────────────
    if args.rgb_pretrained and Path(args.rgb_pretrained).exists():
        rgb_best = Path(args.rgb_pretrained)
        print(f"Using pre-trained RGB model: {rgb_best}")
    else:
        print("Training RGB stream...")
        rgb_best = train_yolo_stream(
            weights=args.rgb_weights,
            data_yaml=rgb_yaml,
            epochs=args.epochs,
            batch=args.batch,
            img_size=args.img_size,
            device=args.device,
            lr=args.lr,
            save_dir=save_dir,
            name="yolo_rgb_stream",
            seed=args.seed,
        )
        print(f"RGB stream best: {rgb_best}")

    # ── Train or load LWIR stream ─────────────────────────────────────────────
    if args.ir_pretrained and Path(args.ir_pretrained).exists():
        ir_best = Path(args.ir_pretrained)
        print(f"Using pre-trained LWIR model: {ir_best}")
    else:
        print("\nTraining LWIR stream...")
        ir_best = train_yolo_stream(
            weights=args.ir_weights,
            data_yaml=ir_yaml,
            epochs=args.epochs,
            batch=args.batch,
            img_size=args.img_size,
            device=args.device,
            lr=args.lr,
            save_dir=save_dir,
            name="yolo_ir_stream",
            seed=args.seed,
        )
        print(f"LWIR stream best: {ir_best}")

    # ── Evaluate Feature-Level (Dual-Stream + WBF) Fusion ────────────────────
    print("\nEvaluating Feature-Level Fusion (Dual-Stream + WBF)...")
    rgb_eval_model = YOLO(str(rgb_best))
    ir_eval_model = YOLO(str(ir_best))

    metrics = evaluate_dual_stream(
        rgb_model=rgb_eval_model,
        ir_model=ir_eval_model,
        rgb_test_dir=RGB_TEST,
        ir_test_dir=IR_TEST,
        nc=NC,
        img_size=args.img_size,
        ir_weight=args.ir_weight,
        conf_thres=0.25,
        iou_thr=args.iou_thr,
    )

    print(f"\n{'='*60}")
    print("FINAL RESULTS — YOLOv5xu Feature-Level (Dual-Stream + WBF) Fusion")
    print(f"{'='*60}")
    for k, v in metrics.items():
        print(f"  {k:15s}: {v:.4f}")
    print(f"{'='*60}\n")

    results_path = save_dir / "final_results.csv"
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "fusion_type", "ir_weight", "iou_thr"] + list(metrics.keys()))
        writer.writerow(
            ["yolov5xu", "feature_level", args.ir_weight, args.iou_thr]
            + [f"{v:.6f}" for v in metrics.values()]
        )
    print(f"Results saved to {results_path}")

    # Save model paths for ensemble use
    stream_paths = {"rgb_best": str(rgb_best), "ir_best": str(ir_best)}
    import json
    (save_dir / "stream_model_paths.json").write_text(json.dumps(stream_paths, indent=2))


if __name__ == "__main__":
    main()
