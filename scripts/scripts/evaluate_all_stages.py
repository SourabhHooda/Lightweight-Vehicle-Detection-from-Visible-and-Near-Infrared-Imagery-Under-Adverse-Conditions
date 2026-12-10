#!/usr/bin/env python3
"""
Unified multi-stage vehicle detection evaluator.

Runs every trained checkpoint across all 4 experiment stages (stage1 single-
modality, stage2 input-level fusion, stage3 feature-level fusion, stage4
ensemble) on the held-out test set and writes results incrementally to
/home/faculty1/Sourabh/vehicle/tests/ so progress can be tracked continuously
(tail -f the log, or re-read the CSV at any point).

Reuses evaluate_vehicle.py's coco_evaluate() (pycocotools-based COCO mAP),
collate_fn, dataset-loading pattern and constants for stage1, and applies the
exact same eval math (via the same coco_evaluate helper) to the new stage2/3
loaders built here — only how preds/gts are constructed differs per stage.

Usage:
  python evaluate_all_stages.py --device 0 [--stages 1 2 3 4] [--conf 0.001] [--workers 4]
"""

import argparse
import csv
import gc
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).parent
for p in (HERE, HERE / "stage2_input_fusion", HERE / "stage3_feature_fusion"):
    sys.path.insert(0, str(p))

import evaluate_vehicle as ev  # noqa: E402  (stage1 reuse: coco_evaluate, dataset pattern, constants)

# ── Shared constants (reused from evaluate_vehicle.py — single source of truth) ──
DATASET_ROOT  = ev.DATASET_ROOT
CONDITIONS    = ev.CONDITIONS
VEHICLE_NC    = ev.VEHICLE_NC
VEHICLE_NAMES = ev.VEHICLE_NAMES
IMG_SIZE      = ev.IMG_SIZE
coco_evaluate = ev.coco_evaluate
collate_fn    = ev.collate_fn
SEP_CKPT      = ev.CKPT_DIR

STAGE2_CKPT = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage2")
STAGE3_CKPT = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3")
STAGE4_CKPT = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage4")
TESTS_DIR   = Path("/home/faculty1/Sourabh/vehicle/tests")

COMBINED_CSV = TESTS_DIR / "eval_results_all_stages.csv"

CSV_FIELDS = [
    "stage", "model", "modality",
    "overall_map50", "overall_map50_95",
    "fog_map50", "fog_map50_95",
    "lowlight_map50", "lowlight_map50_95",
    "rain_map50", "rain_map50_95",
    "snow_map50", "snow_map50_95",
    "notes",
]

ALL_ROWS = []  # accumulated in-process; rewritten to disk after every model


# ── Incremental CSV writer ──────────────────────────────────────────────────
def _row_from_metrics(stage, model, modality, metrics, notes=""):
    row = {"stage": stage, "model": model, "modality": modality, "notes": notes}
    for key in ["overall"] + CONDITIONS:
        m = metrics.get(key, {"map50": 0.0, "map50_95": 0.0})
        row[f"{key}_map50"]    = round(float(m.get("map50", 0.0)), 6)
        row[f"{key}_map50_95"] = round(float(m.get("map50_95", 0.0)), 6)
    return row


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def add_row_and_flush(stage, model, modality, metrics, notes=""):
    TESTS_DIR.mkdir(parents=True, exist_ok=True)
    row = _row_from_metrics(stage, model, modality, metrics, notes)
    ALL_ROWS.append(row)
    _write_csv(COMBINED_CSV, ALL_ROWS)
    stage_rows = [r for r in ALL_ROWS if r["stage"] == stage]
    _write_csv(TESTS_DIR / f"eval_{stage}.csv", stage_rows)
    print(f"  [csv] {stage}/{model}/{modality}: "
          f"overall mAP50={row['overall_map50']:.4f}  mAP50-95={row['overall_map50_95']:.4f}"
          + (f"  [{notes}]" if notes else ""))
    return row


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — single modality (delegates to the fixed evaluate_vehicle.py)
# ══════════════════════════════════════════════════════════════════════════
def run_stage1(device, conf, workers):
    print("\n" + "=" * 78)
    print("STAGE 1 — single modality (rgb / nir)")
    print("=" * 78)
    for model_type, modality, ckpt_fname in ev.MODELS_TO_EVAL:
        ckpt_path = SEP_CKPT / ckpt_fname
        if not ckpt_path.exists():
            print(f"  SKIP stage1 {model_type}/{modality}: {ckpt_path} not found")
            add_row_and_flush("stage1", model_type, modality, {}, notes=f"SKIPPED: checkpoint not found ({ckpt_path})")
            continue
        try:
            metrics = ev.evaluate_one(model_type, modality, ckpt_path, device, conf, workers)
            add_row_and_flush("stage1", model_type, modality, metrics)
        except Exception as e:
            print(f"  ERROR stage1 {model_type}/{modality}: {e}")
            traceback.print_exc()
            add_row_and_flush("stage1", model_type, modality, {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache()
            gc.collect()


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — input-level (4-channel RGB+NIR concat) fusion
# ══════════════════════════════════════════════════════════════════════════
class FusionTestDataset(Dataset):
    """
    Pairs dataset/rgb/test/<cond>/image/... with dataset/nir/test/<cond>/image/...
    on matching relative path, returning a 4-channel [R,G,B,NIR] float tensor
    in [0,1] — RGB channel order (BGR->RGB converted), matching every stage2
    torchvision/HF fusion training script's own dataset (FusionFasterRCNNDataset,
    FusionDeformableDETRDataset, etc., all of which do cv2.cvtColor(BGR2RGB)
    before dstacking with NIR).

    The two ultralytics-native archs (yolov5xu-fusion, rtdetr-fusion) were
    instead trained on a BGR+NIR cache (train_yolov5xu_rgb_ir.py's fuse_one()
    reads RGB via plain cv2.imread(IMREAD_COLOR) with no BGR2RGB conversion
    before dstacking) — infer_fusion_ultralytics() below swaps the first 3
    channels back to BGR right before predict() to match that, mirroring how
    stage1's infer_rtdetr already handles this same BGR/RGB convention split.
    """

    def __init__(self, condition: str, img_size: int = IMG_SIZE):
        self.rgb_base = DATASET_ROOT / "rgb" / "test" / condition / "image"
        self.nir_base = DATASET_ROOT / "nir" / "test" / condition / "image"
        self.lbl_base = DATASET_ROOT / "rgb" / "test" / condition / "labels"
        self.img_size = img_size

        self.samples = []
        img_id = 0
        for scene in sorted(self.rgb_base.iterdir()) if self.rgb_base.exists() else []:
            if not scene.is_dir():
                continue
            for img_path in sorted(scene.glob("*.png")):
                rel = img_path.relative_to(self.rgb_base)
                nir_path = self.nir_base / rel
                if not nir_path.exists():
                    continue
                lbl_path = (self.lbl_base / rel).with_suffix(".txt")
                self.samples.append((img_path, nir_path, lbl_path, img_id))
                img_id += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, nir_path, lbl_path, img_id = self.samples[idx]

        rgb = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if rgb is None:
            rgb = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        nir = cv2.imread(str(nir_path), cv2.IMREAD_UNCHANGED)
        if nir is None:
            nir = np.zeros(rgb.shape[:2], dtype=np.uint8)
        if nir.ndim == 3:
            nir = cv2.cvtColor(nir[:, :, :3], cv2.COLOR_BGR2GRAY)
        if nir.shape[:2] != rgb.shape[:2]:
            nir = cv2.resize(nir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        nir = cv2.resize(nir, (self.img_size, self.img_size))

        rgb_f = rgb.astype(np.float32) / (65535.0 if rgb.dtype == np.uint16 else 255.0)
        nir_f = nir.astype(np.float32) / (65535.0 if nir.dtype == np.uint16 else 255.0)
        fused = np.dstack([rgb_f, nir_f]).astype(np.float32)  # H,W,4
        img_t = torch.from_numpy(fused.transpose(2, 0, 1)).float()

        boxes, labels = [], []
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = map(float, parts[:5])
                x1 = (cx - w / 2) * self.img_size
                y1 = (cy - h / 2) * self.img_size
                x2 = (cx + w / 2) * self.img_size
                y2 = (cy + h / 2) * self.img_size
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))

        gt_boxes  = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        gt_labels = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        return img_t, gt_boxes, gt_labels, img_id


def build_faster_rcnn_fusion(nc: int = VEHICLE_NC) -> nn.Module:
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    rgb_mean, rgb_std = [0.5099, 0.5172, 0.4905], [0.2525, 0.2566, 0.2856]
    image_mean, image_std = rgb_mean + [0.3153], rgb_std + [0.0451]
    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                                        image_mean=rgb_mean, image_std=rgb_std)
    old = model.backbone.body.conv1
    model.backbone.body.conv1 = nn.Conv2d(4, old.out_channels, kernel_size=old.kernel_size,
                                           stride=old.stride, padding=old.padding, bias=old.bias is not None)
    model.transform.image_mean = image_mean
    model.transform.image_std = image_std
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, nc + 1)
    return model


def build_fcos_fusion(nc: int = VEHICLE_NC) -> nn.Module:
    import functools
    from torchvision.models.detection import fcos_resnet50_fpn
    from torchvision.models.detection.fcos import FCOSClassificationHead
    # fcos_fusion (unlike faster_rcnn/retinanet fusion) keeps plain ImageNet
    # stats for the RGB portion — matches train_fcos_rgb_ir.py exactly.
    rgb_mean, rgb_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    image_mean, image_std = rgb_mean + [0.3153], rgb_std + [0.0451]
    model = fcos_resnet50_fpn(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                               image_mean=rgb_mean, image_std=rgb_std, num_classes=91)
    old = model.backbone.body.conv1
    model.backbone.body.conv1 = nn.Conv2d(4, old.out_channels, kernel_size=old.kernel_size,
                                           stride=old.stride, padding=old.padding, bias=old.bias is not None)
    model.transform.image_mean = image_mean
    model.transform.image_std = image_std
    in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = FCOSClassificationHead(in_channels, num_anchors, nc + 1)
    return model


def build_retinanet_fusion(nc: int = VEHICLE_NC) -> nn.Module:
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    image_mean, image_std = [0.5099, 0.5172, 0.4905, 0.3153], [0.2525, 0.2566, 0.2856, 0.0451]
    model = retinanet_resnet50_fpn_v2(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                                       image_mean=image_mean[:3], image_std=image_std[:3], num_classes=91)
    old = model.backbone.body.conv1
    model.backbone.body.conv1 = nn.Conv2d(4, old.out_channels, kernel_size=old.kernel_size,
                                           stride=old.stride, padding=old.padding, bias=old.bias is not None)
    model.transform.image_mean = image_mean
    model.transform.image_std = image_std
    in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(in_channels, num_anchors, nc + 1)
    return model


DEF_DETR_FUSION_MEAN = [0.5099, 0.5172, 0.4905, 0.3153]
DEF_DETR_FUSION_STD  = [0.2525, 0.2566, 0.2856, 0.0451]


def build_def_detr_fusion(nc: int = VEHICLE_NC) -> nn.Module:
    from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection
    cfg = DeformableDetrConfig.from_pretrained("SenseTime/deformable-detr")
    cfg.num_labels = nc
    model = DeformableDetrForObjectDetection(cfg)
    conv = model.model.backbone.model.conv1
    model.model.backbone.model.conv1 = nn.Conv2d(4, conv.out_channels, kernel_size=conv.kernel_size,
                                                   stride=conv.stride, padding=conv.padding,
                                                   bias=conv.bias is not None)
    return model


@torch.no_grad()
def infer_fusion_torchvision(model, dataloader, device, conf):
    """faster_rcnn/fcos/retinanet fusion: same nc+1-head, 1-indexed-output
    convention as stage1 (see evaluate_vehicle.py's infer_torchvision fix)."""
    preds, gts = [], []
    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        imgs_dev = [img.to(device) for img in imgs]
        outputs = model(imgs_dev)
        outputs = [{k: v.cpu() for k, v in o.items()} for o in outputs]
        for out, gt_b, gt_l, img_id in zip(outputs, gt_boxes_list, gt_labels_list, img_ids):
            boxes  = out["boxes"].numpy()
            scores = out["scores"].numpy()
            labels = out["labels"].numpy() - 1
            mask   = (scores >= conf) & (labels >= 0)
            boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


@torch.no_grad()
def infer_fusion_def_detr(model, dataloader, device, conf):
    preds, gts = [], []
    mean_t = torch.tensor(DEF_DETR_FUSION_MEAN, device=device).view(1, 4, 1, 1)
    std_t  = torch.tensor(DEF_DETR_FUSION_STD,  device=device).view(1, 4, 1, 1)
    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        pixel_values = torch.stack([img.to(device) for img in imgs], dim=0)
        pixel_values = (pixel_values - mean_t) / std_t
        h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])
        out = model(pixel_values=pixel_values)
        logits, pred_bx = out.logits, out.pred_boxes
        for b, (gt_b, gt_l, img_id) in enumerate(zip(gt_boxes_list, gt_labels_list, img_ids)):
            scores_per_q = torch.sigmoid(logits[b])
            scores, labels = scores_per_q.max(dim=-1)
            bx_xyxy = ev._pred_boxes_cxcywh_to_xyxy_abs(pred_bx[b].cpu(), h, w)
            boxes = bx_xyxy.numpy().astype(np.float32)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
            scores, labels = scores.cpu().numpy(), labels.cpu().numpy()
            mask = scores >= conf
            boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


@torch.no_grad()
def infer_fusion_ultralytics(model_cls, ckpt_path, dataloader, device, conf):
    """yolov5xu-fusion / rtdetr-fusion: native 4-channel ultralytics models."""
    model = model_cls(str(ckpt_path))
    model.to(device)
    preds, gts = [], []
    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        for img_t, gt_b, gt_l, img_id in zip(imgs, gt_boxes_list, gt_labels_list, img_ids):
            np_img = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # H,W,4 RGB+NIR
            bgr_nir = np_img.copy()
            bgr_nir[:, :, 0] = np_img[:, :, 2]
            bgr_nir[:, :, 2] = np_img[:, :, 0]
            results = model.predict(bgr_nir, conf=conf, verbose=False, device=device)
            r = results[0]
            boxes  = r.boxes.xyxy.cpu().numpy()            if len(r.boxes) else np.zeros((0, 4))
            scores = r.boxes.conf.cpu().numpy()             if len(r.boxes) else np.zeros((0,))
            labels = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros((0,), dtype=int)
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


STAGE2_MODELS = [
    ("yolov5xu",    STAGE2_CKPT / "yolov5xu_fusion_rgb_best.pt",                "ultralytics_yolo"),
    ("faster_rcnn", STAGE2_CKPT / "faster_rcnn" / "faster_rcnn_fusion_best.pt", "torchvision"),
    ("fcos",        STAGE2_CKPT / "fcos_fusion" / "fcos_fusion_best.pt",        "torchvision"),
    ("retinanet",   STAGE2_CKPT / "retinanet_fusion" / "retinanet_fusion_best.pt", "torchvision"),
    ("rtdetr",      STAGE2_CKPT / "rtdetr_fusion" / "rtdetr_fusion_best.pt",    "ultralytics_rtdetr"),
    ("def_detr",    STAGE2_CKPT / "def_rtdetr_fusion" / "def_detr_fusion_best.pt", "def_detr"),
]


def evaluate_stage2_one(arch, ckpt_path, kind, device, conf, workers):
    print(f"\n  [stage2/{arch}] loading {ckpt_path.name} ({kind}) …")
    t0 = time.time()
    all_preds, all_gts, per_cond = [], [], {}
    id_offset = 0

    for cond in CONDITIONS:
        ds = FusionTestDataset(cond)
        if len(ds) == 0:
            print(f"    {cond}: 0 paired images — skipping")
            per_cond[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, collate_fn=collate_fn)

        if kind == "torchvision":
            builder = {"faster_rcnn": build_faster_rcnn_fusion,
                       "fcos": build_fcos_fusion,
                       "retinanet": build_retinanet_fusion}[arch]
            model = builder(VEHICLE_NC)
            model.load_state_dict(ev._load_sd(ckpt_path, device), strict=False)
            model.to(device).eval()
            preds, gts = infer_fusion_torchvision(model, loader, device, conf)
            del model
        elif kind == "def_detr":
            model = build_def_detr_fusion(VEHICLE_NC)
            model.load_state_dict(ev._load_sd(ckpt_path, device), strict=False)
            model.to(device).eval()
            preds, gts = infer_fusion_def_detr(model, loader, device, conf)
            del model
        elif kind == "ultralytics_yolo":
            from ultralytics import YOLO
            preds, gts = infer_fusion_ultralytics(YOLO, ckpt_path, loader, device, conf)
        elif kind == "ultralytics_rtdetr":
            from ultralytics import RTDETR
            preds, gts = infer_fusion_ultralytics(RTDETR, ckpt_path, loader, device, conf)
        else:
            raise ValueError(f"Unknown stage2 kind: {kind}")
        torch.cuda.empty_cache()

        for p in preds:
            p["img_id"] += id_offset
        for g in gts:
            g["img_id"] += id_offset
        id_offset += len(ds)

        m = coco_evaluate(preds, gts, VEHICLE_NC)
        per_cond[cond] = m
        all_preds.extend(preds)
        all_gts.extend(gts)
        print(f"    {cond:9s}: mAP@.5={m['map50']:.4f}  mAP@.5:.95={m['map50_95']:.4f}  ({len(ds)} images)")

    overall = coco_evaluate(all_preds, all_gts, VEHICLE_NC) if all_gts else {"map50": 0.0, "map50_95": 0.0}
    print(f"    OVERALL: mAP@.5={overall['map50']:.4f}  mAP@.5:.95={overall['map50_95']:.4f}  ({time.time()-t0:.0f}s)")
    return {"overall": overall, **per_cond}


def run_stage2(device, conf, workers):
    print("\n" + "=" * 78)
    print("STAGE 2 — input-level (4-channel RGB+NIR) fusion")
    print("=" * 78)
    for arch, ckpt_path, kind in STAGE2_MODELS:
        if not ckpt_path.exists():
            print(f"  SKIP stage2 {arch}: {ckpt_path} not found")
            add_row_and_flush("stage2", arch, "fusion", {}, notes=f"SKIPPED: checkpoint not found ({ckpt_path})")
            continue
        try:
            metrics = evaluate_stage2_one(arch, ckpt_path, kind, device, conf, workers)
            add_row_and_flush("stage2", arch, "fusion", metrics)
        except Exception as e:
            print(f"  ERROR stage2 {arch}: {e}")
            traceback.print_exc()
            add_row_and_flush("stage2", arch, "fusion", {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache()
            gc.collect()


# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — feature-level (dual-stream) fusion
# ══════════════════════════════════════════════════════════════════════════
import train_feature_fusion_torchvision as s3tv  # noqa: E402
import train_feature_fusion_defdetr as s3dd       # noqa: E402
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

S3_NAMES = s3tv.NAMES


@torch.no_grad()
def infer_stage3_torchvision(model, dataloader, device, conf):
    """faster_rcnn/fcos/retinanet dual-stream: DualStreamDetector.forward()
    already normalizes both streams internally (RGB_MEAN/STD, IR_MEAN/STD)
    and returns 1-indexed labels (roi_heads for faster_rcnn; explicit +1
    shift baked into _forward_fcos/_forward_retinanet) — same convention as
    stage1/stage2, so the same -1 shift into coco_evaluate's 0-indexed
    input applies here too."""
    preds, gts = [], []
    for rgb_imgs, ir_imgs, targets in dataloader:
        rgb_dev = [img.to(device) for img in rgb_imgs]
        ir_dev  = [img.to(device) for img in ir_imgs]
        outputs = model(rgb_dev, ir_dev)
        outputs = [{k: v.cpu() for k, v in o.items()} for o in outputs]
        for out, tgt in zip(outputs, targets):
            img_id = int(tgt["image_id"][0].item())
            boxes  = out["boxes"].numpy()
            scores = out["scores"].numpy()
            labels = out["labels"].numpy() - 1
            mask   = (scores >= conf) & (labels >= 0)
            boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
            gt_labels = tgt["labels"].numpy() - 1
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": tgt["boxes"].numpy(), "labels": gt_labels})
    return preds, gts


def evaluate_stage3_torchvision_one(arch, ckpt_path, device, conf, workers):
    print(f"\n  [stage3/{arch}] loading {ckpt_path.name} (dual_stream) …")
    t0 = time.time()
    all_preds, all_gts, per_cond = [], [], {}
    id_offset = 0

    model = s3tv.DualStreamDetector(detector_name=arch, nc=VEHICLE_NC,
                                     pretrained_backbone=False, img_size=IMG_SIZE,
                                     legacy_backbone=False)
    model.load_state_dict(ev._load_sd(ckpt_path, device), strict=True)
    model.to(device).eval()

    for cond in CONDITIONS:
        rgb_dir = DATASET_ROOT / "rgb" / "test" / cond
        ir_dir  = DATASET_ROOT / "nir" / "test" / cond
        ds = s3tv.VehicleDualModalDataset(rgb_dir, ir_dir, S3_NAMES, img_size=IMG_SIZE, augment=False)
        if len(ds) == 0:
            per_cond[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, collate_fn=s3tv.collate_fn)
        preds, gts = infer_stage3_torchvision(model, loader, device, conf)

        for p in preds:
            p["img_id"] += id_offset
        for g in gts:
            g["img_id"] += id_offset
        id_offset += len(ds)

        m = coco_evaluate(preds, gts, VEHICLE_NC)
        per_cond[cond] = m
        all_preds.extend(preds)
        all_gts.extend(gts)
        print(f"    {cond:9s}: mAP@.5={m['map50']:.4f}  mAP@.5:.95={m['map50_95']:.4f}  ({len(ds)} images)")

    del model
    torch.cuda.empty_cache()
    overall = coco_evaluate(all_preds, all_gts, VEHICLE_NC) if all_gts else {"map50": 0.0, "map50_95": 0.0}
    print(f"    OVERALL: mAP@.5={overall['map50']:.4f}  mAP@.5:.95={overall['map50_95']:.4f}  ({time.time()-t0:.0f}s)")
    return {"overall": overall, **per_cond}


@torch.no_grad()
def infer_stage3_defdetr(model, dataloader, device, conf):
    """def_detr dual-stream (genuine 6-channel feature fusion): sigmoid over
    nc raw logits (0-indexed, no background column — same HF convention as
    stage1/stage2 def_detr) fed straight into coco_evaluate's 0-indexed
    input; GT from DualModalDETRDataset is 1-indexed so gets -1 here."""
    preds, gts = [], []
    for rgb_imgs, ir_imgs, targets in dataloader:
        rgb = torch.stack(rgb_imgs, dim=0).to(device)
        ir  = torch.stack(ir_imgs, dim=0).to(device)
        pixel_values = torch.cat([rgb, ir], dim=1)  # 6-channel
        h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])
        outputs = model(pixel_values=pixel_values)
        logits, pred_bx = outputs.logits, outputs.pred_boxes

        for b, tgt in enumerate(targets):
            img_id = int(tgt["image_id"].item())
            scores_per_q = logits[b].sigmoid()
            scores, labels = scores_per_q.max(dim=-1)
            bx_xyxy = ev._pred_boxes_cxcywh_to_xyxy_abs(pred_bx[b].cpu(), h, w)
            boxes = bx_xyxy.numpy().astype(np.float32)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
            scores, labels = scores.cpu().numpy(), labels.cpu().numpy()
            mask = scores >= conf
            boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
            gt_labels = tgt["labels"].cpu().numpy() - 1
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": tgt["boxes"].cpu().numpy(), "labels": gt_labels})
    return preds, gts


class Stage3DefDetrDataset(Dataset):
    """s3dd.DualModalDETRDataset assumes the `.cache/rtdetr_yolo` flat
    train/images + train/labels cache layout it was originally trained
    against (`labels_dir = rgb_dir.parent / "labels"`) — pointed at this
    project's real nested `dataset/rgb/test/<cond>/image/<scene>/<frame>.png`
    layout, `rgb_dir.parent` is `test/`, not `<cond>/`, so it silently
    resolves every label path to a non-existent `test/labels/...` and
    returns empty GT for every image (confirmed empirically: GT boxes were
    empty for all smoke-tested images before this fix). This mirrors
    s3tv.VehicleDualModalDataset's label resolution (swap the "image"
    path component for "labels") instead, while keeping s3dd's own
    RGB/IR normalization stats (ImageNet vs neutral 0.5/0.25) so the model
    sees exactly the same input distribution it was trained on."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, rgb_dir, ir_dir, names, img_size=IMG_SIZE):
        self.rgb_base = Path(rgb_dir)
        self.ir_base  = Path(ir_dir)
        self.names    = names
        self.nc       = len(names)
        self.img_size = int(img_size)

        self.samples = []
        img_id = 0
        for img_path in sorted(p for p in self.rgb_base.rglob("*") if p.suffix.lower() in self.IMAGE_EXTS):
            rel = img_path.relative_to(self.rgb_base)
            ir_path = self.ir_base / rel
            if not ir_path.exists():
                continue
            rel_parts = list(rel.parts)
            if "image" in rel_parts:
                rel_parts[rel_parts.index("image")] = "labels"
            label_path = (self.rgb_base / Path(*rel_parts)).with_suffix(".txt")
            self.samples.append((img_path, ir_path, label_path, img_id))
            img_id += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, ir_path, label_path, img_id = self.samples[idx]
        sz = self.img_size

        rgb = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rgb = s3dd._to_float01(rgb)

        ir = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
        if ir.ndim == 3:
            ir = cv2.cvtColor(ir[:, :, :3], cv2.COLOR_BGR2GRAY)
        ir = cv2.resize(ir, (sz, sz), interpolation=cv2.INTER_LINEAR)
        ir = s3dd._to_float01(ir)
        ir = np.stack([ir, ir, ir], axis=-1)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
        ir_t  = torch.from_numpy(np.ascontiguousarray(ir)).permute(2, 0, 1).float()
        rgb_t = (rgb_t - s3dd.RGB_MEAN) / s3dd.RGB_STD
        ir_t  = (ir_t - s3dd.IR_MEAN) / s3dd.IR_STD

        boxes, labels = [], []
        if label_path.exists() and label_path.stat().st_size > 0:
            for line in label_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = map(float, parts[:5])
                x1 = np.clip((cx - w / 2) * sz, 0, sz - 1)
                y1 = np.clip((cy - h / 2) * sz, 0, sz - 1)
                x2 = np.clip((cx + w / 2) * sz, 0, sz - 1)
                y2 = np.clip((cy + h / 2) * sz, 0, sz - 1)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2]); labels.append(int(cls))

        boxes_t  = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        labels_t = torch.as_tensor([c + 1 for c in labels], dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        target = {"boxes": boxes_t, "labels": labels_t, "image_id": torch.tensor([img_id], dtype=torch.int64)}
        return rgb_t, ir_t, target


def evaluate_stage3_defdetr_one(ckpt_path, device, conf, workers):
    print(f"\n  [stage3/def_detr] loading {ckpt_path.name} (dual_stream, 6ch) …")
    t0 = time.time()
    all_preds, all_gts, per_cond = [], [], {}
    id_offset = 0

    model = s3dd.build_dual_stream_model(nc=VEHICLE_NC, names=s3dd.NAMES, pretrained=False)
    model.load_state_dict(ev._load_sd(ckpt_path, device), strict=True)
    model.to(device).eval()

    for cond in CONDITIONS:
        rgb_dir = DATASET_ROOT / "rgb" / "test" / cond
        ir_dir  = DATASET_ROOT / "nir" / "test" / cond
        ds = Stage3DefDetrDataset(rgb_dir, ir_dir, s3dd.NAMES, img_size=IMG_SIZE)
        if len(ds) == 0:
            per_cond[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, collate_fn=s3dd.collate_fn)
        preds, gts = infer_stage3_defdetr(model, loader, device, conf)

        for p in preds:
            p["img_id"] += id_offset
        for g in gts:
            g["img_id"] += id_offset
        id_offset += len(ds)

        m = coco_evaluate(preds, gts, VEHICLE_NC)
        per_cond[cond] = m
        all_preds.extend(preds)
        all_gts.extend(gts)
        print(f"    {cond:9s}: mAP@.5={m['map50']:.4f}  mAP@.5:.95={m['map50_95']:.4f}  ({len(ds)} images)")

    del model
    torch.cuda.empty_cache()
    overall = coco_evaluate(all_preds, all_gts, VEHICLE_NC) if all_gts else {"map50": 0.0, "map50_95": 0.0}
    print(f"    OVERALL: mAP@.5={overall['map50']:.4f}  mAP@.5:.95={overall['map50_95']:.4f}  ({time.time()-t0:.0f}s)")
    return {"overall": overall, **per_cond}


RTDETR_STAGE3_DIR = STAGE3_CKPT / "rtdetr_stage3"
RTDETR_RGB_CKPT = RTDETR_STAGE3_DIR / "rtdetr_rgb_stream" / "weights" / "best.pt"
RTDETR_IR_CKPT  = RTDETR_STAGE3_DIR / "rtdetr_ir_stream"  / "weights" / "best.pt"


def evaluate_stage3_rtdetr(device, conf, workers):
    """Not true feature fusion — two independent ultralytics RT-DETR streams
    (RGB, NIR) combined via Weighted Box Fusion at inference time, matching
    stage3_feature_fusion/train_feature_fusion_rtdetr.py's own eval recipe
    exactly (weights=[1.0, 1.5] rgb/ir, iou_thr=0.5, per-stream conf=0.25
    pre-filter before WBF). Reports RGB-alone, IR-alone, and WBF-fused."""
    from ultralytics import RTDETR
    print(f"\n  [stage3/rtdetr] loading rgb={RTDETR_RGB_CKPT.name}, ir={RTDETR_IR_CKPT.name} (WBF late-fusion) …")
    t0 = time.time()
    rgb_model = RTDETR(str(RTDETR_RGB_CKPT))
    ir_model  = RTDETR(str(RTDETR_IR_CKPT))
    rgb_model.to(device)
    ir_model.to(device)

    WBF_CONF = 0.25  # matches train_feature_fusion_rtdetr.py's per-stream predict(conf=0.25)
    per_cond_rgb, per_cond_ir, per_cond_wbf = {}, {}, {}
    all_rgb_p, all_rgb_g, all_ir_p, all_ir_g, all_wbf_p, all_wbf_g = [], [], [], [], [], []
    id_offset = 0

    for cond in CONDITIONS:
        rgb_ds = ev.VehicleTestDataset(cond, "rgb")
        n = len(rgb_ds)
        if n == 0:
            for d in (per_cond_rgb, per_cond_ir, per_cond_wbf):
                d[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue

        rgb_preds, ir_preds, wbf_preds, gts = [], [], [], []
        for local_id in range(n):
            img_path, lbl_path, _ = rgb_ds.samples[local_id]
            rel = img_path.relative_to(rgb_ds.img_base)
            nir_path = DATASET_ROOT / "nir" / "test" / cond / "image" / rel

            rgb_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            H, W = rgb_bgr.shape[:2] if rgb_bgr is not None else (IMG_SIZE, IMG_SIZE)
            nir_bgr = cv2.imread(str(nir_path), cv2.IMREAD_COLOR) if nir_path.exists() else rgb_bgr

            rgb_res = rgb_model.predict(rgb_bgr, conf=WBF_CONF, verbose=False, device=device)[0]
            ir_res  = ir_model.predict(nir_bgr,  conf=WBF_CONF, verbose=False, device=device)[0]

            def _extract(r, H, W):
                if r.boxes is None or len(r.boxes) == 0:
                    return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
                xyxy = r.boxes.xyxy.cpu().numpy()
                scores = r.boxes.conf.cpu().numpy()
                labels = r.boxes.cls.cpu().numpy().astype(np.int64)
                return xyxy / np.array([W, H, W, H]), scores, labels

            rb, rs, rl = _extract(rgb_res, H, W)
            ib, is_, il = _extract(ir_res, H, W)

            fb, fs, fl = weighted_box_fusion([rb, ib], [rs, is_], [rl, il],
                                              weights=[1.0, 1.5], iou_thr=0.5)

            # Ground truth (0-indexed, resized to IMG_SIZE — same convention as VehicleTestDataset)
            boxes, labels = [], []
            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls, cx, cy, w, h = map(float, parts[:5])
                    x1 = (cx - w / 2) * IMG_SIZE; y1 = (cy - h / 2) * IMG_SIZE
                    x2 = (cx + w / 2) * IMG_SIZE; y2 = (cy + h / 2) * IMG_SIZE
                    boxes.append([x1, y1, x2, y2]); labels.append(int(cls))
            gt_boxes  = np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.asarray(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)

            img_id = local_id + id_offset
            rgb_preds.append({"img_id": img_id, "boxes": rb * np.array([IMG_SIZE]*4), "scores": rs, "labels": rl})
            ir_preds.append( {"img_id": img_id, "boxes": ib * np.array([IMG_SIZE]*4), "scores": is_, "labels": il})
            wbf_preds.append({"img_id": img_id, "boxes": fb * np.array([IMG_SIZE]*4) if len(fb) else fb,
                              "scores": fs, "labels": fl})
            gts.append({"img_id": img_id, "boxes": gt_boxes, "labels": gt_labels})

        id_offset += n
        m_rgb = coco_evaluate(rgb_preds, gts, VEHICLE_NC)
        m_ir  = coco_evaluate(ir_preds,  gts, VEHICLE_NC)
        m_wbf = coco_evaluate(wbf_preds, gts, VEHICLE_NC)
        per_cond_rgb[cond], per_cond_ir[cond], per_cond_wbf[cond] = m_rgb, m_ir, m_wbf
        all_rgb_p.extend(rgb_preds); all_rgb_g.extend(gts)
        all_ir_p.extend(ir_preds);   all_ir_g.extend(gts)
        all_wbf_p.extend(wbf_preds); all_wbf_g.extend(gts)
        print(f"    {cond:9s}: rgb={m_rgb['map50']:.4f} ir={m_ir['map50']:.4f} wbf={m_wbf['map50']:.4f}  ({n} images)")

    torch.cuda.empty_cache()
    overall_rgb = coco_evaluate(all_rgb_p, all_rgb_g, VEHICLE_NC) if all_rgb_g else {"map50": 0.0, "map50_95": 0.0}
    overall_ir  = coco_evaluate(all_ir_p,  all_ir_g,  VEHICLE_NC) if all_ir_g  else {"map50": 0.0, "map50_95": 0.0}
    overall_wbf = coco_evaluate(all_wbf_p, all_wbf_g, VEHICLE_NC) if all_wbf_g else {"map50": 0.0, "map50_95": 0.0}
    print(f"    OVERALL: rgb mAP50={overall_rgb['map50']:.4f}  ir mAP50={overall_ir['map50']:.4f}  "
          f"wbf mAP50={overall_wbf['map50']:.4f}  ({time.time()-t0:.0f}s)")
    return ({"overall": overall_rgb, **per_cond_rgb},
            {"overall": overall_ir,  **per_cond_ir},
            {"overall": overall_wbf, **per_cond_wbf})


YOLO_STAGE3_CKPT = STAGE3_CKPT / "yolo_stage3" / "yolo_rgb_stream" / "weights" / "best.pt"


def evaluate_stage3_yolo_rgb_only(device, conf, workers):
    """No yolo_ir_stream checkpoint exists on disk for stage3 — fusion is
    incomplete for this arch. Evaluate the existing RGB-only stream and flag
    it clearly rather than fabricating or skipping silently."""
    print(f"\n  [stage3/yolo] loading {YOLO_STAGE3_CKPT} (rgb_stream_only — NO ir stream checkpoint found) …")
    all_preds, all_gts, per_cond = [], [], {}
    id_offset = 0
    t0 = time.time()
    for cond in CONDITIONS:
        ds = ev.VehicleTestDataset(cond, "rgb")
        if len(ds) == 0:
            per_cond[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers, collate_fn=collate_fn)
        preds, gts = ev.infer_yolov5(YOLO_STAGE3_CKPT, loader, device, conf)
        for p in preds:
            p["img_id"] += id_offset
        for g in gts:
            g["img_id"] += id_offset
        id_offset += len(ds)
        m = coco_evaluate(preds, gts, VEHICLE_NC)
        per_cond[cond] = m
        all_preds.extend(preds); all_gts.extend(gts)
        print(f"    {cond:9s}: mAP@.5={m['map50']:.4f}  mAP@.5:.95={m['map50_95']:.4f}  ({len(ds)} images)")
    torch.cuda.empty_cache()
    overall = coco_evaluate(all_preds, all_gts, VEHICLE_NC) if all_gts else {"map50": 0.0, "map50_95": 0.0}
    print(f"    OVERALL: mAP@.5={overall['map50']:.4f}  mAP@.5:.95={overall['map50_95']:.4f}  ({time.time()-t0:.0f}s)")
    return {"overall": overall, **per_cond}


def run_stage3(device, conf, workers):
    print("\n" + "=" * 78)
    print("STAGE 3 — feature-level (dual-stream) fusion")
    print("=" * 78)

    torchvision_models = [
        ("faster_rcnn", STAGE3_CKPT / "faster_rcnn_stage3" / "faster_rcnn_stage3_best.pt"),
        ("fcos",        STAGE3_CKPT / "fcos_stage3" / "fcos_stage3_best.pt"),
        ("retinanet",   STAGE3_CKPT / "retinanet_stage3" / "retinanet_stage3_best.pt"),
    ]
    for arch, ckpt_path in torchvision_models:
        if not ckpt_path.exists():
            print(f"  SKIP stage3 {arch}: {ckpt_path} not found")
            add_row_and_flush("stage3", arch, "dual_stream", {}, notes=f"SKIPPED: checkpoint not found ({ckpt_path})")
            continue
        try:
            metrics = evaluate_stage3_torchvision_one(arch, ckpt_path, device, conf, workers)
            add_row_and_flush("stage3", arch, "dual_stream", metrics)
        except Exception as e:
            print(f"  ERROR stage3 {arch}: {e}")
            traceback.print_exc()
            add_row_and_flush("stage3", arch, "dual_stream", {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache(); gc.collect()

    # def_detr — genuine feature fusion (6ch dual-stream backbone)
    def_detr_ckpt = STAGE3_CKPT / "defrtdetr_stage3" / "def_detr_feature_fusion_best.pt"
    if not def_detr_ckpt.exists():
        print(f"  SKIP stage3 def_detr: {def_detr_ckpt} not found")
        add_row_and_flush("stage3", "def_detr", "dual_stream", {}, notes=f"SKIPPED: checkpoint not found ({def_detr_ckpt})")
    else:
        try:
            metrics = evaluate_stage3_defdetr_one(def_detr_ckpt, device, conf, workers)
            add_row_and_flush("stage3", "def_detr", "dual_stream", metrics,
                               notes="genuine feature-level fusion: 6ch (RGB||IR concat) DualStreamConvEncoder + CrossModalSEFusion")
        except Exception as e:
            print(f"  ERROR stage3 def_detr: {e}")
            traceback.print_exc()
            add_row_and_flush("stage3", "def_detr", "dual_stream", {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache(); gc.collect()

    # rtdetr — WBF late-fusion of two independent streams, NOT true feature fusion
    if not (RTDETR_RGB_CKPT.exists() and RTDETR_IR_CKPT.exists()):
        print(f"  SKIP stage3 rtdetr: missing rgb/ir stream checkpoint")
        add_row_and_flush("stage3", "rtdetr", "wbf_fused", {}, notes="SKIPPED: rgb/ir stream checkpoint not found")
    else:
        try:
            m_rgb, m_ir, m_wbf = evaluate_stage3_rtdetr(device, conf, workers)
            add_row_and_flush("stage3", "rtdetr", "rgb_stream", m_rgb,
                               notes="individual stream, part of WBF late-fusion pair (not true feature fusion despite stage3 label)")
            add_row_and_flush("stage3", "rtdetr", "ir_stream", m_ir,
                               notes="individual stream, part of WBF late-fusion pair (not true feature fusion despite stage3 label)")
            add_row_and_flush("stage3", "rtdetr", "wbf_fused", m_wbf,
                               notes="WBF late-fusion of independent rgb/ir RTDETR streams, NOT true feature-fusion despite stage3 label; "
                                     "compare to rgb_stream row — rgb-alone may beat the fused result")
        except Exception as e:
            print(f"  ERROR stage3 rtdetr: {e}")
            traceback.print_exc()
            add_row_and_flush("stage3", "rtdetr", "wbf_fused", {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache(); gc.collect()

    # yolo — rgb stream only, no ir stream checkpoint exists (fusion incomplete)
    if not YOLO_STAGE3_CKPT.exists():
        print(f"  SKIP stage3 yolo: {YOLO_STAGE3_CKPT} not found")
        add_row_and_flush("stage3", "yolo", "rgb_stream_only", {}, notes=f"SKIPPED: checkpoint not found ({YOLO_STAGE3_CKPT})")
    else:
        try:
            metrics = evaluate_stage3_yolo_rgb_only(device, conf, workers)
            add_row_and_flush("stage3", "yolo", "rgb_stream_only", metrics,
                               notes="rgb_stream_only, fusion incomplete — no yolo_ir_stream checkpoint found on disk")
        except Exception as e:
            print(f"  ERROR stage3 yolo: {e}")
            traceback.print_exc()
            add_row_and_flush("stage3", "yolo", "rgb_stream_only", {}, notes=f"ERROR: {e}")
        finally:
            torch.cuda.empty_cache(); gc.collect()


# ══════════════════════════════════════════════════════════════════════════
# STAGE 4 — WBF ensemble of 12 stage1 models (already computed 2026-08-14 —
# copy the existing results rather than re-running ensemble_late_fusion.py)
# ══════════════════════════════════════════════════════════════════════════
def run_stage4():
    print("\n" + "=" * 78)
    print("STAGE 4 — WBF ensemble of 12 stage1 models (copied from prior run)")
    print("=" * 78)
    src_csv  = STAGE4_CKPT / "ensemble_results.csv"
    src_json = STAGE4_CKPT / "ensemble_results.json"
    if not src_csv.exists() or not src_json.exists():
        print(f"  SKIP stage4: source files missing ({src_csv}, {src_json})")
        add_row_and_flush("stage4", "wbf_ensemble", "ensemble", {}, notes="SKIPPED: source ensemble_results.csv/json not found")
        return

    TESTS_DIR.mkdir(parents=True, exist_ok=True)
    dst_csv  = TESTS_DIR / "stage4_ensemble_results.csv"
    dst_json = TESTS_DIR / "stage4_ensemble_results.json"
    shutil.copy2(src_csv, dst_csv)
    shutil.copy2(src_json, dst_json)
    mtime = time.strftime("%Y-%m-%d", time.localtime(src_csv.stat().st_mtime))
    print(f"  Copied {src_csv} -> {dst_csv}")
    print(f"  Copied {src_json} -> {dst_json}")
    print(f"  Source last modified: {mtime}")

    # Sanity-check the 12 stage1 checkpoint paths the ensemble script's
    # MODEL_REGISTRY depends on still exist (they should — stage1 checkpoints
    # haven't moved since this run).
    try:
        sys.path.insert(0, str(HERE / "stage4_ensemble"))
        import ensemble_late_fusion as s4  # noqa
        missing = [f"{arch}/{mod}" for (arch, mod), info in s4.MODEL_REGISTRY.items() if not info["path"].exists()]
        if missing:
            print(f"  WARNING: {len(missing)}/{len(s4.MODEL_REGISTRY)} MODEL_REGISTRY checkpoints missing: {missing}")
        else:
            print(f"  Verified: all {len(s4.MODEL_REGISTRY)} MODEL_REGISTRY checkpoint paths exist on disk.")
    except Exception as e:
        print(f"  WARNING: could not sanity-check MODEL_REGISTRY paths: {e}")
        missing = None

    # Fold summary rows into the combined CSV too (overall-only — the original
    # run did not compute a per-condition fog/lowlight/rain/snow breakdown).
    with open(src_csv) as f:
        for row in csv.DictReader(f):
            strat = row["strategy"]
            metrics = {"overall": {"map50": float(row["mAP50"]), "map50_95": float(row["mAP50_95"])}}
            note = (f"stage4 WBF ensemble strategy={strat}, weight_mode={row['weight_mode']}, "
                    f"conf={row['conf']}, iou_thr={row['iou_thr']} — from prior run dated {mtime}, "
                    f"not re-run; no per-condition breakdown available (overall only)")
            if missing:
                note += f"; WARNING {len(missing)} referenced checkpoints missing"
            add_row_and_flush("stage4", f"ensemble_{strat}", "ensemble", metrics, notes=note)


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Output: {TESTS_DIR}")
    print(f"Stages to run: {args.stages}")
    t_start = time.time()

    if 1 in args.stages:
        run_stage1(device, args.conf, args.workers)
    if 2 in args.stages:
        run_stage2(device, args.conf, args.workers)
    if 3 in args.stages:
        run_stage3(device, args.conf, args.workers)
    if 4 in args.stages:
        run_stage4()

    elapsed = time.time() - t_start
    print("\n" + "=" * 78)
    print(f"ALL STAGES DONE in {elapsed/60:.1f} min ({elapsed:.0f}s)")
    print(f"Combined CSV: {COMBINED_CSV}")
    print("=" * 78)


if __name__ == "__main__":
    main()
