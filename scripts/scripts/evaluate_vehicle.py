#!/usr/bin/env python3
"""
Unified Vehicle Detection Evaluator
=====================================
Runs all trained checkpoints on the vehicle test set and produces a
per-model × per-modality × per-condition results table.

If a checkpoint was trained on a different number of classes (e.g. FLC-Rural
NC=2 pedestrian checkpoints), the evaluator automatically switches to
class-agnostic mode: all GT boxes become class-0 and all predictions are
treated as class-0, measuring raw detection ability independent of category.

Output:
  - ASCII table to stdout
  - /home/faculty1/Sourabh/vehicle/results/eval_results.csv
  - /home/faculty1/Sourabh/vehicle/results/eval_results.json

Usage:
  python evaluate_vehicle.py [--device 0] [--img-size 640] [--conf 0.001]
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ── Constants ──────────────────────────────────────────────────────────────
DATASET_ROOT = Path("/home/faculty1/Sourabh/vehicle/dataset")
CKPT_DIR     = Path("/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate")
OUT_DIR      = Path("/home/faculty1/Sourabh/vehicle/results")
CONDITIONS   = ["fog", "lowlight", "rain", "snow"]

VEHICLE_NC    = 9
VEHICLE_NAMES = {
    0: "autorickshaw", 1: "bicycle",  2: "bus",           3: "car",
    4: "caravan",      5: "motorcycle", 6: "trailer",     7: "truck",
    8: "vehicle_fallback",
}

IMG_SIZE = 640

# NOTE: paths are relative to CKPT_DIR (scripts/checkpoints/separate/) and were
# verified against the real on-disk layout (`find`) — the flat `<arch>_<mod>_best.pt`
# filenames this list originally assumed do not exist for anything except yolov5xu.
MODELS_TO_EVAL = [
    ("faster_rcnn", "rgb",  "faster_rcnn_rgb/faster_rcnn_rgb_best.pt"),
    ("faster_rcnn", "nir",  "faster_rcnn_nir/faster_rcnn_nir_best.pt"),
    ("fcos",        "rgb",  "fcos_rgb/fcos_best.pt"),
    ("fcos",        "nir",  "fcos_nir/fcos_best.pt"),
    ("retinanet",   "rgb",  "retinanet_rgb3/retinanet_rgb_best.pt"),
    ("retinanet",   "nir",  "retinanet_nir/retinanet_nir_best.pt"),
    ("def_detr",    "rgb",  "def_detr_rgb/def_detr_best.pt"),
    ("def_detr",    "nir",  "def_detr_nir/def_detr_best.pt"),
    ("rtdetr",      "rgb",  "rtdetr_rgb/weights/best.pt"),
    ("rtdetr",      "nir",  "rtdetr_nir/weights/best.pt"),
    ("yolov5xu",    "rgb",  "yolov5xu_rgb_best.pt"),
    ("yolov5xu",    "nir",  "yolov5xu_nir_best.pt"),
]


# ── Dataset ────────────────────────────────────────────────────────────────
class VehicleTestDataset(Dataset):
    """
    Loads one condition split of the vehicle test set.
    Returns (img_tensor [3,H,W], gt_boxes [N,4] xyxy abs, gt_labels [N], img_id).
    modality: 'rgb' or 'nir'
    """
    def __init__(self, condition: str, modality: str, img_size: int = IMG_SIZE):
        assert modality in ("rgb", "nir")
        self.modality   = modality
        self.img_base   = DATASET_ROOT / modality / "test" / condition / "image"
        self.lbl_base   = DATASET_ROOT / "rgb"    / "test" / condition / "labels"
        self.img_size   = img_size

        self.samples = []  # (img_path, lbl_path, img_id)
        img_id = 0
        for scene in sorted(self.img_base.iterdir()):
            if not scene.is_dir():
                continue
            for img_path in sorted(scene.glob("*.png")):
                rel = img_path.relative_to(self.img_base)
                lbl_path = (self.lbl_base / rel).with_suffix(".txt")
                self.samples.append((img_path, lbl_path, img_id))
                img_id += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path, img_id = self.samples[idx]

        raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raw = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        if raw.ndim == 2:
            raw = np.stack([raw, raw, raw], axis=-1)
        elif raw.shape[2] == 4:
            raw = raw[:, :, :3]
        if self.modality == "rgb":
            # Every training script (stage1/2/3) does cv2.imread (BGR) ->
            # cv2.cvtColor(BGR2RGB) before feeding the model. This dataset
            # used to skip that conversion, silently feeding blue/red-swapped
            # images at eval time for every RGB-modality model. NIR frames are
            # channel-replicated grayscale (verified: all 3 channels identical
            # on this dataset) so channel order is a no-op for them.
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        orig_h, orig_w = raw.shape[:2]
        img = cv2.resize(raw, (self.img_size, self.img_size))

        # uint16 NIR → float
        if img.dtype == np.uint16:
            img = (img.astype(np.float32) / 65535.0)
        else:
            img = img.astype(np.float32) / 255.0

        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()  # [3,H,W]

        # Load labels (YOLO: cls cx cy w h normalised to orig)
        boxes, labels = [], []
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = map(float, parts[:5])
                # Convert to xyxy absolute (scaled to img_size)
                x1 = (cx - w / 2) * self.img_size
                y1 = (cy - h / 2) * self.img_size
                x2 = (cx + w / 2) * self.img_size
                y2 = (cy + h / 2) * self.img_size
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))

        gt_boxes  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
        gt_labels = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros((0,), dtype=torch.long)
        return img_t, gt_boxes, gt_labels, img_id


def collate_fn(batch):
    imgs, boxes, labels, ids = zip(*batch)
    return list(imgs), list(boxes), list(labels), list(ids)


# ── NC detection from checkpoint ───────────────────────────────────────────
def detect_nc_from_ckpt(ckpt_path: Path) -> int:
    """Infer number of classes from checkpoint weight shapes."""
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = obj.get("model_state") or obj.get("model") or obj.get("state_dict") or obj
    if not isinstance(sd, dict):
        return VEHICLE_NC

    # Faster R-CNN: cls_score channels = NC+1 directly (no anchor multiplication).
    if "roi_heads.box_predictor.cls_score.weight" in sd:
        return sd["roi_heads.box_predictor.cls_score.weight"].shape[0] - 1

    # Def-DETR: class_embed channels = NC directly (sigmoid focal loss, no bg class).
    for key in ("class_embed.0.weight", "class_labels_classifier.weight"):
        if key in sd:
            return sd[key].shape[0]

    # FCOS / RetinaNet: cls_logits channels = (NC+1) * num_anchors (both this
    # project's train_fcos.py and train_retinanet.py build the head with
    # nc+1 classes — confirmed directly from checkpoint shapes: retinanet's
    # cls_logits is (90,...) = 10 * 9 anchors, fcos's is (10,...) = 10 * 1
    # anchor (anchor-free)). The previous version of this function returned
    # the raw, un-divided cls_logits channel count, which is only correct
    # for the (coincidentally num_anchors=1) FCOS case — for RetinaNet's 9
    # anchors/location it returned 90 instead of 9, wrongly triggering the
    # class-agnostic fallback path on every retinanet checkpoint in this
    # project's own separate/ directory.
    cls_key = "head.classification_head.cls_logits.weight"
    reg_key = "head.regression_head.bbox_reg.weight"
    if cls_key in sd:
        cls_channels = sd[cls_key].shape[0]
        num_anchors = 1
        if reg_key in sd:
            num_anchors = max(1, sd[reg_key].shape[0] // 4)
        return max(1, cls_channels // num_anchors - 1)

    # YOLOv5 / RT-DETR — harder to detect; default to VEHICLE_NC
    return VEHICLE_NC


# ── Model builders ──────────────────────────────────────────────────────────
def _load_sd(ckpt_path, device):
    obj = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(obj, dict):
        for k in ("model_state", "model", "state_dict"):
            if k in obj:
                return obj[k]
    return obj


# Per-modality normalization stats, copied verbatim from each arch's actual
# training script (stage1_separate/train_{faster_rcnn,fcos,retinanet,def_detr}.py
# modality_stats()). The previous version of this evaluator built these models
# with torchvision's plain ImageNet defaults (no image_mean/image_std override),
# which does NOT match how faster_rcnn/retinanet/def_detr were actually trained
# (fcos is the one arch whose single-modality training really does use plain
# ImageNet stats for both rgb and nir, so it's left alone).
def _rcnn_style_modality_stats(modality: str):
    rgb_mean = [0.5099, 0.5172, 0.4905]
    rgb_std  = [0.2525, 0.2566, 0.2856]
    nir_mean = [0.3153]
    nir_std  = [0.0451]
    if modality == "rgb":
        return rgb_mean, rgb_std
    return nir_mean * 3, nir_std * 3


def build_faster_rcnn(nc: int, modality: str = "rgb") -> nn.Module:
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    mean, std = _rcnn_style_modality_stats(modality)
    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                                        image_mean=mean, image_std=std)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, nc + 1)
    return model


def build_fcos(nc: int, modality: str = "rgb") -> nn.Module:
    import functools
    from torchvision.models.detection import fcos_resnet50_fpn
    from torchvision.models.detection.fcos import FCOSClassificationHead
    # train_fcos.py: plain ImageNet stats for both rgb and nir single-modality
    # runs, AND (confirmed from checkpoint shapes: cls_logits is (nc+1,...))
    # the classification head is explicitly rebuilt with nc+1 classes after
    # construction (train_fcos.py: `FCOSClassificationHead(in_channels,
    # num_anchors, nc + 1)`), same background-reservation convention as
    # faster_rcnn/retinanet — the default `num_classes=nc` head torchvision
    # would build on its own does NOT match the trained checkpoint shape.
    model = fcos_resnet50_fpn(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                               num_classes=91)  # placeholder; head replaced below
    in_channels = 256
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = FCOSClassificationHead(
        in_channels, num_anchors, nc + 1,
        norm_layer=functools.partial(nn.GroupNorm, 32),
    )
    return model


def build_retinanet(nc: int, modality: str = "rgb") -> nn.Module:
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    # train_retinanet.py's modality_stats: nir is genuinely 1-channel (not
    # replicated to 3ch like faster_rcnn/fcos) — checkpoint conv1 is (64,1,7,7).
    if modality == "nir":
        mean, std, in_channels = [0.3153], [0.0451], 1
    else:
        mean, std, in_channels = [0.5099, 0.5172, 0.4905], [0.2525, 0.2566, 0.2856], 3
    model = retinanet_resnet50_fpn_v2(weights=None, min_size=IMG_SIZE, max_size=IMG_SIZE,
                                       num_classes=91, image_mean=mean, image_std=std)
    if in_channels != 3:
        conv = model.backbone.body.conv1
        new_conv = nn.Conv2d(
            in_channels, conv.out_channels, kernel_size=conv.kernel_size,
            stride=conv.stride, padding=conv.padding, bias=conv.bias is not None,
        )
        model.backbone.body.conv1 = new_conv
    # Checkpoint's classification head was built as nc+1 classes (background
    # reserved), matching train_retinanet.py's build_model() exactly.
    head_in_channels = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(head_in_channels, num_anchors, nc + 1)
    return model


def build_def_detr(nc: int, modality: str = "rgb") -> nn.Module:
    from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection
    cfg = DeformableDetrConfig.from_pretrained("SenseTime/deformable-detr")
    cfg.num_labels = nc
    model = DeformableDetrForObjectDetection(cfg)
    return model


def def_detr_modality_stats(modality: str):
    """Matches train_def_detr.py's modality_stats() — def_detr's dataset
    normalizes manually (mean/std applied directly to the [0,1] tensor), it
    does NOT use HF's DeformableDetrImageProcessor at all."""
    if modality == "rgb":
        return [0.5099, 0.5172, 0.4905], [0.2525, 0.2566, 0.2856]
    return [0.3153] * 3, [0.0451] * 3


def load_torchvision_model(model_type: str, ckpt_path: Path, device, modality: str = "rgb"):
    nc = detect_nc_from_ckpt(ckpt_path)
    class_agnostic = (nc != VEHICLE_NC)
    if class_agnostic:
        print(f"    [class-agnostic] checkpoint NC={nc}, vehicle NC={VEHICLE_NC}")

    builders = {
        "faster_rcnn": build_faster_rcnn,
        "fcos":        build_fcos,
        "retinanet":   build_retinanet,
        "def_detr":    build_def_detr,
    }
    model = builders[model_type](nc, modality)
    sd = _load_sd(ckpt_path, device)
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    in_channels = 1 if (model_type == "retinanet" and modality == "nir") else 3
    return model, nc, class_agnostic, in_channels


def _pred_boxes_cxcywh_to_xyxy_abs(pred_boxes, h, w):
    cx, cy, bw, bh = pred_boxes.unbind(-1)
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


# ── Inference helpers ───────────────────────────────────────────────────────
@torch.no_grad()
def infer_torchvision(model, model_type: str, dataloader, device, conf: float, class_agnostic: bool,
                       modality: str = "rgb", in_channels: int = 3):
    """Returns list of dicts {img_id, boxes[N,4], scores[N], labels[N]}."""
    preds, gts = [], []

    if model_type == "def_detr":
        # def_detr's own training pipeline (train_def_detr.py) normalizes the
        # [0,1] tensor manually with modality_stats() and feeds pixel_values
        # straight into the HF model — it never uses DeformableDetrImageProcessor
        # (which applies its own, different, ImageNet-style normalization and
        # resizing). Match the training pipeline exactly instead.
        mean, std = def_detr_modality_stats(modality)
        mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        std_t  = torch.tensor(std,  device=device).view(1, 3, 1, 1)

    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        if model_type == "retinanet" and in_channels == 1:
            # NIR frames are channel-replicated grayscale; the 1-channel
            # retinanet checkpoint expects a single channel, not 3 identical ones.
            imgs_dev = [img[:1].to(device) for img in imgs]
        else:
            imgs_dev = [img.to(device) for img in imgs]

        if model_type == "def_detr":
            pixel_values = torch.stack(imgs_dev, dim=0)
            pixel_values = (pixel_values - mean_t) / std_t
            h, w = int(pixel_values.shape[2]), int(pixel_values.shape[3])
            out = model(pixel_values=pixel_values)
            logits = out.logits        # [B, Q, nc] (no background column)
            pred_bx = out.pred_boxes   # [B, Q, 4] cxcywh normalized

            for b, (gt_b, gt_l, img_id) in enumerate(zip(gt_boxes_list, gt_labels_list, img_ids)):
                lg = logits[b]
                nc_model = lg.shape[-1]
                if nc_model == VEHICLE_NC + 1:
                    scores_per_q = torch.softmax(lg, dim=-1)
                    scores, labels0 = scores_per_q[:, :-1].max(dim=-1)
                else:
                    scores_per_q = torch.sigmoid(lg)
                    scores, labels0 = scores_per_q.max(dim=-1)
                bx_xyxy = _pred_boxes_cxcywh_to_xyxy_abs(pred_bx[b].cpu(), h, w)
                boxes  = bx_xyxy.numpy().astype(np.float32)
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
                scores = scores.cpu().numpy()
                labels = labels0.cpu().numpy()
                mask   = scores >= conf
                boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
                if class_agnostic:
                    labels = np.zeros_like(labels)
                    gt_l   = torch.zeros_like(gt_l)
                preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
                gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
        else:
            outputs = model(imgs_dev)
            outputs = [{k: v.cpu() for k, v in o.items()} for o in outputs]
            for out, gt_b, gt_l, img_id in zip(outputs, gt_boxes_list, gt_labels_list, img_ids):
                boxes  = out["boxes"].numpy()
                scores = out["scores"].numpy()
                # faster_rcnn/fcos/retinanet were all trained with an nc+1-class
                # head (background=0 reserved, real classes 1..nc — confirmed by
                # inspecting cls_logits.weight shape on-disk, e.g. retinanet's
                # RetinaNetClassificationHead(..., nc+1) in train_retinanet.py).
                # torchvision's own postprocess returns these labels as-is
                # (1..nc), but VehicleTestDataset's GT + coco_evaluate() both
                # work in 0-indexed space (0..nc-1) and coco_evaluate adds the
                # +1 itself when building category_id. Shift back to 0-indexed
                # here so gt/pred use the same category_id after that +1 —
                # without this, predicted category_id was off by one from GT
                # (2..10 vs 1..9) and would essentially never match.
                labels = out["labels"].numpy() - 1
                mask   = (scores >= conf) & (labels >= 0)
                boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
                if class_agnostic:
                    labels = np.zeros_like(labels)
                    gt_l   = torch.zeros_like(gt_l)
                preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
                gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


@torch.no_grad()
def infer_rtdetr(ckpt_path: Path, dataloader, device, conf: float):
    """Ultralytics RT-DETR inference."""
    from ultralytics import RTDETR
    model = RTDETR(str(ckpt_path))
    model.to(device)
    preds, gts = [], []
    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        for img_t, gt_b, gt_l, img_id in zip(imgs, gt_boxes_list, gt_labels_list, img_ids):
            np_img = (img_t.permute(1,2,0).numpy() * 255).astype(np.uint8)
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
            results = model.predict(np_img, conf=conf, verbose=False, device=device)
            r = results[0]
            boxes  = r.boxes.xyxy.cpu().numpy()   if len(r.boxes) else np.zeros((0,4))
            scores = r.boxes.conf.cpu().numpy()   if len(r.boxes) else np.zeros((0,))
            labels = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros((0,),dtype=int)
            nc_ckpt = int(model.model.nc)
            if nc_ckpt != VEHICLE_NC:
                labels = np.zeros_like(labels)
                gt_l   = torch.zeros_like(gt_l)
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


@torch.no_grad()
def infer_yolov5(ckpt_path: Path, dataloader, device, conf: float):
    """YOLOv5xu inference. These checkpoints were trained/saved via
    ultralytics' own `YOLO` trainer (train_yolov5xu.py: `model = YOLO(args.weights)`,
    saved straight from `results.save_dir`) — they load natively via
    `ultralytics.YOLO`, so there's no need for the old torch.hub-based
    "ultralytics/yolov5" repo path (which also requires a network fetch of
    the repo code on first use and isn't how these weights were produced)."""
    from ultralytics import YOLO
    model = YOLO(str(ckpt_path))
    return _infer_ultralytics_yolo(model, dataloader, device, conf)


def _infer_ultralytics_yolo(model, dataloader, device, conf):
    preds, gts = [], []
    for imgs, gt_boxes_list, gt_labels_list, img_ids in dataloader:
        for img_t, gt_b, gt_l, img_id in zip(imgs, gt_boxes_list, gt_labels_list, img_ids):
            # img_t is RGB (VehicleTestDataset converts BGR->RGB for the rgb
            # modality); ultralytics' raw-array predict() path expects BGR
            # (same convention as cv2.imread) and flips internally, matching
            # infer_rtdetr's handling below.
            np_img = (img_t.permute(1,2,0).numpy() * 255).astype(np.uint8)
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
            results = model.predict(np_img, conf=conf, verbose=False, device=device)
            r = results[0]
            boxes  = r.boxes.xyxy.cpu().numpy()            if len(r.boxes) else np.zeros((0,4))
            scores = r.boxes.conf.cpu().numpy()            if len(r.boxes) else np.zeros((0,))
            labels = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros((0,),dtype=int)
            try:
                nc_ckpt = int(model.model.yaml["nc"])
            except Exception:
                nc_ckpt = VEHICLE_NC
            if nc_ckpt != VEHICLE_NC:
                labels = np.zeros_like(labels)
                gt_l   = torch.zeros_like(gt_l)
            preds.append({"img_id": img_id, "boxes": boxes, "scores": scores, "labels": labels})
            gts.append(  {"img_id": img_id, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
    return preds, gts


# ── COCO evaluation ────────────────────────────────────────────────────────
def coco_evaluate(preds, gts, nc: int):
    """
    preds: list of {img_id, boxes[N,4] xyxy, scores[N], labels[N]}
    gts:   list of {img_id, boxes[N,4] xyxy, labels[N]}
    Returns {map50, map50_95}
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images_list, ann_list, det_list = [], [], []
    ann_id = 1
    seen = set()

    for g in gts:
        iid = int(g["img_id"])
        if iid not in seen:
            images_list.append({"id": iid, "width": IMG_SIZE, "height": IMG_SIZE,
                                 "file_name": str(iid)})
            seen.add(iid)
        for box, lbl in zip(g["boxes"], g["labels"]):
            x1,y1,x2,y2 = [float(v) for v in box]
            w,h = max(0., x2-x1), max(0., y2-y1)
            ann_list.append({"id": ann_id, "image_id": iid,
                             "category_id": int(lbl) + 1,
                             "bbox": [x1,y1,w,h], "area": w*h, "iscrowd": 0})
            ann_id += 1

    for p in preds:
        iid = int(p["img_id"])
        for box, score, lbl in zip(p["boxes"], p["scores"], p["labels"]):
            x1,y1,x2,y2 = [float(v) for v in box]
            w,h = max(0., x2-x1), max(0., y2-y1)
            det_list.append({"image_id": iid, "category_id": int(lbl) + 1,
                             "bbox": [x1,y1,w,h], "score": float(score)})

    if not ann_list:
        return {"map50": 0.0, "map50_95": 0.0}

    import io, contextlib, tempfile, json as _json
    _null = io.StringIO()

    cats = [{"id": i+1, "name": VEHICLE_NAMES.get(i, str(i))} for i in range(nc)]
    with contextlib.redirect_stdout(_null):
        gt_coco = COCO()
        gt_coco.dataset = {"images": images_list, "annotations": ann_list, "categories": cats}
        gt_coco.createIndex()

    if not det_list:
        return {"map50": 0.0, "map50_95": 0.0}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        _json.dump(det_list, f)
        tmp = f.name
    try:
        with contextlib.redirect_stdout(_null):
            dt_coco = gt_coco.loadRes(tmp)
            ev = COCOeval(gt_coco, dt_coco, "bbox")
            ev.evaluate(); ev.accumulate(); ev.summarize()
        return {"map50": float(ev.stats[1]), "map50_95": float(ev.stats[0])}
    finally:
        os.unlink(tmp)


# ── Per-condition evaluation loop ───────────────────────────────────────────
def evaluate_one(model_type, modality, ckpt_path, device, conf, workers):
    print(f"\n  [{model_type}/{modality}] loading {ckpt_path.name} …")
    t0 = time.time()

    all_preds, all_gts = [], []
    per_cond = {}
    eval_nc   = VEHICLE_NC
    id_offset = 0     # keeps img_ids globally unique across conditions

    for cond in CONDITIONS:
        ds = VehicleTestDataset(cond, modality)
        if len(ds) == 0:
            print(f"    {cond}: 0 images — skipping")
            per_cond[cond] = {"map50": 0.0, "map50_95": 0.0}
            continue

        loader = DataLoader(ds, batch_size=4, shuffle=False,
                            num_workers=workers, collate_fn=collate_fn)

        if model_type in ("faster_rcnn", "fcos", "retinanet", "def_detr"):
            model, nc, agnostic, in_ch = load_torchvision_model(model_type, ckpt_path, device, modality)
            preds, gts = infer_torchvision(model, model_type, loader, device, conf, agnostic,
                                            modality=modality, in_channels=in_ch)
            eval_nc = 1 if agnostic else VEHICLE_NC
            del model
            torch.cuda.empty_cache()
        elif model_type == "rtdetr":
            preds, gts = infer_rtdetr(ckpt_path, loader, device, conf)
        elif model_type == "yolov5xu":
            preds, gts = infer_yolov5(ckpt_path, loader, device, conf)
        else:
            raise ValueError(f"Unknown model: {model_type}")

        # Offset img_ids so all conditions have unique IDs in the overall pool
        for p in preds:
            p["img_id"] += id_offset
        for g in gts:
            g["img_id"] += id_offset
        id_offset += len(ds)

        m = coco_evaluate(preds, gts, eval_nc)
        per_cond[cond] = m
        all_preds.extend(preds)
        all_gts.extend(gts)
        print(f"    {cond:9s}: mAP@.5={m['map50']:.4f}  mAP@.5:.95={m['map50_95']:.4f}  "
              f"({len(ds)} images)")

    if all_gts:
        overall = coco_evaluate(all_preds, all_gts, eval_nc)
    else:
        overall = {"map50": 0.0, "map50_95": 0.0}

    elapsed = time.time() - t0
    print(f"    OVERALL: mAP@.5={overall['map50']:.4f}  mAP@.5:.95={overall['map50_95']:.4f}  "
          f"({elapsed:.0f}s)")
    return {"overall": overall, **per_cond}


# ── Table printer ───────────────────────────────────────────────────────────
def print_table(results):
    COL_W = 14
    SEP   = "─" * COL_W

    CONDS_HDR = ["Overall", "FOG", "LOWLIGHT", "RAIN", "SNOW"]
    col_parts  = "  ".join(f"{h:^{COL_W}}" for h in CONDS_HDR)
    header1    = f"{'Model':<18} {'Mod':<5}   {col_parts}"
    sub_parts  = "  ".join(f"{'mAP50/mAP95':^{COL_W}}" for _ in CONDS_HDR)
    header2    = f"{'':18} {'':5}   {sub_parts}"
    rule = "─" * len(header1)

    print()
    print("  VEHICLE DETECTION — PER-CONDITION EVALUATION")
    print("  " + rule)
    print("  " + header1)
    print("  " + header2)
    print("  " + rule)

    prev_model = None
    for (model_type, modality), metrics in sorted(results.items()):
        if model_type != prev_model and prev_model is not None:
            print("  " + "·" * len(rule))
        prev_model = model_type

        def fmt(cond):
            m = metrics.get(cond, {})
            a, b = m.get("map50", 0.), m.get("map50_95", 0.)
            return f"{a:.3f} / {b:.3f}"

        row = (f"  {model_type:<18} {modality:<5} "
               f"  {fmt('overall'):^{COL_W}}"
               f"  {fmt('fog'):^{COL_W}}"
               f"  {fmt('lowlight'):^{COL_W}}"
               f"  {fmt('rain'):^{COL_W}}"
               f"  {fmt('snow'):^{COL_W}}")
        print(row)

    print("  " + rule)

    # Best model per condition
    print("\n  ★ BEST mAP@.5 per condition:")
    for cond in ["overall"] + CONDITIONS:
        best_key = max(results, key=lambda k: results[k].get(cond, {}).get("map50", 0.))
        bm, bmod = best_key
        bval = results[best_key].get(cond, {}).get("map50", 0.)
        print(f"    {cond:10s}: {bm}/{bmod}  ({bval:.4f})")
    print()


# ── CSV / JSON export ───────────────────────────────────────────────────────
def save_results(results):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for (model_type, modality), metrics in results.items():
        row = {"model": model_type, "modality": modality}
        for cond in ["overall"] + CONDITIONS:
            m = metrics.get(cond, {})
            row[f"{cond}_map50"]    = round(m.get("map50",    0.), 6)
            row[f"{cond}_map50_95"] = round(m.get("map50_95", 0.), 6)
        rows.append(row)

    csv_path = OUT_DIR / "eval_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV  → {csv_path}")

    json_path = OUT_DIR / "eval_results.json"
    json_path.write_text(json.dumps(
        {f"{m}/{mod}": v for (m, mod), v in results.items()}, indent=2))
    print(f"  JSON → {json_path}")


# ── Main ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device",  default="0")
    p.add_argument("--img-size", type=int, default=IMG_SIZE)
    p.add_argument("--conf",    type=float, default=0.001,
                   help="confidence threshold for COCO detections")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--models",  nargs="+",
                   help="limit to specific models, e.g. --models faster_rcnn fcos")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Checkpoints: {CKPT_DIR}\n")

    models_to_run = MODELS_TO_EVAL
    if args.models:
        models_to_run = [(m, mod, ckpt) for m, mod, ckpt in MODELS_TO_EVAL
                         if m in args.models]

    results = {}
    for model_type, modality, ckpt_fname in models_to_run:
        ckpt_path = CKPT_DIR / ckpt_fname
        if not ckpt_path.exists():
            print(f"  SKIP {model_type}/{modality}: {ckpt_path} not found")
            continue
        try:
            metrics = evaluate_one(model_type, modality, ckpt_path,
                                   device, args.conf, args.workers)
            results[(model_type, modality)] = metrics
        except Exception as e:
            print(f"  ERROR {model_type}/{modality}: {e}")
            import traceback; traceback.print_exc()

    if results:
        print_table(results)
        save_results(results)


if __name__ == "__main__":
    main()
