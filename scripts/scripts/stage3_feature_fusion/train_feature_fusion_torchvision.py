#!/usr/bin/env python3
"""
Feature-Level (Mid-Fusion) Training for Faster R-CNN, FCOS, and RetinaNet.

Architecture:
  RGB stream   →  ResNet50 body  →  RGB features  ──┐
                                                      CrossModalSEFusion
  LWIR stream  →  ResNet50 body  →  LWIR features  ──┘
                                                      ↓
                                                     FPN
                                                      ↓
                                             Detector head (unchanged)

Compared to early fusion (4-channel input), feature-level fusion:
  - Preserves modality-specific statistics in separate batch-norm tracks
  - Uses cross-modal attention to dynamically weight each modality's contribution
  - Enables independent pretrained initialization for each stream

Usage:
  python train_feature_fusion_torchvision.py --model faster_rcnn --epochs 70 --device 0
  python train_feature_fusion_torchvision.py --model fcos        --epochs 70 --device 0
  python train_feature_fusion_torchvision.py --model retinanet   --epochs 70 --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import copy
import csv
import functools
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FCOS_ResNet50_FPN_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
    fcos_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSClassificationHead
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.ops.feature_pyramid_network import LastLevelP6P7, LastLevelMaxPool
import torchvision

sys.path.insert(0, str(Path(__file__).parent))
from feature_fusion_modules import (
    DualStreamBackboneWithFPN,
    CrossModalSEFusion,
    dual_modal_collate_fn,
    evaluate_detections,
    read_label_file,
    set_seed,
    to_float01,
    xywhn_to_xyxy,
)
import gpu_utils

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

# Real dataset layout: <DATASET_ROOT>/{rgb,nir}/{train,test}/<weather>/image/<scenario>/<frame>.png
# with paired YOLO-format labels under .../<weather>/labels/<scenario>/<frame>.txt.
# VehicleDualModalDataset below rglobs each split root, combining all weather
# conditions (fog/lowlight/rain/snow) into a single train/test set.
DATASET_ROOT = Path("/home/faculty1/Sourabh/vehicle/dataset")
RGB_TRAIN = DATASET_ROOT / "rgb" / "train"
RGB_TEST = DATASET_ROOT / "rgb" / "test"
IR_TRAIN = DATASET_ROOT / "nir" / "train"
IR_TEST = DATASET_ROOT / "nir" / "test"


# ──────────────────────────────────────────────────────────────────────────────
# Dataset (real vehicle project layout — nested weather/scenario directories)
# ──────────────────────────────────────────────────────────────────────────────

class VehicleDualModalDataset(Dataset):
    """
    Paired RGB + NIR dataset matching this project's on-disk layout (see
    DATASET_ROOT above), rather than the flat-directory layout assumed by
    feature_fusion_modules.DualModalDataset. Pairs each RGB image with the
    NIR image at the same relative path, and derives the label path by
    swapping "image" -> "labels" in the relative path (mirrors
    stage2_input_fusion/train_faster_rcnn_rgb_ir.py's FusionFasterRCNNDataset).
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, rgb_split_dir, ir_split_dir, names, img_size=640, augment=False):
        self.rgb_base = Path(rgb_split_dir)
        self.ir_base = Path(ir_split_dir)
        self.names = names
        self.nc = len(names)
        self.img_size = int(img_size)
        self.augment = bool(augment)

        self.image_files = sorted(
            p for p in self.rgb_base.rglob("*") if p.suffix.lower() in self.IMAGE_EXTS
        )
        if not self.image_files:
            raise RuntimeError(f"No images found under {self.rgb_base}")

        self.samples = []
        self.class_counts = np.zeros(self.nc, dtype=np.int64)
        for idx, img_path in enumerate(self.image_files):
            rel = img_path.relative_to(self.rgb_base)
            ir_path = self.ir_base / rel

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
            ir = cv2.cvtColor(ir[:, :, :3], cv2.COLOR_BGR2GRAY)
        ir = to_float01(ir)
        return np.stack([ir, ir, ir], axis=-1)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        rgb = self._load_rgb(s["rgb_path"])
        ir = self._load_ir(s["ir_path"])

        if rgb.shape[:2] != (self.img_size, self.img_size):
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if ir.shape[:2] != (self.img_size, self.img_size):
            ir = cv2.resize(ir, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        h, w = rgb.shape[:2]
        labels = s["labels"].copy()

        if self.augment and random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            ir = np.fliplr(ir).copy()
            if labels.size:
                labels[:, 1] = 1.0 - labels[:, 1]

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float()
        ir_t = torch.from_numpy(ir).permute(2, 0, 1).float()

        boxes_np, cls_np = xywhn_to_xyxy(labels, w, h, self.nc)
        boxes = torch.as_tensor(boxes_np, dtype=torch.float32)
        # torchvision expects labels 1..nc (0 = background)
        labels_t = torch.as_tensor(cls_np + 1, dtype=torch.int64)
        area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if len(boxes) else torch.zeros(0, dtype=torch.float32))

        target = {
            "boxes": boxes,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(labels_t), dtype=torch.int64),
        }
        return rgb_t, ir_t, target


# ──────────────────────────────────────────────────────────────────────────────
# Dual-Stream Model Builders
# ──────────────────────────────────────────────────────────────────────────────

def _resnet50_body(pretrained: bool = True):
    """Returns the ResNet50 layer stages as named children (for feature extraction)."""
    import torchvision.models as tvm
    weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.resnet50(weights=weights)
    # Return the module—DualStreamBackboneWithFPN iterates named_children()
    return m


class _ResNet50IntermediateFeatures(nn.Module):
    """Extracts {layer1..layer4} outputs from ResNet50, matching torchvision IntermediateLayerGetter."""

    RETURN_LAYERS = {
        "layer1": "0",
        "layer2": "1",
        "layer3": "2",
        "layer4": "3",
    }
    # Channel widths for ResNet50
    IN_CHANNELS = [256, 512, 1024, 2048]

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision.models as tvm
        weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        base = tvm.resnet50(weights=weights)
        # Build sequential stages
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x):
        x = self.stem(x)
        out = {}
        x = self.layer1(x); out["0"] = x
        x = self.layer2(x); out["1"] = x
        x = self.layer3(x); out["2"] = x
        x = self.layer4(x); out["3"] = x
        return out


class DualStreamBackbone(nn.Module):
    """
    Runs two ResNet50 bodies on RGB and LWIR inputs, fuses at each stage,
    then runs FPN. Returns OrderedDict of FPN feature maps.

    out_channels = 256 (FPN standard).
    """

    FPN_OUT = 256

    def __init__(self, pretrained: bool = True, extra_blocks=None):
        super().__init__()
        self.rgb_body = _ResNet50IntermediateFeatures(pretrained)
        self.ir_body = _ResNet50IntermediateFeatures(pretrained)

        channel_sizes = {k: c for k, c in zip(["0", "1", "2", "3"], _ResNet50IntermediateFeatures.IN_CHANNELS)}
        from feature_fusion_modules import MultiScaleCrossModalFusion
        self.fusion = MultiScaleCrossModalFusion(channel_sizes, reduction=16)

        from torchvision.ops import FeaturePyramidNetwork
        if extra_blocks is None:
            extra_blocks = LastLevelMaxPool()
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=_ResNet50IntermediateFeatures.IN_CHANNELS,
            out_channels=self.FPN_OUT,
            extra_blocks=extra_blocks,
        )
        self.out_channels = self.FPN_OUT

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) == 2:
            x_rgb, x_ir = x
        else:
            x_rgb = x
            x_ir = x.mean(dim=1, keepdim=True).expand_as(x)

        rgb_feats = self.rgb_body(x_rgb)
        ir_feats = self.ir_body(x_ir)
        fused = self.fusion(rgb_feats, ir_feats)
        return self.fpn(fused)


# ── Legacy backbone (matches FCOS / RetinaNet checkpoints trained with older code) ──
# Architecture differences vs current DualStreamBackbone:
#   - Only 3 fusion levels (layer1, layer2, layer3 — layer4 excluded)
#   - SE gates receive concatenated (2×) channels; output is also 2× per-stream channels
#   - FPN in_channels = [512, 1024, 2048]  (vs current [256, 512, 1024, 2048])

class _LegacyCrossModalSEFusion(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        cat_ch = channels * 2
        bot = cat_ch // reduction
        def _gate():
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(cat_ch, bot), nn.ReLU(inplace=True),
                nn.Linear(bot, cat_ch), nn.Sigmoid(),
            )
        self.rgb_gate = _gate()
        self.ir_gate  = _gate()
        self.reduce   = nn.Sequential(
            nn.Conv2d(cat_ch * 2, cat_ch, 1, bias=False),
            nn.BatchNorm2d(cat_ch),
        )

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([rgb, ir], dim=1)
        rw = self.rgb_gate(cat).unsqueeze(-1).unsqueeze(-1)
        iw = self.ir_gate(cat).unsqueeze(-1).unsqueeze(-1)
        return self.reduce(torch.cat([cat * rw, cat * iw], dim=1))


class _LegacyMultiScaleCrossModalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusions = nn.ModuleDict({
            "0": _LegacyCrossModalSEFusion(256,  16),
            "1": _LegacyCrossModalSEFusion(512,  16),
            "2": _LegacyCrossModalSEFusion(1024, 16),
        })

    def forward(self, rgb_feats, ir_feats):
        return {k: self.fusions[k](rgb_feats[k], ir_feats[k]) for k in self.fusions}


class _LegacyDualStreamBackbone(nn.Module):
    FPN_OUT = 256

    def __init__(self, pretrained: bool = True, extra_blocks=None):
        super().__init__()
        self.rgb_body = _ResNet50IntermediateFeatures(pretrained)
        self.ir_body  = _ResNet50IntermediateFeatures(pretrained)
        self.fusion   = _LegacyMultiScaleCrossModalFusion()
        from torchvision.ops import FeaturePyramidNetwork
        if extra_blocks is None:
            extra_blocks = LastLevelMaxPool()
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[512, 1024, 2048],
            out_channels=self.FPN_OUT,
            extra_blocks=extra_blocks,
        )
        self.out_channels = self.FPN_OUT

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) == 2:
            x_rgb, x_ir = x
        else:
            x_rgb = x
            x_ir = x.mean(dim=1, keepdim=True).expand_as(x)
        rgb_feats = self.rgb_body(x_rgb)
        ir_feats  = self.ir_body(x_ir)
        fused = self.fusion(
            {k: rgb_feats[k] for k in ("0", "1", "2")},
            {k: ir_feats[k]  for k in ("0", "1", "2")},
        )
        return self.fpn(fused)


# ──────────────────────────────────────────────────────────────────────────────
# Dual-Input GeneralizedRCNN wrapper
# (torchvision detectors assume a single tensor input; we override transform + forward)
# ──────────────────────────────────────────────────────────────────────────────

class DualInputFasterRCNN(nn.Module):
    """Faster R-CNN with dual-stream backbone. Accepts (rgb_list, ir_list, targets)."""

    def __init__(self, nc: int = 2, pretrained_backbone: bool = True):
        super().__init__()
        # Build backbone
        backbone = DualStreamBackbone(pretrained=pretrained_backbone, extra_blocks=LastLevelMaxPool())

        # Build a standard Faster R-CNN but replace its backbone
        base = fasterrcnn_resnet50_fpn_v2(weights=None, num_classes=nc + 1)
        base.backbone = backbone

        # Replace box predictor
        in_features = base.roi_heads.box_predictor.cls_score.in_features
        base.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc + 1)

        self.model = base
        # Patch the transform to skip image normalization for IR (we handle it)
        self.model.transform.image_mean = [0.485, 0.456, 0.406]
        self.model.transform.image_std = [0.229, 0.224, 0.225]

    def forward(self, rgb_images, ir_images, targets=None):
        # Torchvision's GeneralizedRCNN.forward expects List[Tensor]
        # We concatenate rgb+ir into a dummy 6-ch input for transform, then split in backbone.
        # Simpler: just bypass GeneralizedRCNN.transform for the backbone call.
        device = rgb_images[0].device

        # Stack into (B,3,H,W) tensors
        rgb = torch.stack(rgb_images).to(device)
        ir = torch.stack(ir_images).to(device)

        # Torchvision transform handles List[Tensor] → ImageList
        if self.training:
            images_for_transform = rgb_images
            images, targets = self.model.transform(images_for_transform, targets)
            # Patch the ImageList tensor with the dual-stream tuple
            images.tensors = (rgb, ir)  # backbone sees a tuple
            return self.model.forward_impl(images, targets)
        else:
            images_for_transform = rgb_images
            images, _ = self.model.transform(images_for_transform, None)
            images.tensors = (rgb, ir)
            detections = self.model.forward_impl(images, None)
            return self.model.transform.postprocess(detections, images.image_sizes,
                                                    [(img.shape[-2], img.shape[-1]) for img in rgb_images])


def _patch_generalized_rcnn(model_cls):
    """Monkey-patch GeneralizedRCNN to expose forward_impl (bypasses normal forward)."""
    import torchvision.models.detection.generalized_rcnn as grcnn

    if not hasattr(grcnn.GeneralizedRCNN, "forward_impl"):
        orig_forward = grcnn.GeneralizedRCNN.forward

        def forward_impl(self, images, targets=None):
            # This is the inner part of forward after transform
            features = self.backbone(images.tensors)
            if isinstance(features, torch.Tensor):
                features = {"0": features}
            proposals, proposal_losses = self.rpn(images, features, targets)
            detections, detector_losses = self.roi_heads(features, proposals,
                                                          images.image_sizes, targets)
            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)
            if self.training:
                return losses
            return detections

        grcnn.GeneralizedRCNN.forward_impl = forward_impl


# ──────────────────────────────────────────────────────────────────────────────
# Simpler approach: custom DualStreamDetector using torchvision components
# ──────────────────────────────────────────────────────────────────────────────

class DualStreamDetector(nn.Module):
    """
    Generic dual-stream detector that wraps any torchvision GeneralizedRCNN
    variant and replaces its backbone with DualStreamBackbone.

    The forward() accepts (rgb_list, ir_list, targets) and internally:
      1. Normalizes both streams separately
      2. Runs dual-stream backbone → fused FPN features
      3. Passes fused features through the original detection head
    """

    RGB_MEAN = torch.tensor([0.485, 0.456, 0.406])
    RGB_STD = torch.tensor([0.229, 0.224, 0.225])
    IR_MEAN = torch.tensor([0.3153, 0.3153, 0.3153])
    IR_STD = torch.tensor([0.0451, 0.0451, 0.0451])

    def __init__(self, detector_name: str, nc: int = 2, pretrained_backbone: bool = True,
                 img_size: int = 640, legacy_backbone: bool = False):
        super().__init__()
        self.nc = nc
        self.img_size = img_size
        self.detector_name = detector_name

        # Build dual-stream backbone
        if detector_name in ("faster_rcnn",):
            extra_blocks = LastLevelMaxPool()
        else:
            extra_blocks = LastLevelP6P7(256, 256)
        if legacy_backbone:
            self.backbone = _LegacyDualStreamBackbone(pretrained=pretrained_backbone, extra_blocks=extra_blocks)
        else:
            self.backbone = DualStreamBackbone(pretrained=pretrained_backbone, extra_blocks=extra_blocks)

        # Build detector head using torchvision (throw away their backbone)
        if detector_name == "faster_rcnn":
            self._build_faster_rcnn(nc)
        elif detector_name == "fcos":
            self._build_fcos(nc)
        elif detector_name == "retinanet":
            self._build_retinanet(nc)
        else:
            raise ValueError(f"Unknown detector: {detector_name}")

    def _build_faster_rcnn(self, nc):
        import torchvision.models.detection as det
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.rpn import RPNHead, RegionProposalNetwork
        from torchvision.models.detection.roi_heads import RoIHeads
        from torchvision.ops import MultiScaleRoIAlign

        # Use the existing head parts from a pre-initialized Faster R-CNN
        tmp = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            num_classes=91,
        )
        self.rpn = tmp.rpn
        self.roi_heads = tmp.roi_heads
        # Re-build final predictor for our nc
        in_feats = self.roi_heads.box_predictor.cls_score.in_features
        self.roi_heads.box_predictor = FastRCNNPredictor(in_feats, nc + 1)
        self.transform = tmp.transform

    def _build_fcos(self, nc):
        tmp = fcos_resnet50_fpn(
            weights=FCOS_ResNet50_FPN_Weights.DEFAULT,
            num_classes=91,  # must match DEFAULT COCO weights; head is replaced below
        )
        self.fcos_head = tmp.head
        # Replace classification head
        num_anchors = self.fcos_head.classification_head.num_anchors
        self.fcos_head.classification_head = FCOSClassificationHead(
            in_channels=256,
            num_anchors=num_anchors,
            num_classes=nc,
            norm_layer=functools.partial(nn.GroupNorm, 32),
        )
        self.anchor_generator = tmp.anchor_generator
        self.transform = tmp.transform
        self._fcos_postdetect = tmp.postprocess_detections
        self._fcos_tmp = tmp

    def _build_retinanet(self, nc):
        tmp = retinanet_resnet50_fpn_v2(
            weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT,
            num_classes=91,  # must match DEFAULT COCO weights; head is replaced below
        )
        self.retinanet_head = tmp.head
        num_anchors = tmp.head.classification_head.num_anchors
        self.retinanet_head.classification_head = RetinaNetClassificationHead(
            in_channels=256,
            num_anchors=num_anchors,
            num_classes=nc,
            norm_layer=functools.partial(nn.GroupNorm, 32),
        )
        self.anchor_generator = tmp.anchor_generator
        self.transform = tmp.transform
        self._rn_tmp = tmp

    def _normalize(self, images, mean, std):
        mean = mean.to(images[0].device)
        std = std.to(images[0].device)
        return [(img - mean[:, None, None]) / std[:, None, None] for img in images]

    def forward(self, rgb_images, ir_images, targets=None):
        device = rgb_images[0].device
        if self.detector_name == "faster_rcnn":
            return self._forward_faster_rcnn(rgb_images, ir_images, targets)
        elif self.detector_name == "fcos":
            return self._forward_fcos(rgb_images, ir_images, targets)
        elif self.detector_name == "retinanet":
            return self._forward_retinanet(rgb_images, ir_images, targets)

    def _resize_norm(self, imgs, mean, std, H_t, W_t, device):
        """Resize each image to (H_t, W_t) then normalise."""
        mean = mean.to(device); std = std.to(device)
        out = []
        for img in imgs:
            r = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(H_t, W_t),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
            out.append((r - mean[:, None, None]) / std[:, None, None])
        return out

    def _forward_faster_rcnn(self, rgb_images, ir_images, targets):
        device = rgb_images[0].device
        images, targets = self.transform(rgb_images, targets)
        H_t, W_t = images.tensors.shape[-2:]

        rgb_norm = self._resize_norm(rgb_images, self.RGB_MEAN, self.RGB_STD, H_t, W_t, device)
        ir_norm  = self._resize_norm(ir_images,  self.IR_MEAN,  self.IR_STD,  H_t, W_t, device)
        features = self.backbone((torch.stack(rgb_norm), torch.stack(ir_norm)))

        proposals, prop_losses = self.rpn(images, features, targets)
        detections, det_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
        if self.training:
            losses = {}; losses.update(prop_losses); losses.update(det_losses)
            return losses
        return self.transform.postprocess(
            detections, images.image_sizes,
            [(img.shape[-2], img.shape[-1]) for img in rgb_images],
        )

    def _forward_fcos(self, rgb_images, ir_images, targets):
        device = rgb_images[0].device
        tmp = self._fcos_tmp
        # Run transform first so backbone resolution matches images.image_sizes,
        # keeping anchor strides = image_size / feat_size correct.
        images, targets = self.transform(rgb_images, targets)
        H_t, W_t = images.tensors.shape[-2:]

        rgb_norm = self._resize_norm(rgb_images, self.RGB_MEAN, self.RGB_STD, H_t, W_t, device)
        ir_norm  = self._resize_norm(ir_images,  self.IR_MEAN,  self.IR_STD,  H_t, W_t, device)
        features = self.backbone((torch.stack(rgb_norm), torch.stack(ir_norm)))

        # Our backbone produces 6 FPN levels ('0','1','2','3','p6','p7') but the standard
        # FCOS anchor_generator expects 5 (standard backbone uses only 3 body levels + P6P7).
        # Drop the finest level so sizes/strides align.
        feat_list = list(features.values())[1:]
        anchors = self.anchor_generator(images, feat_list)
        head_outputs = self.fcos_head(feat_list)
        if self.training:
            # FCOS head uses 0-indexed classes; DualModalDataset provides 1-indexed → shift back
            targets_0idx = [{**t, "labels": t["labels"] - 1} for t in targets]
            num_per_level_hw = [x.size(2) * x.size(3) for x in feat_list]
            return tmp.compute_loss(targets_0idx, head_outputs, anchors, num_per_level_hw)
        num_per_level_hw = [x.size(2) * x.size(3) for x in feat_list]
        split_head = {k: list(v.split(num_per_level_hw, dim=1)) for k, v in head_outputs.items()}
        split_anchors = [list(a.split(num_per_level_hw)) for a in anchors]
        detections = tmp.postprocess_detections(split_head, split_anchors, images.image_sizes)
        detections = self.transform.postprocess(
            detections, images.image_sizes,
            [(img.shape[-2], img.shape[-1]) for img in rgb_images],
        )
        # FCOS postprocess_detections outputs 0-indexed labels; shift to 1-indexed
        # so they match the GT convention used by DualModalDataset and evaluate_detections.
        for det in detections:
            det["labels"] = det["labels"] + 1
        return detections

    def _forward_retinanet(self, rgb_images, ir_images, targets):
        device = rgb_images[0].device
        tmp = self._rn_tmp
        images, targets = self.transform(rgb_images, targets)
        H_t, W_t = images.tensors.shape[-2:]

        rgb_norm = self._resize_norm(rgb_images, self.RGB_MEAN, self.RGB_STD, H_t, W_t, device)
        ir_norm  = self._resize_norm(ir_images,  self.IR_MEAN,  self.IR_STD,  H_t, W_t, device)
        features = self.backbone((torch.stack(rgb_norm), torch.stack(ir_norm)))

        # Same 6→5 level trimming as FCOS (backbone produces 6 levels, anchor_generator expects 5)
        feat_list = list(features.values())[1:]
        anchors = self.anchor_generator(images, feat_list)
        head_outputs = self.retinanet_head(feat_list)
        if self.training:
            # RetinaNet head uses 0-indexed classes; DualModalDataset provides 1-indexed → shift back
            targets_0idx = [{**t, "labels": t["labels"] - 1} for t in targets]
            return tmp.compute_loss(targets_0idx, head_outputs, anchors)
        num_per_level_hw = [x.size(2) * x.size(3) for x in feat_list]
        HWA = head_outputs["cls_logits"].size(1)
        A = HWA // sum(num_per_level_hw)
        num_anchors_per_level = [hw * A for hw in num_per_level_hw]
        split_head = {k: list(v.split(num_anchors_per_level, dim=1)) for k, v in head_outputs.items()}
        split_anchors = [list(a.split(num_anchors_per_level)) for a in anchors]
        detections = tmp.postprocess_detections(split_head, split_anchors, images.image_sizes)
        detections = self.transform.postprocess(
            detections, images.image_sizes,
            [(img.shape[-2], img.shape[-1]) for img in rgb_images],
        )
        for det in detections:
            det["labels"] = det["labels"] + 1
        return detections


# ──────────────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def collate_fn(batch):
    rgbs, irs, targets = zip(*batch)
    return list(rgbs), list(irs), list(targets)


def build_pred_gt_stores(model, loader, device, nc):
    model.eval()
    pred_store, gt_store = {}, {}
    with torch.no_grad():
        for batch_idx, (rgb_imgs, ir_imgs, targets) in enumerate(loader):
            rgb_imgs = [img.to(device) for img in rgb_imgs]
            ir_imgs = [img.to(device) for img in ir_imgs]
            outputs = model(rgb_imgs, ir_imgs)
            for i, (out, tgt) in enumerate(zip(outputs, targets)):
                img_id = int(tgt["image_id"][0])
                pred_store[img_id] = {
                    "boxes": out["boxes"].cpu().numpy(),
                    "scores": out["scores"].cpu().numpy(),
                    "labels": out["labels"].cpu().numpy(),
                }
                gt_store[img_id] = {
                    "boxes": tgt["boxes"].numpy(),
                    "labels": tgt["labels"].numpy(),
                }
    return pred_store, gt_store


def train_one_epoch(model, loader, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    amp_on = device.type == "cuda"
    for rgb_imgs, ir_imgs, targets in loader:
        rgb_imgs = [img.to(device, non_blocking=True) for img in rgb_imgs]
        ir_imgs  = [img.to(device, non_blocking=True) for img in ir_imgs]
        targets  = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.autocast("cuda", enabled=amp_on):
            loss_dict = model(rgb_imgs, ir_imgs, targets)
            loss = sum(loss_dict.values())

        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

        total_loss += loss_value
    return total_loss / max(len(loader), 1)


def _load_body_weights(sd_src: dict, prefix_src: str, sd_dst: dict, prefix_dst: str) -> int:
    """Copy backbone body weights, remapping conv1/bn1 → stem.0/stem.1."""
    loaded = 0
    for key, val in sd_src.items():
        if not key.startswith(prefix_src):
            continue
        suffix = key[len(prefix_src):]
        # conv1.weight → stem.0.weight; bn1.* → stem.1.*
        if suffix.startswith("conv1"):
            new_suffix = "stem.0." + suffix[len("conv1."):]
        elif suffix.startswith("bn1"):
            new_suffix = "stem.1." + suffix[len("bn1."):]
        elif suffix.startswith("layer"):
            new_suffix = suffix
        else:
            continue
        new_key = prefix_dst + new_suffix
        if new_key in sd_dst and sd_dst[new_key].shape == val.shape:
            sd_dst[new_key] = val
            loaded += 1
    return loaded


def load_pretrained_from_separate(model, ir_ckpt_path, rgb_ckpt_path=None, model_type="faster_rcnn"):
    """
    Initialise dual-stream backbone streams from pre-trained separate-modality checkpoints.
    IR and RGB backbones are each loaded from their respective single-stream checkpoint.
    FPN, RPN, and detection head are also transferred from the IR checkpoint.
    CM-SE fusion layers stay randomly initialised (new module, no source).
    """
    ir_ckpt = torch.load(ir_ckpt_path, map_location="cpu", weights_only=False)
    ir_sd = ir_ckpt.get("model", ir_ckpt)

    if rgb_ckpt_path and Path(rgb_ckpt_path).exists():
        rgb_ckpt = torch.load(rgb_ckpt_path, map_location="cpu", weights_only=False)
        rgb_sd = rgb_ckpt.get("model", rgb_ckpt)
    else:
        rgb_sd = ir_sd

    dst = model.state_dict()
    loaded = 0

    # IR body: backbone.body.* → backbone.ir_body.*
    loaded += _load_body_weights(ir_sd, "backbone.body.", dst, "backbone.ir_body.")
    # RGB body: backbone.body.* → backbone.rgb_body.*
    loaded += _load_body_weights(rgb_sd, "backbone.body.", dst, "backbone.rgb_body.")

    # FPN: backbone.fpn.* → backbone.fpn.*  (same FPN output dim=256)
    for key, val in ir_sd.items():
        if key.startswith("backbone.fpn.") and key in dst and dst[key].shape == val.shape:
            dst[key] = val
            loaded += 1

    # Detection head
    head_prefixes = ["rpn.", "roi_heads."] if model_type == "faster_rcnn" else []
    for pfx in head_prefixes:
        for key, val in ir_sd.items():
            if key.startswith(pfx) and key in dst and dst[key].shape == val.shape:
                dst[key] = val
                loaded += 1

    model.load_state_dict(dst)
    print(f"  Pretrained init: loaded {loaded} tensors (IR+RGB backbones, FPN, head)")
    return model


def main():
    parser = argparse.ArgumentParser(description="Feature-level fusion: Faster R-CNN / FCOS / RetinaNet")
    parser.add_argument("--model", choices=["faster_rcnn", "fcos", "retinanet"], default="faster_rcnn")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch", type=int, default=16, help="dual-stream; 8 safe on A5000 32GB")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--save-dir", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3")
    parser.add_argument("--init-ir", type=str, default=None,
                        help="Path to pre-trained LWIR separate model checkpoint for backbone init")
    parser.add_argument("--init-rgb", type=str, default=None,
                        help="Path to pre-trained RGB separate model checkpoint for backbone init")
    parser.add_argument(
        "--rgb-train", type=str, default=str(RGB_TRAIN),
        help="Path to RGB training images directory"
    )
    parser.add_argument(
        "--ir-train", type=str, default=str(IR_TRAIN),
        help="Path to IR training images directory"
    )
    parser.add_argument(
        "--rgb-test", type=str, default=str(RGB_TEST),
        help="Path to RGB test images directory"
    )
    parser.add_argument(
        "--ir-test", type=str, default=str(IR_TEST),
        help="Path to IR test images directory"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device.isdigit():
        device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    gpu_utils.setup_gpu(device)

    save_dir = Path(args.save_dir) / f"{args.model}_stage3"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Feature-Level Fusion: {args.model.upper()}")
    print(f"Device: {device}  |  Epochs: {args.epochs}  |  Batch: {args.batch}")
    print(f"{'='*60}\n")

    # Datasets
    train_ds = VehicleDualModalDataset(
        rgb_split_dir=Path(args.rgb_train),
        ir_split_dir=Path(args.ir_train),
        names=NAMES,
        img_size=args.img_size,
        augment=True,
    )
    val_ds = VehicleDualModalDataset(
        rgb_split_dir=Path(args.rgb_test),
        ir_split_dir=Path(args.ir_test),
        names=NAMES,
        img_size=args.img_size,
        augment=False,
    )
    print("Class counts:", ", ".join(f"{NAMES[i]}={int(train_ds.class_counts[i])}" for i in sorted(NAMES)))

    _pin = device.type == "cuda"
    _persist = args.workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=_pin, persistent_workers=_persist,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=_pin, persistent_workers=_persist,
    )

    print(f"Train: {len(train_ds)} images  |  Val: {len(val_ds)} images")

    # Model
    model = DualStreamDetector(
        detector_name=args.model,
        nc=NC,
        pretrained_backbone=True,
        img_size=args.img_size,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,}  |  Trainable: {trainable_params:,}")
    gpu_utils.vram_report(model, device, label="model loaded")

    # Pretrained backbone initialisation from separate single-stream checkpoints
    if args.init_ir:
        print(f"\nInitialising dual-stream backbone from pre-trained checkpoints...")
        print(f"  IR  checkpoint: {args.init_ir}")
        print(f"  RGB checkpoint: {args.init_rgb or '(same as IR)'}")
        model = load_pretrained_from_separate(
            model, args.init_ir, args.init_rgb, model_type=args.model
        )
        # Differential LR: lower for pretrained backbone streams, higher for new CM-SE fusion
        backbone_params = (
            list(model.backbone.rgb_body.parameters()) +
            list(model.backbone.ir_body.parameters())
        )
        fusion_params = list(model.backbone.fusion.parameters())
        fpn_head_params = [
            p for n, p in model.named_parameters()
            if not any(n.startswith(f"backbone.{s}") for s in ("rgb_body", "ir_body", "fusion"))
        ]
        optimizer = optim.AdamW([
            {"params": backbone_params, "lr": args.lr * 0.1},
            {"params": fusion_params,   "lr": args.lr},
            {"params": fpn_head_params, "lr": args.lr * 0.5},
        ], weight_decay=1e-4)
        print(f"  Differential LR — backbone: {args.lr*0.1:.1e}, "
              f"fusion: {args.lr:.1e}, fpn+head: {args.lr*0.5:.1e}\n")
    else:
        # Optimizer — cosine LR schedule with warmup
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # CSV logger
    log_path = save_dir / "metrics.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "precision", "recall", "f1", "mAP50", "mAP50_95", "lr"])

    best_map50 = 0.0
    best_path = save_dir / f"{args.model}_stage3_best.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler)
        scheduler.step()

        # Evaluate every epoch (matches stage2 fusion scripts' convention in this project)
        pred_store, gt_store = build_pred_gt_stores(model, val_loader, device, NC)
        metrics = evaluate_detections(pred_store, gt_store, NC)

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"loss={train_loss:.4f} | "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} mAP50={metrics['mAP50']:.3f} | "
            f"lr={lr_now:.2e} | {elapsed:.1f}s"
        )
        gpu_utils.vram_report(model, device, label=f"epoch {epoch}")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.6f}",
                f"{metrics['precision']:.6f}", f"{metrics['recall']:.6f}",
                f"{metrics['f1']:.6f}", f"{metrics['mAP50']:.6f}",
                f"{metrics['mAP50_95']:.6f}", f"{lr_now:.8f}",
            ])

        if metrics["mAP50"] > best_map50:
            best_map50 = metrics["mAP50"]
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "metrics": metrics,
                "args": vars(args),
            }, best_path)
            print(f"  → Best model saved (mAP50={best_map50:.4f})")

    # Final evaluation
    print(f"\nLoading best model from {best_path}")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    pred_store, gt_store = build_pred_gt_stores(model, val_loader, device, NC)
    final = evaluate_detections(pred_store, gt_store, NC)

    print(f"\n{'='*60}")
    print(f"FINAL RESULTS — {args.model.upper()} Feature Fusion")
    print(f"{'='*60}")
    for k, v in final.items():
        print(f"  {k:15s}: {v:.4f}")
    print(f"{'='*60}\n")

    results_path = save_dir / "final_results.csv"
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "fusion_type"] + list(final.keys()))
        writer.writerow([args.model, "feature_level"] + [f"{v:.6f}" for v in final.values()])
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
