#!/usr/bin/env python3
"""
Stage 1 feature-level fusion for the two Ultralytics detectors, built like the Stage 3 torchvision models
(feature_fusion_modules.DualStreamBackboneWithFPN): two full backbones, one for RGB and one for NIR, both
initialised from the same COCO checkpoint, fused at the three backbone outputs (P3, P4, P5) by
CrossModalSEFusion (each modality's global context gates the other; concat + 1x1 conv), after which the
fused features replace the RGB features in the detector's neck and head.

  YOLOv5xu   backbone layers 0..9  (HGNet-free CSP backbone); fusion after layers 4, 6, 9
  RT-DETR-X  backbone layers 0..13 (HGNetv2);                fusion after layers 4, 10, 13

Input: 4-channel R, G, B, NIR images; the NIR channel is replicated to 3 channels for the NIR backbone.
"""

import copy

import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel

from feature_fusion_modules import CrossModalSEFusion

FUSE = {"yolov5xu": (4, 6, 9), "rtdetr-x": (4, 10, 13)}


class _DualStream:
    """Mixin: NIR backbone + cross-modal SE fusion at the backbone outputs."""

    def _build_dual(self, kind):
        self.fuse_at = FUSE[kind]
        self.yaml["channels"] = 4
        last = self.fuse_at[-1]
        self.nir_backbone = copy.deepcopy(self.model[: last + 1])
        chs = self._probe_channels()
        self.fusion = nn.ModuleList(CrossModalSEFusion(c) for c in chs)

    def _probe_channels(self):
        out, x = [], torch.zeros(1, 3, 64, 64)
        with torch.no_grad():
            for m in self.model[: self.fuse_at[-1] + 1]:
                x = m(x)
                if m.i in self.fuse_at:
                    out.append(x.shape[1])
        return out

    def init_nir_from_rgb(self):
        """After the COCO weights are loaded into the RGB path, give the NIR backbone the same weights."""
        last = self.fuse_at[-1]
        self.nir_backbone.load_state_dict(self.model[: last + 1].state_dict())

    def _nir_feats(self, nir):
        feats, x = [], nir.repeat(1, 3, 1, 1)
        for m in self.nir_backbone:
            x = m(x)                       # backbone layers are sequential (f == -1)
            if m.i in self.fuse_at:
                feats.append(x)
        return feats

    def _run(self, x, until_head):
        """Run the RGB path with fusion; returns (y, x) where y holds saved outputs."""
        nir = None
        if x.shape[1] == 4:
            nir = self._nir_feats(x[:, 3:4])
            x = x[:, :3]
        y = []
        layers = self.model[:-1] if until_head else self.model
        for m in layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if nir is not None and m.i in self.fuse_at:
                k = self.fuse_at.index(m.i)
                x = self.fusion[k](x, nir[k])
            y.append(x if m.i in self.save else None)
        return y, x


class DualYOLOv5Model(_DualStream, DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=3, nc=nc, verbose=verbose)
        self._build_dual("yolov5xu")

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        return self._run(x, until_head=False)[1]


class DualRTDETRModel(_DualStream, RTDETRDetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=3, nc=nc, verbose=verbose)
        self._build_dual("rtdetr-x")

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None):
        y, _ = self._run(x, until_head=True)
        head = self.model[-1]
        return head([y[j] for j in head.f], batch)


def trainer_cls(kind):
    from ultralytics.utils import RANK
    if kind == "yolov5xu":
        from ultralytics.models.yolo.detect import DetectionTrainer as Base
        Model = DualYOLOv5Model
    else:
        from ultralytics.models.rtdetr.train import RTDETRTrainer as Base
        Model = DualRTDETRModel

    class DualTrainer(Base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = Model(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
            if hasattr(self, "set_model_names_for_load"):
                model = self.set_model_names_for_load(model)
            if weights:
                model.load(weights)
            model.init_nir_from_rgb()
            return model

    return DualTrainer
