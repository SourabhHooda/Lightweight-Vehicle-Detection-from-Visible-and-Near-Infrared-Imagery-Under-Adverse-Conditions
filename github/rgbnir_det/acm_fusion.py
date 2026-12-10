#!/usr/bin/env python3
"""
YOLO26 with an ACM cross-modal fusion branch: one lightweight RGB+NIR detector.

The RGB path is the standard YOLO26 backbone, neck, and head (layer names are
unchanged, so COCO weights load exactly as for the RGB-only model). A small NIR
branch downsamples the NIR channel to the backbone's P3/P4/P5 scales, and at
each scale an Asymmetric Contextual Modulation block (Dai et al., WACV 2021;
as used in DNAT-Track) fuses it into the RGB features:

    top-down  : t = sigmoid(FC(ReLU(FC(GAP(N)))))       channel weights from NIR context
    bottom-up : u = sigmoid(BN(PW(ReLU(BN(PW(R))))))    per-pixel weights from RGB detail
    output    : R' = R + gamma * (t * R + u * N)         gamma initialised to 0

so training starts from the RGB model and learns how much NIR to use.
Input: 4-channel images with channels ordered R, G, B, NIR (see scripts/build_rgbn_images.py).
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel

FUSE_LAYERS = (4, 6, 10)  # YOLO26 backbone outputs at strides 8, 16, 32 (P3, P4, P5)


class ACM(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        m = max(c // r, 8)
        self.topdown = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, m, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(m, c, 1), nn.Sigmoid())
        self.bottomup = nn.Sequential(nn.Conv2d(c, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU(inplace=True),
                                      nn.Conv2d(m, c, 1, bias=False), nn.BatchNorm2d(c), nn.Sigmoid())
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, rgb, nir):
        return rgb + self.gamma * (self.topdown(nir) * rgb + self.bottomup(rgb) * nir)


class NIRBranch(nn.Module):
    """Lightweight NIR encoder producing features at strides 8, 16, 32.

    Runs at half the RGB backbone's width and projects to the RGB widths with
    1x1 convolutions, so the whole fusion path adds a small fraction of the
    backbone's compute (the paper reports the exact GFLOPs)."""

    def __init__(self, chs):
        super().__init__()
        c3, c4, c5 = chs
        s = max(c3 // 8, 8)
        h3, h4, h5 = c3 // 2, c4 // 2, c5 // 2
        self.stem = nn.Sequential(Conv(1, s, 3, 2), Conv(s, 2 * s, 3, 2), Conv(2 * s, h3, 3, 2))  # stride 8
        self.d4 = Conv(h3, h4, 3, 2)
        self.d5 = Conv(h4, h5, 3, 2)
        self.p3, self.p4, self.p5 = Conv(h3, c3, 1), Conv(h4, c4, 1), Conv(h5, c5, 1)

    def forward(self, x):
        a = self.stem(x)
        b = self.d4(a)
        c = self.d5(b)
        return self.p3(a), self.p4(b), self.p5(c)


class ACMDetectionModel(DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=3, nc=nc, verbose=verbose)  # RGB path is built for 3 channels
        chs = self._probe_channels()
        self.nir_branch = NIRBranch(chs)
        self.acm = nn.ModuleList(ACM(c) for c in chs)
        self.yaml["channels"] = 4

    def _probe_channels(self):
        out, x, y = [], torch.zeros(1, 3, 64, 64), []
        with torch.no_grad():
            for m in self.model:
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y.append(x)
                if m.i in FUSE_LAYERS:
                    out.append(x.shape[1])
                if m.i == FUSE_LAYERS[-1]:
                    break
        return out

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        nir_feats = None
        if x.shape[1] == 4 and hasattr(self, "nir_branch"):
            nir_feats = self.nir_branch(x[:, 3:4])
            x = x[:, :3]
        elif x.shape[1] == 4:
            x = x[:, :3]
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if nir_feats is not None and m.i in FUSE_LAYERS:
                k = FUSE_LAYERS.index(m.i)
                x = self.acm[k](x, nir_feats[k])
            y.append(x if m.i in self.save else None)
        return x


def acm_trainer_cls():
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import RANK

    class ACMTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = self.set_model_names_for_load(
                ACMDetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1))
            if weights:
                model.load(weights)
            return model

    return ACMTrainer
