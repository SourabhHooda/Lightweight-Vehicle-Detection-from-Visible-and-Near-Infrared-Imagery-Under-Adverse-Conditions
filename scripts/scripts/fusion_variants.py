#!/usr/bin/env python3
"""
Comparison and control designs for the YOLO26 + NIR-branch detector (review response).

All three reuse the ACM model's NIR branch and fusion points (P3, P4, P5), so
they differ from ACM only in the fusion block or in the branch input:

  -cft     CFT-style fusion (Fang et al., arXiv:2111.00273): RGB and NIR features
           are average-pooled to 8x8 tokens each, one pre-norm transformer layer
           attends jointly over the 128 tokens (intra- and inter-modality), and the
           two token maps are upsampled and added to the RGB features:
               R' = R + gamma * Up(T_R + T_N)
  -acmia   illumination-gated ACM, after Guan et al. (Inf. Fusion 2019): a small
           CNN on a 64x64 copy of the RGB frame predicts one gate w in (0, 1) per
           image, learned end to end without illumination labels:
               R' = R + gamma * w * (t * R + u * N)
  -acmlum  capacity control: the ACM model with the branch fed the luminance of
           the RGB frame instead of NIR (same parameters and FLOPs, no NIR)

gamma is initialised to 0 in every variant, as in ACM.
Input: 4-channel R, G, B, NIR images (.cache/scene_split/rgbn).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from acm_fusion import ACM, FUSE_LAYERS, ACMDetectionModel


class CFT(nn.Module):
    def __init__(self, c, heads=4, pool=8, mlp=2):
        super().__init__()
        self.pool = pool
        self.pos = nn.Parameter(torch.zeros(1, 2 * pool * pool, c))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.ln1, self.ln2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(c, mlp * c), nn.GELU(), nn.Linear(mlp * c, c))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, rgb, nir):
        B, C, H, W = rgb.shape
        p = self.pool
        tok = torch.cat([F.adaptive_avg_pool2d(z, p).flatten(2).transpose(1, 2) for z in (rgb, nir)], 1) + self.pos
        h = self.ln1(tok)
        tok = tok + self.attn(h, h, h, need_weights=False)[0]
        tok = tok + self.mlp(self.ln2(tok))
        t = (tok[:, : p * p] + tok[:, p * p:]).transpose(1, 2).reshape(B, C, p, p)
        return rgb + self.gamma * F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)


class GatedACM(ACM):
    def forward(self, rgb, nir, w):
        return rgb + self.gamma * w * (self.topdown(nir) * rgb + self.bottomup(rgb) * nir)


class IlluminationGate(nn.Module):
    """Per-image gate from a 64x64 copy of the RGB frame (inputs are in [0, 1])."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(inplace=True),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))

    def forward(self, rgb):
        x = F.interpolate(rgb, size=(64, 64), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.net(x)).view(-1, 1, 1, 1)


class VariantDetectionModel(ACMDetectionModel):
    variant = "acm"

    def __init__(self, cfg, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        chs =[a.topdown[1].in_channels for a in self.acm]
        if self.variant == "cft":
            self.acm = nn.ModuleList(CFT(c) for c in chs)
        elif self.variant == "acmia":
            self.acm = nn.ModuleList(GatedACM(c) for c in chs)
            self.gate = IlluminationGate()
        self.last_gate = None

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if x.shape[1] != 4:
            return super()._predict_once(x, profile, visualize, embed)
        rgb = x[:, :3]
        aux = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]) if self.variant == "acmlum" else x[:, 3:4]
        feats = self.nir_branch(aux)
        w = self.gate(rgb) if self.variant == "acmia" else None
        self.last_gate = None if w is None else w.detach().flatten()
        x, y = rgb, []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in FUSE_LAYERS:
                k = FUSE_LAYERS.index(m.i)
                x = self.acm[k](x, feats[k], w) if w is not None else self.acm[k](x, feats[k])
            y.append(x if m.i in self.save else None)
        return x


class CFTDetectionModel(VariantDetectionModel):
    variant = "cft"


class ACMIADetectionModel(VariantDetectionModel):
    variant = "acmia"


class ACMLumDetectionModel(VariantDetectionModel):
    variant = "acmlum"


MODELS = {"cft": CFTDetectionModel, "acmia": ACMIADetectionModel, "acmlum": ACMLumDetectionModel}


def variant_trainer_cls(variant):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import RANK

    class VariantTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = self.set_model_names_for_load(
                MODELS[variant](cfg, nc=self.data["nc"], verbose=verbose and RANK == -1))
            if weights:
                model.load(weights)
            return model

    return VariantTrainer
