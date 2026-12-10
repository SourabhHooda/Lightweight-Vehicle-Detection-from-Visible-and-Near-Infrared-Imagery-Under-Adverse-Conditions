#!/usr/bin/env python3
"""
Train RT-DETR on the same RGB+IR (4-channel) fusion dataset.

Example:
python train_rtdetr.py \
  --data /home/deepak/camo/fused.yaml \
  --model rtdetr-l.pt \
  --epochs 50 --batch-size 8 --img-size 640 --device 0
"""

import argparse
import re
import shutil
from copy import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset, RTDETRValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import colorstr


class FusionRTDETRDataset(RTDETRDataset):
    """RT-DETR dataset that fuses RGB image + matched IR frame into a 4-channel tensor."""

    def __init__(self, *args, modality="fusion", **kwargs):
        super().__init__(*args, **kwargs)
        self.modality = modality
        self.channels = 4 if modality == "fusion" else 3

    def load_image(self, i, rect_mode=False):
        """
        Load image at dataset index i.
        In "fusion" modality, RGB + matched IR frame are fused into a 4-channel tensor before
        Ultralytics transforms so geometric augments stay consistent across RGB, IR, and labels.
        In "rgb" modality, only the plain 3-channel RGB image is loaded.
        """
        im = self.ims[i]
        f = self.im_files[i]
        if im is None:
            rgb = cv2.imread(f, cv2.IMREAD_COLOR)  # BGR
            if rgb is None:
                raise FileNotFoundError(f"RGB image not found: {f}")

            if self.modality == "fusion":
                ir_path = str(f).replace("/images/", "/ir/")
                ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
                if ir is None:
                    raise FileNotFoundError(f"IR image not found: {ir_path}")
                if ir.shape[:2] != rgb.shape[:2]:
                    ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                im = np.dstack([rgb, ir])  # HWC, BGR+IR, uint8
            else:
                im = rgb  # HWC, BGR, uint8

            h0, w0 = im.shape[:2]

            if rect_mode:
                r = self.imgsz / max(h0, w0)
                if r != 1:
                    w = min(int(np.ceil(w0 * r)), self.imgsz)
                    h = min(int(np.ceil(h0 * r)), self.imgsz)
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]

        return self.ims[i], self.im_hw0[i], self.im_hw[i]


def _set_module_by_name(root_module, module_name, new_module):
    parts = module_name.split(".")
    parent = root_module
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_module
    else:
        setattr(parent, last, new_module)


def patch_first_conv_to_4ch(model):
    """Patch model's first conv to 4 channels. Returns (layer_name, patched_bool)."""
    first_name, first_conv = None, None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            first_name, first_conv = name, module
            break

    if first_conv is None:
        raise RuntimeError("No Conv2d layer found in RT-DETR model.")
    if first_conv.in_channels == 4:
        return first_name, False
    if first_conv.in_channels != 3:
        raise RuntimeError(
            f"Expected first conv with 3 channels, got {first_conv.in_channels} at '{first_name}'"
        )

    new_conv = nn.Conv2d(
        4,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        dilation=first_conv.dilation,
        groups=first_conv.groups,
        bias=first_conv.bias is not None,
        padding_mode=first_conv.padding_mode,
    ).to(first_conv.weight.device).to(first_conv.weight.dtype)

    with torch.no_grad():
        new_conv.weight[:, :3] = first_conv.weight.clone()
        new_conv.weight[:, 3:4] = first_conv.weight.mean(dim=1, keepdim=True)
        if first_conv.bias is not None:
            new_conv.bias.copy_(first_conv.bias)

    _set_module_by_name(model, first_name, new_conv)
    return first_name, True


def infer_rtdetr_scale(model_name):
    """Infer RT-DETR scale token from model file/name, e.g. rtdetr-l.pt -> 'l'."""
    stem = Path(str(model_name)).stem.lower()
    match = re.search(r"rtdetr[-_]?([nslmx])", stem)
    return match.group(1) if match else None


def transfer_first_conv_from_weights(model, weights, first_conv_name):
    """
    Copy pretrained first-conv weights into fusion first conv.
    Supports 3->4 channel transfer by mean-initializing the extra channel.
    """
    if weights is None:
        return False

    src_model = weights.get("model") if isinstance(weights, dict) else weights
    if src_model is None or not hasattr(src_model, "state_dict"):
        return False

    dst_conv = dict(model.named_modules()).get(first_conv_name, None)
    if not isinstance(dst_conv, nn.Conv2d):
        return False

    src_state = src_model.float().state_dict()
    w_key = f"{first_conv_name}.weight"
    b_key = f"{first_conv_name}.bias"
    if w_key not in src_state:
        return False

    src_w = src_state[w_key]
    dst_w = dst_conv.weight
    if src_w.ndim != 4 or src_w.shape[0] != dst_w.shape[0] or src_w.shape[2:] != dst_w.shape[2:]:
        return False

    with torch.no_grad():
        src_w = src_w.to(device=dst_w.device, dtype=dst_w.dtype)
        c = min(dst_w.shape[1], src_w.shape[1])
        dst_w[:, :c] = src_w[:, :c]
        if dst_w.shape[1] > src_w.shape[1]:
            extra = src_w.mean(dim=1, keepdim=True)
            dst_w[:, src_w.shape[1] :] = extra.repeat(1, dst_w.shape[1] - src_w.shape[1], 1, 1)

        if dst_conv.bias is not None and b_key in src_state:
            src_b = src_state[b_key]
            if src_b.shape == dst_conv.bias.shape:
                dst_conv.bias.copy_(src_b.to(device=dst_conv.bias.device, dtype=dst_conv.bias.dtype))

    return True


class FusionRTDETRValidator(RTDETRValidator):
    """Validator that uses the 4-channel fusion dataset."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return FusionRTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            prefix=colorstr(f"{mode}: "),
            data=self.data,
            modality=getattr(self, "modality", "fusion"),
        )


class FusionRTDETRTrainer(RTDETRTrainer):
    """RT-DETR trainer that enforces 4-channel RGB+IR input (or plain 3-channel RGB)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.modality = "fusion"
        workers = getattr(self.args, "workers", None)
        self.args.workers = 4 if workers is None else int(workers)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Avoid Ultralytics warning: "no model scale passed. Assuming scale='l'."
        if isinstance(cfg, dict) and not cfg.get("scale"):
            inferred_scale = infer_rtdetr_scale(getattr(self.args, "model", ""))
            if inferred_scale:
                cfg = dict(cfg)
                cfg["scale"] = inferred_scale

        modality = getattr(self, "modality", "fusion")
        if isinstance(self.data, dict):
            self.data["channels"] = 4 if modality == "fusion" else 3

        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if modality == "fusion":
            layer_name, patched = patch_first_conv_to_4ch(model)
            transferred = transfer_first_conv_from_weights(model, weights, layer_name)
            if patched:
                print(f"Patched RT-DETR first conv to 4-channel at '{layer_name}'.")
            else:
                print(f"RT-DETR first conv already 4-channel at '{layer_name}'.")
            if transferred:
                print(f"Loaded pretrained first-conv weights into '{layer_name}' for RGB+IR fusion.")
        return model

    def build_dataset(self, img_path, mode="val", batch=None):
        return FusionRTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            modality=getattr(self, "modality", "fusion"),
        )

    def get_validator(self):
        self.loss_names = "giou_loss", "cls_loss", "l1_loss"
        validator = FusionRTDETRValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )
        validator.modality = getattr(self, "modality", "fusion")
        return validator

    def get_dataloader(self, dataset, batch_size=16, rank=0, mode="train"):
        loader = super().get_dataloader(dataset, batch_size, rank, mode)
        if not getattr(self, "disable_mosaic_family", False):
            return loader

        ds = getattr(loader, "dataset", None)
        if ds is not None:
            transforms = getattr(ds, "transforms", None)
            if transforms is not None and hasattr(transforms, "transforms"):
                blocked = {"Mosaic", "MixUp", "CopyPaste", "CutMix"}
                transforms.transforms = [t for t in transforms.transforms if t.__class__.__name__ not in blocked]
        return loader

    def final_eval(self):
        channels = 4 if getattr(self, "modality", "fusion") == "fusion" else 3
        if isinstance(self.data, dict):
            self.data["channels"] = channels
        if self.validator is not None and hasattr(self.validator, "data") and isinstance(self.validator.data, dict):
            self.validator.data["channels"] = channels

        _orig_warmup = AutoBackend.warmup
        AutoBackend.warmup = lambda self, imgsz=None: None
        try:
            super().final_eval()
        finally:
            AutoBackend.warmup = _orig_warmup


def safe_copy(src, dst):
    src_path = Path(src)
    dst_path = Path(dst)
    if not src_path.exists():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if src_path.resolve() == dst_path.resolve():
            return True
    except FileNotFoundError:
        pass
    shutil.copy2(src_path, dst_path)
    return True


_DEFAULT_DATA_BY_MODALITY = {
    "rgb": "/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo/dataset.yaml",
    "nir": "/home/faculty1/Sourabh/vehicle/.cache/rtdetr_yolo_nir/dataset.yaml",
    "fusion": "/home/faculty1/Sourabh/vehicle/scripts/data_yolo.yaml",
}


def train(args):
    name = args.name or f"rtdetr_{args.modality}"
    data = args.data or _DEFAULT_DATA_BY_MODALITY[args.modality]
    overrides = {
        "model": args.model,
        "data": data,
        "epochs": int(args.epochs),
        "imgsz": int(args.img_size),
        "batch": int(args.batch_size),
        "device": args.device,
        "workers": int(args.workers),
        "project": args.project,
        "name": name,
        "exist_ok": bool(args.exist_ok),
        "save": True,
        "patience": int(args.patience),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "cache": bool(args.cache),
        "amp": bool(args.amp),
    }
    if args.lr0 is not None:
        overrides["lr0"] = float(args.lr0)
    if args.optimizer:
        overrides["optimizer"] = args.optimizer
    if args.momentum is not None:
        overrides["momentum"] = float(args.momentum)
    if args.weight_decay is not None:
        overrides["weight_decay"] = float(args.weight_decay)

    trainer = FusionRTDETRTrainer(overrides=overrides)
    trainer.modality = args.modality
    trainer.disable_mosaic_family = bool(args.disable_mosaic_family)
    trainer.train()

    best_ckpt = Path(trainer.best)
    last_ckpt = Path(trainer.last)
    print(f"Run directory: {trainer.save_dir}")
    print(f"Best checkpoint (run): {best_ckpt}")
    print(f"Last checkpoint (run): {last_ckpt}")

    if args.restore_best_at_end and best_ckpt.exists():
        safe_copy(best_ckpt, last_ckpt)
        print("Restored best checkpoint into run last checkpoint.")

    global_best = args.best_ckpt or f"/home/faculty1/Sourabh/vehicle/runs/rtdetr/rtdetr_{args.modality}_best.pt"
    global_last = args.last_ckpt or f"/home/faculty1/Sourabh/vehicle/runs/rtdetr/rtdetr_{args.modality}_last.pt"
    copied_best = safe_copy(best_ckpt, global_best)
    copied_last = safe_copy(last_ckpt, global_last)
    if copied_best:
        print(f"Best checkpoint (global): {global_best}")
    if copied_last:
        print(f"Last checkpoint (global): {global_last}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset yaml. Defaults per --modality: rgb/nir use the flattened .cache/rtdetr_yolo(_nir) "
        "dataset, fusion uses scripts/data_yolo.yaml.",
    )
    parser.add_argument("--model", type=str, default="rtdetr-x.pt", help="RT-DETR weights or model yaml")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--modality",
        type=str,
        choices=("rgb", "nir", "fusion"),
        default="fusion",
        help="'rgb'/'nir' train on plain 3-channel images; 'fusion' uses 4-channel RGB+IR fusion.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early-stop patience (0 disables early stopping for fixed-epoch benchmarking)",
    )

    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.937,
        help="Momentum/beta1 passed to Ultralytics optimizer config.",
    )
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable fully deterministic ops (may be slower and can emit PyTorch warnings).",
    )
    parser.add_argument(
        "--disable-mosaic-family",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable Mosaic/MixUp/CopyPaste/CutMix transforms for ablations.",
    )

    parser.add_argument(
        "--project", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/separate"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Run name under --project. Defaults to 'rtdetr_<modality>' (e.g. rtdetr_nir).",
    )
    parser.add_argument("--exist-ok", action="store_true")

    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--best-ckpt",
        type=str,
        default=None,
        help="Global best-checkpoint copy target. Defaults to runs/rtdetr/rtdetr_<modality>_best.pt.",
    )
    parser.add_argument(
        "--last-ckpt",
        type=str,
        default=None,
        help="Global last-checkpoint copy target. Defaults to runs/rtdetr/rtdetr_<modality>_last.pt.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
