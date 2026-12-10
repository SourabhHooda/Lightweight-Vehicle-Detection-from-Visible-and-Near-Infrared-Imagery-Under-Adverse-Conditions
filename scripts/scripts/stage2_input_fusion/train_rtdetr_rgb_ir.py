#!/usr/bin/env python3
"""
Stage 2 input-level (early) fusion: RT-DETR on RGB+NIR concatenated as a
single 4-channel input.

Unlike the old version of this script (which trained separate 3-channel RGB
and IR models one after another), this trains one model whose first conv
layer accepts 4 channels: RGB (3) dstacked with grayscale NIR (1).

This does NOT port stage1_separate/train_rtdetr.py's `FusionRTDETRDataset`
(which fuses RGB+NIR on the fly via `f.replace("/images/", "/ir/")`) -
that path substitution is a no-op on this project's actual dataset layout
(`dataset/rgb/<split>/<cond>/image/<scene>/frame.png`, singular "image", no
"ir" subfolder), so it would have silently loaded the RGB image twice
instead of RGB+NIR, and separately, Ultralytics' own label-path resolution
(`/images/` -> `/labels/`) does not match this project's `image`/`labels`
(singular) sibling-folder convention either, so the raw dataset can't be
pointed at directly for Ultralytics-based training at all (confirmed by
reproducing both failures directly, not assumed).

Instead this reuses the exact recipe already validated for YOLOv5xu fusion
(`train_yolov5xu_rgb_ir.py`): the pre-built 4-channel fusion cache at
`.cache/yolov5xu_fusion/{train,val}/{images,labels}/...` (real fused BGR+NIR
PNGs, Ultralytics-compatible plural images/labels layout, `channels: 4` in
its dataset yaml) plus the `cv2_flag` monkeypatch that stops Ultralytics'
BaseDataset from truncating the 4th channel on read. Confirmed empirically
that plain (unmodified) RTDETRTrainer already natively builds a 4-channel
first conv and transplants pretrained RGB weights into it once
`channels: 4` is set in the data dict - the custom first-conv-patching code
in the stage1 script is unnecessary for this ultralytics version (8.4.93).

Example:
python train_rtdetr_rgb_ir.py --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.base import BaseDataset
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.utils.ops import xywh2xyxy

import gpu_utils


def patch_multispectral_loading():
    """Ultralytics' BaseDataset forces cv2.IMREAD_COLOR for channels > 1
    (only channels==1 gets IMREAD_GRAYSCALE), which silently drops a 4th
    channel on read. Same fix already validated for YOLOv5xu fusion."""
    orig_init = BaseDataset.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if self.channels == 4:
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    BaseDataset.__init__ = patched_init


# ---------------------------------------------------------------------------
# Periodic "what it's learning" sample-prediction visualizer.
#
# Ultralytics' own automatic val_batch*_pred.jpg plotting is gated off for
# most of training when early stopping is disabled (patience=0 -> infinite
# patience -> possible_stop never becomes True, and the built-in validator
# only plots on the final epoch or near an early-stop trigger - confirmed by
# reading ultralytics/engine/validator.py). So a custom periodic sampler is
# used instead, reusing RT-DETR's documented postprocess contract (box
# format [cx,cy,w,h,score,class] normalized to imgsz) rather than
# re-deriving it, and drawing directly on the RGB portion of the already
# fused 4-channel cache images (no separate rgb/nir pairing needed).
# ---------------------------------------------------------------------------

def _pick_sample_images(fusion_val_dir, n=6):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    files = sorted(p for p in Path(fusion_val_dir).rglob("*") if p.suffix.lower() in exts)
    if not files:
        return []
    step = max(1, len(files) // n)
    return files[::step][:n]


def _postprocess_rtdetr(preds, imgsz, conf_thres):
    """Same decode as RTDETRValidator.postprocess: preds is (B, num_queries, 6)
    = [cx, cy, w, h, score, class], normalized to imgsz."""
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    bboxes, scores, labels = preds.split((4, 1, 1), dim=-1)
    bboxes = xywh2xyxy(bboxes) * imgsz
    scores, labels = scores.squeeze(-1), labels.squeeze(-1)
    out = []
    for bbox, score, label in zip(bboxes, scores, labels):
        mask = score > conf_thres
        out.append((bbox[mask].cpu().numpy(), score[mask].cpu().numpy(), label[mask].cpu().numpy()))
    return out


def save_sample_predictions(trainer, sample_paths, names, out_dir, conf_thres=0.3):
    if not sample_paths:
        return
    model = trainer.ema.ema if getattr(trainer, "ema", None) is not None and trainer.ema.ema is not None else trainer.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    epoch = trainer.epoch + 1
    epoch_dir = Path(out_dir) / "samples" / f"epoch_{epoch:03d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    imgsz = int(trainer.args.imgsz)

    try:
        with torch.no_grad():
            for p in sample_paths:
                fused = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if fused is None or fused.shape[-1] != 4:
                    continue
                h0, w0 = fused.shape[:2]
                resized = cv2.resize(fused, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
                tensor = torch.from_numpy(resized).permute(2, 0, 1).contiguous().float().unsqueeze(0).to(device) / 255.0

                preds = model(tensor)
                boxes, scores, labels = _postprocess_rtdetr(preds, imgsz, conf_thres)[0]

                sx, sy = w0 / imgsz, h0 / imgsz
                vis = fused[:, :, :3].copy()  # BGR portion for display
                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = box
                    x1, x2 = x1 * sx, x2 * sx
                    y1, y2 = y1 * sy, y2 * sy
                    cls_id = int(label)
                    cls_name = names.get(cls_id, str(cls_id))
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(
                        vis, f"{cls_name} {score:.2f}", (int(x1), max(int(y1) - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
                    )
                cv2.imwrite(str(epoch_dir / f"{Path(p).stem}.jpg"), vis)
        print(f"[samples] Saved {len(sample_paths)} prediction snapshots to {epoch_dir}")
    finally:
        model.train(was_training)


def make_sample_callback(sample_paths, names, out_dir, every=10):
    def _cb(trainer):
        epoch = trainer.epoch + 1
        if epoch % every != 0 and epoch != trainer.epochs:
            return
        try:
            save_sample_predictions(trainer, sample_paths, names, out_dir)
        except Exception as e:
            print(f"[samples] WARNING: sample visualization failed at epoch {epoch}: {e}")
    return _cb


def safe_copy(src, dst):
    import shutil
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/home/faculty1/Sourabh/vehicle/.cache/yolov5xu_fusion/dataset.yaml")
    parser.add_argument("--model", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/scripts/stage1_separate/rtdetr-x.pt", help="RT-DETR pretrained weights or model yaml")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16, help="16 fits A5000/RTX5000 32GB at 640px")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early-stop patience (0 disables early stopping for fixed-epoch benchmarking)",
    )

    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable fully deterministic ops (may be slower and can emit PyTorch warnings).",
    )

    parser.add_argument("--sample-every", type=int, default=10, help="save prediction snapshots every N epochs (plus the final epoch)")
    parser.add_argument("--num-samples", type=int, default=6, help="number of fixed val images to snapshot each time")
    parser.add_argument("--sample-conf", type=float, default=0.3)

    parser.add_argument("--project", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage2")
    parser.add_argument("--name", type=str, default="rtdetr_fusion")
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--restore-best-at-end", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available - this project trains GPU-only.")
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)
    gpu_utils.setup_gpu(device)

    patch_multispectral_loading()

    overrides = {
        "model": args.model,
        "data": args.data,
        "epochs": int(args.epochs),
        "imgsz": int(args.img_size),
        "batch": int(args.batch_size),
        "device": args.device,
        "workers": int(args.workers),
        "project": args.project,
        "name": args.name,
        "exist_ok": bool(args.exist_ok),
        "save": True,
        "patience": int(args.patience),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "cache": bool(args.cache),
        "amp": bool(args.amp),
        "plots": bool(args.plots),
        "optimizer": args.optimizer,
        "lr0": float(args.lr0),
        "momentum": float(args.momentum),
        "weight_decay": float(args.weight_decay),
    }

    print("=== RT-DETR early (input-level) fusion: RGB+NIR, 4-channel ===")
    print(f"Data yaml: {args.data}")
    print(f"Model: {args.model}")

    trainer = RTDETRTrainer(overrides=overrides)

    fusion_root = Path(trainer.data.get("path", "/home/faculty1/Sourabh/vehicle/.cache/yolov5xu_fusion"))
    names = trainer.data.get("names", {})
    sample_paths = _pick_sample_images(fusion_root / "val" / "images", n=args.num_samples)
    print(f"Sample snapshot images ({len(sample_paths)}): {[p.name for p in sample_paths]}")
    output_dir = Path(args.project) / args.name
    trainer.add_callback(
        "on_fit_epoch_end",
        make_sample_callback(sample_paths, names, output_dir, every=args.sample_every),
    )

    trainer.train()

    conv = None
    for _, m in trainer.model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            conv = m
            break
    print(f"Model: {conv.in_channels}-channel RT-DETR, first-conv weight shape {tuple(conv.weight.shape)}")

    best_ckpt = Path(trainer.best)
    last_ckpt = Path(trainer.last)
    print(f"Run directory: {trainer.save_dir}")
    print(f"Best checkpoint (run): {best_ckpt}")
    print(f"Last checkpoint (run): {last_ckpt}")

    if args.restore_best_at_end and best_ckpt.exists():
        safe_copy(best_ckpt, last_ckpt)
        print("Restored best checkpoint into run last checkpoint.")

    global_best = output_dir / "rtdetr_fusion_best.pt"
    global_last = output_dir / "rtdetr_fusion_last.pt"
    copied_best = safe_copy(best_ckpt, global_best)
    copied_last = safe_copy(last_ckpt, global_last)
    if copied_best:
        print(f"Best checkpoint (global): {global_best}")
    if copied_last:
        print(f"Last checkpoint (global): {global_last}")

    print("Training completed.")


if __name__ == "__main__":
    main()
