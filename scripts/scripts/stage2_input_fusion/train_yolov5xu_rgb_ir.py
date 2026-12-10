#!/usr/bin/env python3
"""
Train YOLOv5xu with true input-level (early) fusion of RGB+NIR.

Builds a 4-channel (RGB + NIR-grayscale) image cache by pairing
dataset/rgb/<split>/... with dataset/nir/<split>/... on relative path,
then trains a single fused YOLOv5xu model whose first conv is widened
from 3 to 4 input channels via Ultralytics' native multispectral
training path (`channels: 4` in the data YAML). Pretrained RGB weights
are transferred into the first 3 input channels of the widened conv;
the 4th (NIR) channel starts randomly initialized.

Example:
python train_yolov5xu_rgb_ir.py --device 0
"""

import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import argparse
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import gpu_utils

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_NAMES = [
    "autorickshaw", "bicycle", "bus", "car", "caravan",
    "motorcycle", "trailer", "truck", "vehicle_fallback",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patch_multispectral_loading():
    """Ultralytics' BaseDataset forces cv2.IMREAD_COLOR for channels > 1
    (only channels==1 gets IMREAD_GRAYSCALE), which silently drops a 4th
    channel on read. Everything downstream (letterbox padding, mosaic
    canvas sizing, HSV/BGR-flip augment self-skipping on non-3-channel
    images) is already channel-count-aware in this ultralytics version --
    confirmed via `channels: 4` proof-of-concept training run -- so only
    the on-disk read flag needs fixing.
    """
    from ultralytics.data.base import BaseDataset

    orig_init = BaseDataset.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if self.channels == 4:
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    BaseDataset.__init__ = patched_init


def fuse_one(rgb_path_str, nir_path_str, out_img_str, out_label_str, rgb_label_str):
    out_img = Path(out_img_str)
    out_label = Path(out_label_str)
    if out_img.exists() and (out_label.exists() or out_label.is_symlink()):
        return None

    rgb = cv2.imread(rgb_path_str, cv2.IMREAD_COLOR)
    if rgb is None:
        return f"unreadable rgb: {rgb_path_str}"
    nir = cv2.imread(nir_path_str, cv2.IMREAD_UNCHANGED)
    if nir is None:
        return f"unreadable nir: {nir_path_str}"
    if nir.ndim == 3:
        nir = cv2.cvtColor(nir[:, :, :3], cv2.COLOR_BGR2GRAY)
    if nir.shape[:2] != rgb.shape[:2]:
        nir = cv2.resize(nir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    fused = np.dstack([rgb, nir])  # BGR + NIR -> 4 channels
    out_img.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_img), fused):
        return f"failed to write: {out_img}"

    out_label.parent.mkdir(parents=True, exist_ok=True)
    if out_label.exists() or out_label.is_symlink():
        out_label.unlink()
    rgb_label = Path(rgb_label_str)
    if rgb_label.exists():
        try:
            out_label.symlink_to(rgb_label)
        except OSError:
            shutil.copy2(rgb_label, out_label)
    else:
        out_label.write_text("")
    return None


def build_fusion_cache(dataset_root, cache_root, workers):
    dataset_root = Path(dataset_root)
    cache_root = Path(cache_root)
    rgb_root = dataset_root / "rgb"
    nir_root = dataset_root / "nir"

    jobs = []
    for out_split, src_split in {"train": "train", "val": "test"}.items():
        rgb_base = rgb_root / src_split
        nir_base = nir_root / src_split
        rgb_images = sorted(
            p for p in rgb_base.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "image" in p.parts
        )
        for rgb_path in rgb_images:
            rel = rgb_path.relative_to(rgb_base)
            nir_path = nir_base / rel
            if not nir_path.exists():
                continue
            rel_parts = list(rel.parts)
            rel_parts[rel_parts.index("image")] = "labels"
            rgb_label = (rgb_base / Path(*rel_parts)).with_suffix(".txt")
            out_img = cache_root / out_split / "images" / rel
            out_label = (cache_root / out_split / "labels" / rel).with_suffix(".txt")
            jobs.append((str(rgb_path), str(nir_path), str(out_img), str(out_label), str(rgb_label)))

    todo = [j for j in jobs if not Path(j[2]).exists()]
    print(f"Fusion cache: {len(jobs)} RGB+NIR pairs total, {len(todo)} need building -> {cache_root}")
    if todo:
        errors = []
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fuse_one, *j) for j in todo]
            for fut in as_completed(futs):
                err = fut.result()
                if err:
                    errors.append(err)
                done += 1
                if done % 500 == 0 or done == len(todo):
                    print(f"  fused {done}/{len(todo)}")
        if errors:
            print(f"  {len(errors)} errors while building fusion cache (showing up to 5): {errors[:5]}")
    return cache_root


def write_fusion_yaml(cache_root, names):
    payload = {
        "path": str(cache_root),
        "train": "train/images",
        "val": "val/images",
        "channels": 4,
        "nc": len(names),
        "names": list(names),
    }
    yaml_path = Path(cache_root) / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return yaml_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="/home/faculty1/Sourabh/vehicle/dataset",
                         help="Root containing rgb/ and nir/ modality subfolders")
    parser.add_argument("--fusion-cache", type=str,
                         default="/home/faculty1/Sourabh/vehicle/.cache/yolov5xu_fusion",
                         help="Where the pre-built 4-channel RGB+NIR image cache lives")
    parser.add_argument("--fusion-build-workers", type=int, default=16,
                         help="Parallel workers for the one-time fusion cache build")
    parser.add_argument("--weights", type=str,
                         default="/home/faculty1/Sourabh/vehicle/scripts/scripts/stage1_separate/yolov5xu.pt")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--names", type=str, nargs="+", default=DEFAULT_NAMES)
    parser.add_argument("--project", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage2")
    parser.add_argument("--name", type=str, default="yoloFusion_rgb")
    parser.add_argument("--exist-ok", action="store_true", default=True)
    parser.add_argument("--output-root", type=str, default="/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage2")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    patch_multispectral_loading()

    _dev = args.device
    if _dev and str(_dev).isdigit():
        _dev = f"cuda:{_dev}"
    _torch_device = torch.device(_dev if _dev else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    gpu_utils.setup_gpu(_torch_device)

    cache_root = build_fusion_cache(args.dataset_root, args.fusion_cache, workers=args.fusion_build_workers)
    data_yaml = write_fusion_yaml(cache_root, args.names)
    print(f"Fusion dataset YAML: {data_yaml}")

    model = YOLO(args.weights)

    # Workaround: Ultralytics 8.4.x initialises best_fitness=None for YOLOv5u
    # models which makes the internal `fitness > best_fitness` comparison raise
    # TypeError, so best.pt is never updated past epoch -1. Patch it to 0.0
    # before training so the comparison works on the very first epoch.
    def _patch_best_fitness(trainer):
        if getattr(trainer, "best_fitness", None) is None:
            trainer.best_fitness = 0.0

    model.add_callback("on_train_start", _patch_best_fitness)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.img_size,
        "batch": args.batch_size,
        "workers": args.workers,
        "optimizer": args.optimizer,
        "lr0": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "pretrained": args.pretrained,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    run_best = save_dir / "weights" / "best.pt"
    run_last = save_dir / "weights" / "last.pt"

    for label, pt in [("best", run_best), ("last", run_last)]:
        if pt.exists():
            try:
                ck = torch.load(pt, map_location="cpu", weights_only=False)
                ep = ck.get("epoch", "?")
                fit = ck.get("best_fitness", "?")
                print(f"{label}.pt -> epoch={ep}  best_fitness={fit}")
                if ep == -1:
                    print(f"WARNING: {label}.pt has epoch=-1; checkpoint was not updated during training!")
            except Exception as e:
                print(f"Could not inspect {label}.pt: {e}")

    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    out_best = out_root / "yolov5xu_fusion_rgb_best.pt"
    out_last = out_root / "yolov5xu_fusion_rgb_last.pt"

    if run_best.exists():
        shutil.copy2(run_best, out_best)
        print(f"Best checkpoint copied to: {out_best}")
    else:
        print(f"Warning: best checkpoint not found at {run_best}")

    if run_last.exists():
        shutil.copy2(run_last, out_last)
        print(f"Last checkpoint copied to: {out_last}")
    else:
        print(f"Warning: last checkpoint not found at {run_last}")

    print("Fusion training completed.")


if __name__ == "__main__":
    main()
