#!/usr/bin/env python3
"""
Train YOLOv5xu on one vehicle modality (RGB or NIR).

This entrypoint matches the Stage 1 README command:

python3 scripts/stage1_separate/train_yolov5xu.py \
  --modality rgb --epochs 150 --batch-size 16 --device 0 --workers 8 \
  --output-root checkpoints/separate

The dataset in this project is stored as:
  dataset/{rgb,nir}/{train,test}/{condition}/image/{scene}/*.png
  dataset/rgb/{train,test}/{condition}/labels/{scene}/*.txt

Ultralytics expects paired images/labels directories, so this script creates a
temporary symlink view with the standard YOLO layout and trains against that.
"""

import argparse
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml


FILE = Path(__file__).resolve()
PIPELINE_ROOT = FILE.parents[2]  # /.../vehicle/scripts
WORKSPACE_ROOT = PIPELINE_ROOT.parent
DATASET_ROOT = WORKSPACE_ROOT / "dataset"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_NAMES = [
    "autorickshaw",
    "bicycle",
    "bus",
    "car",
    "caravan",
    "motorcycle",
    "trailer",
    "truck",
    "vehicle_fallback",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def parse_names(names_raw):
    if isinstance(names_raw, dict):
        pairs = sorted((int(k), str(v)) for k, v in names_raw.items())
        return [name for _, name in pairs]
    if isinstance(names_raw, list):
        return [str(v) for v in names_raw]
    if names_raw is None:
        return DEFAULT_NAMES
    raise ValueError("Unsupported `names` format in data YAML. Expected list or dict.")


def resolve_path(root, value):
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def load_data_yaml(data_yaml):
    data_yaml = Path(data_yaml).resolve()
    with data_yaml.open("r") as f:
        cfg = yaml.safe_load(f) or {}

    root = Path(cfg.get("path", data_yaml.parent)).resolve()
    names = parse_names(cfg.get("names"))
    train_rel = cfg.get("train", "rgb/train")
    val_rel = cfg.get("val", cfg.get("test", "rgb/test"))
    train_path = resolve_path(root, train_rel)
    val_path = resolve_path(root, val_rel)
    return {
        "root": root,
        "names": names,
        "nc": int(cfg.get("nc", len(names))),
        "train_path": train_path,
        "val_path": val_path,
    }


def infer_split(path, fallback):
    parts = set(Path(path).parts)
    if "train" in parts:
        return "train"
    if "val" in parts:
        return "val"
    if "test" in parts:
        return "test"
    return fallback


def modality_base(dataset_root, modality, split):
    split = "test" if split == "val" and not (dataset_root / modality / "val").exists() else split
    base = dataset_root / modality / split
    if not base.is_dir():
        raise RuntimeError(f"Dataset split directory not found: {base}")
    return base


def label_for_image(rgb_split_base, image_path, modality_split_base):
    rel = image_path.relative_to(modality_split_base)
    rel_parts = list(rel.parts)
    if "image" not in rel_parts:
        raise RuntimeError(f"Expected `image` in dataset path: {image_path}")
    rel_parts[rel_parts.index("image")] = "labels"
    return (rgb_split_base / Path(*rel_parts)).with_suffix(".txt")


def safe_symlink(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_label_stats(label_path, nc):
    counts = np.zeros(nc, dtype=np.int64)
    if not label_path.exists():
        return False, False, counts
    if label_path.stat().st_size == 0:
        return True, True, counts

    with label_path.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
            except ValueError:
                continue
            if 0 <= cls < nc:
                counts[cls] += 1
    return True, False, counts


def build_yolo_split_view(source_base, label_base, out_split_dir, nc):
    images_out = out_split_dir / "images"
    labels_out = out_split_dir / "labels"
    image_files = sorted(
        p for p in source_base.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "image" in p.parts
    )
    if not image_files:
        raise RuntimeError(f"No images found under: {source_base}")

    missing_labels = 0
    empty_labels = 0
    class_counts = np.zeros(nc, dtype=np.int64)

    for image_path in image_files:
        rel = image_path.relative_to(source_base)
        rel_parts = list(rel.parts)
        image_idx = rel_parts.index("image")
        image_rel = Path(rel_parts[0], *rel_parts[image_idx + 1:])
        image_dst = images_out / image_rel
        safe_symlink(image_path, image_dst)

        label_path = label_for_image(label_base, image_path, source_base)
        label_dst = labels_out / image_rel.with_suffix(".txt")
        exists, empty, counts = read_label_stats(label_path, nc)
        if not exists:
            missing_labels += 1
            label_dst.parent.mkdir(parents=True, exist_ok=True)
            label_dst.write_text("")
        else:
            safe_symlink(label_path, label_dst)
            if empty:
                empty_labels += 1
            class_counts += counts

    return {
        "images": len(image_files),
        "missing_labels": int(missing_labels),
        "empty_labels": int(empty_labels),
        "class_counts": class_counts,
        "images_dir": images_out,
    }


def build_yolo_dataset_view(data, modality, temp_root):
    dataset_root = data["root"]
    train_split = infer_split(data["train_path"], "train")
    val_split = infer_split(data["val_path"], "test")

    train_base = modality_base(dataset_root, modality, train_split)
    val_base = modality_base(dataset_root, modality, val_split)
    train_label_base = modality_base(dataset_root, "rgb", train_split)
    val_label_base = modality_base(dataset_root, "rgb", val_split)

    view_root = Path(temp_root) / f"yolo_{modality}"
    train_stats = build_yolo_split_view(train_base, train_label_base, view_root / "train", data["nc"])
    val_stats = build_yolo_split_view(val_base, val_label_base, view_root / "val", data["nc"])

    yolo_yaml = view_root / "data.yaml"
    payload = {
        "path": str(view_root),
        "train": "train/images",
        "val": "val/images",
        "test": "val/images",
        "nc": data["nc"],
        "names": data["names"],
    }
    with yolo_yaml.open("w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    return yolo_yaml, train_stats, val_stats


def format_counts(names, counts):
    return ", ".join(f"{names[i]}={int(counts[i])}" for i in range(min(len(names), len(counts))))


def resolve_output_path(path):
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def train_one_modality(args, modality):
    from ultralytics import YOLO
    import torch

    set_seed(args.seed)
    data = load_data_yaml(args.data)
    output_root = resolve_output_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.name and args.modality == "both":
        run_name = f"{args.name}_{modality}"
    else:
        run_name = args.name if args.name else f"yolov5xu_{modality}"

    with tempfile.TemporaryDirectory(prefix=f"vehicle_yolo_{modality}_") as temp_dir:
        yolo_yaml, train_stats, val_stats = build_yolo_dataset_view(data, modality, temp_dir)

        print(f"\n=== Training YOLOv5xu modality: {modality.upper()} ===")
        print(f"Data YAML: {args.data}")
        print(f"Temporary YOLO YAML: {yolo_yaml}")
        print(f"Train images: {train_stats['images']} | missing labels: {train_stats['missing_labels']} | empty labels: {train_stats['empty_labels']}")
        print(f"Val images:   {val_stats['images']} | missing labels: {val_stats['missing_labels']} | empty labels: {val_stats['empty_labels']}")
        print(f"Train class counts: {format_counts(data['names'], train_stats['class_counts'])}")

        model = YOLO(args.weights)

        # Some Ultralytics versions initialize YOLOv5u best_fitness as None.
        def patch_best_fitness(trainer):
            if getattr(trainer, "best_fitness", None) is None:
                trainer.best_fitness = 0.0

        model.add_callback("on_train_start", patch_best_fitness)

        train_kwargs = {
            "data": str(yolo_yaml),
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
            "project": str(output_root),
            "name": run_name,
            "exist_ok": args.exist_ok,
        }
        if args.device:
            train_kwargs["device"] = args.device

        if torch.cuda.is_available() and args.device not in ("", "cpu"):
            print(f"CUDA device(s): {args.device}")

        results = model.train(**train_kwargs)
        save_dir = Path(results.save_dir)
        run_best = save_dir / "weights" / "best.pt"
        run_last = save_dir / "weights" / "last.pt"

        out_best = output_root / f"yolov5xu_{modality}_best.pt"
        out_last = output_root / f"yolov5xu_{modality}_last.pt"
        if run_best.exists():
            shutil.copy2(run_best, out_best)
            print(f"Copied best checkpoint to: {out_best}")
        else:
            raise RuntimeError(f"Ultralytics did not produce best checkpoint: {run_best}")
        if run_last.exists():
            shutil.copy2(run_last, out_last)
            print(f"Copied last checkpoint to: {out_last}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=("rgb", "nir", "both"), default="nir")
    parser.add_argument("--data", type=str, default=str(PIPELINE_ROOT / "data.yaml"))
    parser.add_argument("--weights", type=str, default="yolov5xu.pt")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--device", default="0", help="cuda device index, comma list, or 'cpu'")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=str, default=str(PIPELINE_ROOT / "checkpoints" / "separate"))
    parser.add_argument("--name", type=str, default="yolo5xu_nir")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    modalities = ("rgb", "nir") if args.modality == "both" else (args.modality,)
    for modality in modalities:
        train_one_modality(args, modality)


if __name__ == "__main__":
    main()
