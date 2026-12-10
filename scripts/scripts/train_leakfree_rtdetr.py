#!/usr/bin/env python3
"""
Retrain one RT-DETR-L stream of the proposed pipeline on the leakage-free
scene-level split (build_scene_split.py). The recipe is the baseline's
args.yaml verbatim; only data, seed, and output location change.
Checkpoint selection (best.pt) therefore uses the held-out *val* scenes.

Usage:
  python train_leakfree_rtdetr.py --modality rgb --seed 42 --device 0
"""

import argparse
from pathlib import Path

from ultralytics import RTDETR

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / ".cache" / "scene_split"
RUNS = ROOT / "pipeline_output" / "leakfree" / "runs"
PRETRAINED = ROOT / "best_model_eval" / "rtdetr-l.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["rgb", "nir"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    # Ultralytics seeds the data loader with a constant + RANK, so --seed alone does not change
    # data order or augmentation; make both follow the seed (single-GPU training, RANK unused otherwise)
    import ultralytics.data.build as _build
    _build.RANK = args.seed
    model = RTDETR(str(PRETRAINED))
    model.train(
        data=str(SPLIT / args.modality / "dataset.yaml"),
        project=str(RUNS), name=f"seed{args.seed}_{args.modality}", exist_ok=True,
        seed=args.seed, deterministic=True, device=args.device, workers=args.workers,
        # --- baseline recipe (experiments/baseline/config/args_*_stream.yaml) ---
        epochs=70, patience=100, batch=8, imgsz=640, optimizer="auto", lr0=5e-5, lrf=0.01,
        momentum=0.937, weight_decay=0.0005, warmup_epochs=10, warmup_momentum=0.8,
        warmup_bias_lr=0.1, cos_lr=True, close_mosaic=10, amp=True, pretrained=True,
        freeze=None, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0, mixup=0.0, copy_paste=0.0, erasing=0.4,
        auto_augment="randaugment", plots=True, verbose=False,
    )


if __name__ == "__main__":
    main()
