#!/usr/bin/env python3
"""
Train one Stage 1 feature-fusion detector (dualstream_fusion.py) with the Stage 1 recipe of its family,
on the Stage 1 split: the 3,355 annotated IDD-AW training pairs, checkpoint chosen on the 475 IDD-AW
validation pairs (as every other Stage 1 cell). 4-channel R, G, B, NIR input.

  python train_stage1_dual.py --arch yolov5xu --seed 42
  python train_stage1_dual.py --arch rtdetr-x --seed 0
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from train_single_model import keep_fourth_channel  # noqa: E402
import dualstream_fusion as D  # noqa: E402

ROOT = HERE.parents[1]
DATA = ROOT / ".cache" / "scene_split" / "rgbn" / "stage1.yaml"
RUNS = ROOT / "pipeline_output" / "stage1_dual" / "runs"
W = {"yolov5xu": HERE / "stage1_separate" / "yolov5xu.pt", "rtdetr-x": HERE / "stage1_separate" / "rtdetr-x.pt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(W), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import ultralytics.data.build as _build
    _build.RANK = args.seed                       # data order follows the seed (see train_single_model.py)
    keep_fourth_channel()
    from ultralytics import RTDETR, YOLO
    model = (RTDETR if args.arch == "rtdetr-x" else YOLO)(str(W[args.arch]))
    common = dict(data=str(DATA), project=str(RUNS), name=f"{args.arch}-dual_seed{args.seed}" + ("_smoke" if args.smoke else ""),
                  exist_ok=True, seed=args.seed, device=args.device, workers=4, imgsz=640, close_mosaic=10, amp=True,
                  epochs=1 if args.smoke else 70, fraction=0.03 if args.smoke else 1.0, batch=args.batch,
                  plots=not args.smoke, verbose=False, trainer=D.trainer_cls(args.arch))
    if args.arch == "rtdetr-x":   # Stage 1 RT-DETR-X recipe (checkpoints/separate/rtdetr_rgb/args.yaml)
        common.update(optimizer="AdamW", lr0=5e-5, lrf=0.01, warmup_epochs=3.0, cos_lr=False, patience=0, deterministic=True)
    else:                         # Stage 1 YOLOv5xu recipe (checkpoints/separate/yolov5xu_rgb-2/args.yaml)
        common.update(optimizer="auto", patience=50, deterministic=False)
    model.train(**common)


if __name__ == "__main__":
    main()
