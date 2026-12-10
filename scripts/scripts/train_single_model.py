#!/usr/bin/env python3
"""
Train one single-model candidate for the lightweight RGB+NIR vehicle detector,
on the leakage-free scene split (checkpoint selection on held-out val scenes).

  --input rgb    RGB frames only (3 channels)
  --input rgbn   RGB + NIR stacked as a 4-channel input (early fusion, one model)
  --input joint  one 3-channel model trained on RGB and NIR frames pooled,
                 deployable on either camera

  python train_single_model.py --arch yolo26s --input rgbn --seed 42
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO
from ultralytics.data.base import BaseDataset

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / ".cache" / "scene_split"
RUNS = ROOT / "pipeline_output" / "single_model" / "runs"
RASMD = ROOT / ".cache" / "rasmd"
RASMD_OFF = ROOT / ".cache" / "rasmd_official"
# second dataset (RASMD V2, RGB + SWIR): "rgbn" is the 4-channel R,G,B,SWIR input, "swir" the SWIR frame alone
DATASETS = {
    "iddaw": (RUNS, None),
    "rasmd": (ROOT / "pipeline_output" / "rasmd" / "runs",
              {"rgb": RASMD / "rgb" / "dataset.yaml", "swir": RASMD / "swir" / "dataset.yaml", "rgbn": RASMD / "rgbs" / "dataset.yaml", "joint": RASMD / "joint.yaml"}),
    "rasmd-official": (ROOT / "pipeline_output" / "rasmd" / "runs_official",
                       {"rgb": RASMD_OFF / "rgb" / "dataset.yaml", "swir": RASMD_OFF / "swir" / "dataset.yaml"}),
}
WEIGHTS = {"yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo26m": "yolo26m.pt", "yolo26l": "yolo26l.pt",
           "yolo26n-acm": "yolo26n.pt", "yolo26s-acm": "yolo26s.pt", "yolo26m-acm": "yolo26m.pt",
           **{f"yolo26{s}-{v}": f"yolo26{s}.pt" for s in "nsm" for v in ("cft", "acmia", "acmlum")},
           "rtdetr-l": str(ROOT / "best_model_eval" / "rtdetr-l.pt")}
DATA = {"rgb": SPLIT / "rgb" / "dataset.yaml", "rgbn": SPLIT / "rgbn" / "dataset.yaml", "joint": SPLIT / "joint.yaml", "nir": SPLIT / "nir" / "dataset.yaml"}


def keep_fourth_channel():
    """Ultralytics reads multi-channel images with IMREAD_COLOR, dropping channel 4.
    The flag must be fixed before the RAM cache is filled (inside __init__) and after."""
    orig_init, orig_cache = BaseDataset.__init__, BaseDataset.cache_images

    def cache_images(self):
        if self.channels == 4:
            self.cv2_flag = cv2.IMREAD_UNCHANGED
        return orig_cache(self)

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        if self.channels == 4:
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    BaseDataset.cache_images = cache_images
    BaseDataset.__init__ = init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(WEIGHTS), required=True)
    ap.add_argument("--input", choices=["rgb", "rgbn", "joint", "swir", "nir"], required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="iddaw")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 3%% of data, for testing")
    ap.add_argument("--cache", default=None, choices=[None, "ram"], help="cache resized images in RAM (speed only)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    # Ultralytics seeds the data loader with a constant + RANK, so --seed alone does not change
    # data order or augmentation; make both follow the seed (single-GPU training, RANK unused otherwise)
    import ultralytics.data.build as _build
    _build.RANK = args.seed
    runs, data = DATASETS[args.dataset]
    data = data or DATA
    if args.input not in data:
        raise SystemExit(f"--input {args.input} is not available for --dataset {args.dataset}")
    fusion = args.arch.split("-", 1)[1] if args.arch.startswith("yolo26") and "-" in args.arch else None
    if fusion and args.input != "rgbn":
        raise SystemExit("NIR-branch fusion models need --input rgbn (4-channel RGB+NIR)")
    if args.input == "rgbn":
        keep_fourth_channel()

    detr = args.arch.startswith("rtdetr")
    model = (RTDETR if detr else YOLO)(WEIGHTS[args.arch])
    name = f"{args.arch}_{args.input}_seed{args.seed}" + ("_smoke" if args.smoke else "")
    common = dict(data=str(data[args.input]), project=str(runs), name=name, exist_ok=True,
                  seed=args.seed, deterministic=True, device=args.device, workers=args.workers, cache=args.cache,
                  epochs=1 if args.smoke else 70, fraction=0.03 if args.smoke else 1.0,
                  imgsz=640, close_mosaic=10, patience=100, amp=True, plots=not args.smoke, verbose=False)
    if detr:  # the RT-DETR-L baseline recipe
        common.update(batch=8, optimizer="auto", lr0=5e-5, lrf=0.01, warmup_epochs=10, cos_lr=True)
    else:     # Ultralytics YOLO defaults at the same epoch budget
        common.update(batch=16, optimizer="auto")
    if fusion == "acm":
        from acm_fusion import acm_trainer_cls
        common["trainer"] = acm_trainer_cls()
    elif fusion:  # comparison and control designs (fusion_variants.py)
        from fusion_variants import variant_trainer_cls
        common["trainer"] = variant_trainer_cls(fusion)
    model.train(**common)


if __name__ == "__main__":
    main()
