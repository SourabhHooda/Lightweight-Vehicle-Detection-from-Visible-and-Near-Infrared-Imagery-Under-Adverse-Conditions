#!/usr/bin/env python3
"""Step 3: train one model on the scene-level split.

  --arch   yolo26n | yolo26s | yolo26m | yolo26{n,s,m}-acm | rtdetr-l
  --input  rgb    RGB frames (3 channels)
           nir    NIR frames (3 identical channels); used for the late-fusion NIR stream
           rgbn   4-channel R,G,B,NIR early fusion (required for the -acm models)
           joint  one 3-channel model trained on RGB and NIR frames pooled

Output: <work>/runs/<arch>_<input>_seed<seed>/ (Ultralytics run directory; best.pt is
selected on the held-out validation scenes). Examples:

  python scripts/train.py --arch yolo26s --input rgb --seed 42
  python scripts/train.py --arch yolo26s-acm --input rgbn --seed 42 --cache ram
  python scripts/train.py --arch yolo26n --input rgbn --seed 42 --smoke   # 1-epoch check
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402
from rgbnir_det.recipes import INPUTS, WEIGHTS, recipe, run_name  # noqa: E402


def keep_fourth_channel():
    """Ultralytics reads images with IMREAD_COLOR, which drops the NIR channel. The flag is
    fixed both before the optional RAM cache is filled (inside __init__) and after __init__."""
    from ultralytics.data.base import BaseDataset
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


def data_yaml(inp):
    root = paths.split_dir()
    return root / "joint.yaml" if inp == "joint" else root / inp / "dataset.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--arch", choices=list(WEIGHTS), required=True)
    ap.add_argument("--input", choices=INPUTS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cache", default=None, choices=[None, "ram"], help="cache resized images in RAM (speed only)")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 3%% of the data, to check the setup")
    args = ap.parse_args()
    paths.configure_from_args(args)

    acm = args.arch.endswith("-acm")
    if acm and args.input != "rgbn":
        sys.exit("the -acm models need --input rgbn")
    yaml = data_yaml(args.input)
    if not yaml.exists():
        sys.exit(f"{yaml} not found: run scripts/prepare_split.py (and build_rgbn_images.py for rgbn)")
    if args.input == "rgbn":
        keep_fourth_channel()

    from ultralytics import RTDETR, YOLO
    import rgbnir_det.acm_fusion as acm_fusion

    model = (RTDETR if args.arch.startswith("rtdetr") else YOLO)(WEIGHTS[args.arch])
    cfg = recipe(args.arch) | dict(
        data=str(yaml), project=str(paths.runs_dir()), name=run_name(args.arch, args.input, args.seed) + ("_smoke" if args.smoke else ""),
        exist_ok=True, seed=args.seed, device=args.device, workers=args.workers, cache=args.cache, verbose=False, plots=not args.smoke)
    if args.smoke:
        cfg.update(epochs=1, fraction=0.03)
    if acm:
        cfg["trainer"] = acm_fusion.acm_trainer_cls()
    model.train(**cfg)


if __name__ == "__main__":
    main()
