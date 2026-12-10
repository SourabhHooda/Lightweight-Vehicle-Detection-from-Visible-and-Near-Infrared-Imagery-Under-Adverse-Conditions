#!/usr/bin/env python3
"""Step 2: build the 4-channel RGB+NIR images for early fusion and the ACM model.

Each output PNG stores the channels in the order R, G, B, NIR at full resolution.
The order matters: Ultralytics converts BGR to RGB only for 3-channel inputs, so
4-channel images are fed as stored, and the first three channels must be RGB to
match the COCO-pretrained filters. About 20 GB for the full split.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402


def fuse_one(job):
    rgb_path, nir_path, out_path = job
    if out_path.exists():
        return 0
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    nir = cv2.imread(str(nir_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or nir is None or rgb.shape[:2] != nir.shape[:2]:
        raise RuntimeError(f"cannot pair {rgb_path} with {nir_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.dstack([rgb[..., ::-1], nir]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per split (quick check)")
    args = ap.parse_args()
    paths.configure_from_args(args)
    root = paths.split_dir()
    jobs = []
    for split in ("train", "val", "test"):
        imgs = sorted((root / "rgb" / split / "images").glob("*/*/*.png"))
        if not imgs:
            sys.exit(f"no images in {root / 'rgb' / split}: run scripts/prepare_split.py first")
        for img in imgs[: args.limit] if args.limit else imgs:
            rel = img.relative_to(root / "rgb" / split / "images")
            jobs.append((img, root / "nir" / split / "images" / rel, root / "rgbn" / split / "images" / rel))
    with ProcessPoolExecutor(args.workers) as ex:
        n = sum(ex.map(fuse_one, jobs, chunksize=8))
    print(f"wrote {n} new 4-channel images ({len(jobs)} total) under {root / 'rgbn'}")


if __name__ == "__main__":
    main()
