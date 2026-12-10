#!/usr/bin/env python3
"""
Build 4-channel RGB+NIR images for the leakage-free scene split.

Each output PNG stores R, G, B, NIR (channels in that order),
at full 2048x1536 resolution, so single-model early fusion sees exactly the
pixels the RGB-only and NIR-only models see. Labels are symlinked.

  .cache/scene_split/rgbn/{train,val,test}/{images,labels}/<cond>/<scene>/*.png
  .cache/scene_split/rgbn/dataset.yaml   (channels: 4)
  .cache/scene_split/joint.yaml          (RGB and NIR images pooled, 3 channels)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / ".cache" / "scene_split"
NAMES = ["autorickshaw", "bicycle", "bus", "car", "caravan",
         "motorcycle", "trailer", "truck", "vehicle_fallback"]


def fuse_one(args):
    rgb_path, nir_path, out_path = args
    if out_path.exists():
        return 0
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    nir = cv2.imread(str(nir_path), cv2.IMREAD_GRAYSCALE)
    assert rgb is not None and nir is not None and rgb.shape[:2] == nir.shape[:2], rgb_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # channel order R, G, B, NIR: the first three match the RGB order that COCO-pretrained
    # filters expect (Ultralytics flips BGR->RGB only for 3-channel inputs)
    cv2.imwrite(str(out_path), np.dstack([rgb[..., ::-1], nir]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return 1


def main():
    jobs = []
    for split in ("train", "val", "test"):
        rgb_root = SPLIT / "rgb" / split
        for img in sorted((rgb_root / "images").glob("*/*/*.png")):
            rel = img.relative_to(rgb_root / "images")
            jobs.append((img.resolve(), (SPLIT / "nir" / split / "images" / rel).resolve(),
                         SPLIT / "rgbn" / split / "images" / rel))
            lbl = rgb_root / "labels" / rel.with_suffix(".txt")
            dst = SPLIT / "rgbn" / split / "labels" / rel.with_suffix(".txt")
            if lbl.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(lbl.resolve())
    with ProcessPoolExecutor(16) as ex:
        n = sum(ex.map(fuse_one, jobs, chunksize=16))
    print(f"wrote {n} new 4-channel images ({len(jobs)} total)")

    names = "".join(f"  - {n}\n" for n in NAMES)
    (SPLIT / "rgbn" / "dataset.yaml").write_text(
        f"path: {SPLIT / 'rgbn'}\ntrain: train/images\nval: val/images\ntest: test/images\nchannels: 4\nnc: 9\nnames:\n{names}")
    (SPLIT / "joint.yaml").write_text(
        f"path: {SPLIT}\ntrain: [rgb/train/images, nir/train/images]\nval: [rgb/val/images, nir/val/images]\n"
        f"nc: 9\nnames:\n{names}")


if __name__ == "__main__":
    main()
