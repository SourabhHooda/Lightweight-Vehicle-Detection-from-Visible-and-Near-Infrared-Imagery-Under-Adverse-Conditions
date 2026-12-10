#!/usr/bin/env python3
"""Run a trained detector on your own images.

RGB model:
  python scripts/predict.py --weights yolo26m_rgb_seed42.pt --arch yolo26m --rgb path/to/rgb_dir_or_image --out preds/
RGB+NIR model (4-channel or ACM): pass pixel-aligned RGB and NIR frames with matching file names:
  python scripts/predict.py --weights yolo26s-acm_rgbn_seed42.pt --arch yolo26s-acm --rgb rgb/ --nir nir/ --out preds/

Writes an annotated image and a YOLO-format .txt (class cx cy w h confidence, normalised) per input.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det.constants import NAMES  # noqa: E402
from rgbnir_det.inference import draw, extract, load_model  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def files(p):
    p = Path(p)
    return [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--arch", required=True, help="e.g. yolo26m, yolo26s-acm, rtdetr-l (selects the loader)")
    ap.add_argument("--rgb", required=True, help="RGB image or directory")
    ap.add_argument("--nir", default=None, help="NIR image or directory (required for 4-channel / ACM models)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    model = load_model(args.weights, args.arch)
    four = model.model.yaml.get("channels", 3) == 4
    if four and not args.nir:
        sys.exit("this model takes RGB+NIR input: pass --nir")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nir_files = {f.name: f for f in files(args.nir)} if args.nir else {}
    for f in files(args.rgb):
        rgb = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if four:
            if f.name not in nir_files:
                print(f"skip {f.name}: no NIR frame with the same name")
                continue
            nir = cv2.imread(str(nir_files[f.name]), cv2.IMREAD_GRAYSCALE)
            im = np.dstack([rgb[..., ::-1], nir])  # R, G, B, NIR, the order used in training
        else:
            im = rgb
        H, W = rgb.shape[:2]
        pred = extract(model.predict(im, conf=args.conf, verbose=False, device=args.device)[0], H, W)
        cv2.imwrite(str(out / f"{f.stem}_pred.jpg"), draw(rgb, pred, NAMES))
        with open(out / f"{f.stem}.txt", "w") as fh:
            for (x1, y1, x2, y2), s, c in zip(np.asarray(pred[0]).reshape(-1, 4), pred[1], pred[2]):
                fh.write(f"{int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f} {s:.4f}\n")
        print(f"{f.name}: {len(pred[1])} vehicles")


if __name__ == "__main__":
    main()
