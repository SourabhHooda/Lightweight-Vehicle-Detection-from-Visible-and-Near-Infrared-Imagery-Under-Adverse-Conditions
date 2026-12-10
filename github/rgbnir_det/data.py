"""Loading the scene-level splits and reading model inputs."""

from pathlib import Path

import cv2
import numpy as np

from . import paths


def read_labels(path):
    boxes, labels = [], []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, w, h = map(float, p[:5])
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                labels.append(int(c))
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64)


def load_samples(split, limit=None):
    """Samples of one split ("train", "val", "test") of the scene-level split.

    Each sample: dict(cond, scene, rgb, nir, rgbn, boxes[N,4] normalised xyxy, labels[N]).
    Requires scripts/prepare_split.py to have been run."""
    root = paths.split_dir()
    img_root = root / "rgb" / split / "images"
    if not img_root.exists():
        raise FileNotFoundError(f"{img_root} not found: run scripts/prepare_split.py first")
    out = []
    for img in sorted(img_root.glob("*/*/*.png")):
        rel = img.relative_to(img_root)
        boxes, labels = read_labels(root / "rgb" / split / "labels" / rel.with_suffix(".txt"))
        out.append(dict(cond=rel.parts[0], scene=f"{rel.parts[0]}/{rel.parts[1]}", rgb=img,
                        nir=root / "nir" / split / "images" / rel, rgbn=root / "rgbn" / split / "images" / rel,
                        boxes=boxes, labels=labels))
    return out[:limit] if limit else out


def read_input(sample, mode):
    """Model input for one sample: "rgb" / "nir" as 3-channel BGR (Ultralytics flips to RGB),
    "rgbn" as the stored 4-channel R, G, B, NIR image (passed through unchanged)."""
    if mode == "rgbn":
        im = cv2.imread(str(sample["rgbn"]), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            raise FileNotFoundError(f"4-channel image missing: {sample['rgbn']} (run scripts/build_rgbn_images.py)")
        return im
    im = cv2.imread(str(sample[mode]), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(sample[mode])
    return im
