"""Model loading and cached raw predictions."""

import pickle

import cv2
import numpy as np

from . import acm_fusion  # noqa: F401  (registers the module needed to unpickle ACM checkpoints)
from . import paths
from .constants import RAW_CONF
from .data import read_input


def load_model(ckpt, arch):
    from ultralytics import RTDETR, YOLO
    return (RTDETR if arch.startswith("rtdetr") else YOLO)(str(ckpt))


def extract(result, H, W):
    """Ultralytics result -> (normalised xyxy boxes, scores, labels)."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
    return (result.boxes.xyxy.cpu().numpy() / np.array([W, H, W, H]),
            result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(np.int64))


def predict_samples(model, samples, mode, tag, device="0", conf=RAW_CONF):
    """Predictions for every sample at a low confidence, cached under work/cache/<tag>.pkl."""
    f = paths.cache_dir() / f"{tag}.pkl"
    if f.exists():
        cached = pickle.loads(f.read_bytes())
        if len(cached) == len(samples):
            return cached
    out = []
    for s in samples:
        im = read_input(s, mode)
        H, W = im.shape[:2]
        r = model.predict(im, conf=conf, verbose=False, device=device, max_det=300)[0]
        out.append(extract(r, H, W))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def draw(image_bgr, pred, names, color=(0, 220, 0)):
    """Draw normalised predictions on a BGR image (for scripts/predict.py)."""
    H, W = image_bgr.shape[:2]
    out = image_bgr.copy()
    for (x1, y1, x2, y2), s, c in zip(np.asarray(pred[0]).reshape(-1, 4) * [W, H, W, H], pred[1], pred[2]):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, max(2, W // 600))
        cv2.putText(out, f"{names[int(c)]} {s:.2f}", (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, W / 2400), color, max(1, W // 1200), cv2.LINE_AA)
    return out
