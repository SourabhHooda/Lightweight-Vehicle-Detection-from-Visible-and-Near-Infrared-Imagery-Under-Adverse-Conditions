"""Evaluation metrics used in the paper.

Predictions for one image are a tuple (boxes[N,4] normalised xyxy, scores[N], labels[N]).
Samples are dicts with at least "boxes" (normalised xyxy) and "labels".

  coco_eval       mAP50 / mAP50-95 with pycocotools (IoU .50:.05:.95, 101-point, maxDets 100)
  fast_ap50       re-implementation of COCO AP50 for bootstrap loops (matches pycocotools
                  to 4 decimals on the evaluation split; see tests/test_metrics.py)
  prf1            precision / recall / F1 with class-aware greedy one-to-one matching at IoU 0.5
  coverage        best-IoU coverage: class-mean of each ground-truth box's best same-class IoU
  ece, fit_temperature, temp_scale   confidence calibration
"""

import contextlib
import io

import numpy as np

from .constants import NAMES, NC

REF = 640  # boxes are rescaled to a 640x640 reference frame for pycocotools


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def threshold(pred, conf):
    b, s, l = pred
    k = np.asarray(s) >= conf
    return np.asarray(b).reshape(-1, 4)[k], np.asarray(s)[k], np.asarray(l)[k]


def coco_eval(preds, samples, idx=None, per_class=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    idx = range(len(samples)) if idx is None else idx
    images, anns, dets, aid = [], [], [], 1
    for i in idx:
        s = samples[i]
        images.append({"id": i, "width": REF, "height": REF})
        for b, l in zip(np.asarray(s["boxes"]).reshape(-1, 4) * REF, s["labels"]):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": aid, "image_id": i, "category_id": int(l) + 1,
                         "bbox": [float(b[0]), float(b[1]), float(w), float(h)], "area": float(w * h), "iscrowd": 0})
            aid += 1
        pb, ps, pl = preds[i]
        for b, sc, l in zip(np.asarray(pb).reshape(-1, 4) * REF, ps, pl):
            dets.append({"image_id": i, "category_id": int(l) + 1,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(sc)})
    if not anns or not dets:
        return {"map50": 0.0, "map50_95": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c + 1, "name": NAMES[c]} for c in range(NC)]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    res = {"map50": float(ev.stats[1]), "map50_95": float(ev.stats[0])}
    if per_class:
        prec = ev.eval["precision"]  # [T, R, K, A, M]
        res["per_class"] = {}
        for k in range(NC):
            p50, p = prec[0, :, k, 0, 2], prec[:, :, k, 0, 2]
            res["per_class"][NAMES[k]] = {
                "ap50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan"),
                "ap50_95": float(p[p > -1].mean()) if (p > -1).any() else float("nan")}
    return res


def match_image(pred, gt_b, gt_l, thr=0.5):
    """COCO-style per-class greedy matching (top 100 detections). Returns labels, scores, tp flags."""
    b, s, l = pred
    b, s, l = np.asarray(b).reshape(-1, 4), np.asarray(s), np.asarray(l)
    if len(s) > 100:
        keep = np.argsort(-s)[:100]
        b, s, l = b[keep], s[keep], l[keep]
    tp = np.zeros(len(s), bool)
    for c in np.unique(l):
        di = np.where(l == c)[0]
        di = di[np.argsort(-s[di], kind="mergesort")]
        g = np.asarray(gt_b)[np.asarray(gt_l) == c]
        if len(g) == 0:
            continue
        ious = iou_matrix(b[di], g)
        used = np.zeros(len(g), bool)
        for r, d in enumerate(di):
            cand = np.where(used, -1, ious[r])
            j = int(cand.argmax())
            if cand[j] >= thr:
                used[j] = True
                tp[d] = True
    return l, s, tp


def precompute(preds, samples):
    return [(*match_image(p, sm["boxes"], sm["labels"]), np.bincount(sm["labels"], minlength=NC))
            for p, sm in zip(preds, samples)]


def fast_ap50(per, idx):
    idx = list(idx)
    if not idx:
        return 0.0
    L = np.concatenate([per[i][0] for i in idx])
    S = np.concatenate([per[i][1] for i in idx])
    T = np.concatenate([per[i][2] for i in idx])
    G = np.sum([per[i][3] for i in idx], axis=0)
    aps, rs = [], np.linspace(0, 1, 101)
    for c in range(NC):
        if G[c] == 0:
            continue
        m = L == c
        if not m.any():
            aps.append(0.0)
            continue
        o = np.argsort(-S[m], kind="mergesort")
        tp = T[m][o]
        ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
        rec = ctp / G[c]
        pre = np.maximum.accumulate((ctp / np.maximum(ctp + cfp, 1e-9))[::-1])[::-1]
        ii = np.searchsorted(rec, rs, side="left")
        aps.append(np.where(ii < len(pre), pre[np.minimum(ii, len(pre) - 1)], 0.0).mean())
    return float(np.mean(aps)) if aps else 0.0


def prf1(preds, samples):
    tp = fp = fn = 0
    for p, s in zip(preds, samples):
        _, _, t = match_image(p, s["boxes"], s["labels"])
        tp += int(t.sum())
        fp += int((~t).sum())
        fn += len(s["labels"]) - int(t.sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "tp": tp, "fp": fp, "fn": fn}


def bootstrap_delta(per_a, per_b, samples, n=2000, cluster=False, seed=0):
    """95% percentile interval of AP50(b) - AP50(a), resampling images or whole scenes."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, s in enumerate(samples):
        groups.setdefault(s["scene"], []).append(i)
    keys = list(groups)
    d = []
    for _ in range(n):
        idx = (np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))]) if cluster
               else rng.integers(0, len(samples), len(samples)))
        d.append(fast_ap50(per_b, idx) - fast_ap50(per_a, idx))
    d = np.array(d)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def coverage(preds, samples, classes=None):
    """Best-IoU coverage: mean over classes (optionally restricted) of the per-box best same-class IoU."""
    per_class = {}
    for (b, _, l), s in zip(preds, samples):
        b, l = np.asarray(b).reshape(-1, 4), np.asarray(l)
        for c in np.unique(s["labels"]):
            g = s["boxes"][s["labels"] == c]
            p = b[l == c]
            best = iou_matrix(g, p).max(1) if len(p) else np.zeros(len(g))
            per_class.setdefault(int(c), []).extend(best.tolist())
    vals = [np.mean(v) for c, v in per_class.items() if classes is None or c in classes]
    return float(np.mean(vals)) if vals else 0.0


def temp_scale(scores, T):
    s = np.clip(np.asarray(scores, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(s / (1 - s)) / T))


def calib_data(preds, samples):
    S, C = [], []
    for p, s in zip(preds, samples):
        _, sc, t = match_image(p, s["boxes"], s["labels"])
        S.append(sc)
        C.append(t)
    return np.concatenate(S), np.concatenate(C).astype(float)


def ece(scores, correct, bins=15, lo=0.0):
    edges = np.linspace(lo, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (scores >= a) & (scores < b if b < 1 else scores <= b)
        if m.any():
            e += m.sum() / len(scores) * abs(correct[m].mean() - scores[m].mean())
    return float(e)


def fit_temperature(scores, correct):
    best = (1.0, np.inf)
    for T in np.exp(np.linspace(np.log(0.2), np.log(5), 200)):
        p = np.clip(temp_scale(scores, T), 1e-6, 1 - 1e-6)
        nll = -np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p))
        if nll < best[1]:
            best = (float(T), float(nll))
    return best[0]
