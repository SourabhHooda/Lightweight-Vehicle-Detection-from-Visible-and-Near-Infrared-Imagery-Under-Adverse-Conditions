#!/usr/bin/env python3
"""
Statistical, calibration, and sensitivity analysis of the RT-DETR + WBF pipeline.

Raw per-stream predictions are cached once at a low confidence (0.01); every
analysis below is derived from the cache:

  - COCO mAP50 / mAP50-95 (pycocotools), overall, per condition, per class (AP50)
  - P / R / F1 at the operating point (conf 0.25, class-aware IoU >= 0.5)
  - paired fused-minus-RGB differences across seeds, t-based 95% CI
  - image-level and scene-cluster bootstrap CIs (fast AP50, validated vs pycocotools)
  - per-stream confidence calibration (ECE, reliability curves)
  - WBF sensitivity to stream weight, cluster IoU, and confidence threshold
  - checkpoint-selection check (best.pt vs last.pt)

Also used by leakfree_eval.py for the scene-level retrain.
"""

import argparse
import contextlib
import io
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from feature_fusion_modules import weighted_box_fusion  # noqa: E402
import miou  # noqa: E402

ROOT = miou.PROJECT_ROOT
OUT = ROOT / "pipeline_output" / "analysis"
CACHE = OUT / "cache"
NC, IMG = 9, 640
CONDITIONS = miou.CONDITIONS
NAMES = miou.NAMES
S3 = ROOT / "scripts" / "checkpoints" / "stage3"

MODELS = {
    "seed42": (miou.BASELINE_DIR / "rgb_stream_best.pt", miou.BASELINE_DIR / "ir_stream_best.pt"),
    "seed42_last": (miou.BASELINE_DIR / "rgb_stream_last.pt", miou.BASELINE_DIR / "ir_stream_last.pt"),
    "seed7": (S3 / "rtdetr_stage3_seed7/rtdetr_rgb_stream/weights/best.pt",
              S3 / "rtdetr_stage3_seed7/rtdetr_ir_stream/weights/best.pt"),
    "seed123": (S3 / "rtdetr_stage3_seed123/rtdetr_rgb_stream/weights/best.pt",
                S3 / "rtdetr_stage3_seed123/rtdetr_ir_stream/weights/best.pt"),
}
OP_CONF, TUNED_W, WBF_IOU = 0.25, (1.5, 1.0), 0.5


# ── Samples ─────────────────────────────────────────────────────────────────
def load_samples(split_root=None):
    """Samples from dataset/*/test (default) or from a scene_split dir
    (.cache/scene_split/{rgb,nir}/<split>). Each sample:
    dict(cond, scene, rgb, nir, boxes[N,4] normalized xyxy, labels[N])."""
    out = []
    if split_root is None:
        for cond, rgb, nir, b, l in miou.load_test_samples():
            out.append(dict(cond=cond, scene=f"{cond}/{rgb.parent.name}", rgb=rgb, nir=nir, boxes=b, labels=l))
        return out
    rgb_root, nir_root = split_root
    for img in sorted((rgb_root / "images").glob("*/*/*.png")):
        rel = img.relative_to(rgb_root / "images")
        lbl = rgb_root / "labels" / rel.with_suffix(".txt")
        boxes, labels = [], []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) >= 5:
                    c, cx, cy, w, h = map(float, p[:5])
                    boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                    labels.append(int(c))
        out.append(dict(cond=rel.parts[0], scene=f"{rel.parts[0]}/{rel.parts[1]}", rgb=img,
                        nir=nir_root / "images" / rel,
                        boxes=np.asarray(boxes, np.float32).reshape(-1, 4), labels=np.asarray(labels, np.int64)))
    return out


# ── Inference cache ─────────────────────────────────────────────────────────
def raw_predictions(tag, rgb_ckpt, ir_ckpt, samples, device="0", conf=0.01):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        if len(d["rgb"]) == len(samples):
            return d
    import torch
    from ultralytics import RTDETR
    models = {"rgb": RTDETR(str(rgb_ckpt)), "ir": RTDETR(str(ir_ckpt))}
    d = {"rgb": [], "ir": []}
    for s in samples:
        rgb = cv2.imread(str(s["rgb"]), cv2.IMREAD_COLOR)
        nir = cv2.imread(str(s["nir"]), cv2.IMREAD_COLOR)
        H, W = rgb.shape[:2]
        for k, im in (("rgb", rgb), ("ir", nir)):
            r = models[k].predict(im, conf=conf, verbose=False, device=device, max_det=300)[0]
            d[k].append(miou._extract(r, H, W))
    with open(f, "wb") as fh:
        pickle.dump(d, fh)
    del models
    torch.cuda.empty_cache()
    return d


def threshold(pred, conf):
    b, s, l = pred
    k = np.asarray(s) >= conf
    return np.asarray(b).reshape(-1, 4)[k], np.asarray(s)[k], np.asarray(l)[k]


def fuse(raw, w=TUNED_W, iou=WBF_IOU, conf=OP_CONF, temps=None):
    out = []
    for r, n in zip(raw["rgb"], raw["ir"]):
        r, n = threshold(r, conf), threshold(n, conf)
        rs, ns = r[1], n[1]
        if temps is not None:
            rs, ns = temp_scale(rs, temps[0]), temp_scale(ns, temps[1])
        out.append(weighted_box_fusion([r[0], n[0]], [rs, ns], [r[2], n[2]], weights=list(w), iou_thr=iou))
    return out


def streams(raw, conf=OP_CONF, w=TUNED_W, iou=WBF_IOU):
    return {"rgb": [threshold(p, conf) for p in raw["rgb"]],
            "ir": [threshold(p, conf) for p in raw["ir"]],
            "fused": fuse(raw, w, iou, conf)}


# ── COCO evaluation (pycocotools, same conventions as evaluate_vehicle.py) ──
def coco_eval(preds, samples, idx=None, per_class=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    idx = range(len(samples)) if idx is None else idx
    images, anns, dets = [], [], []
    aid = 1
    for i in idx:
        s = samples[i]
        images.append({"id": i, "width": IMG, "height": IMG})
        for b, l in zip(s["boxes"] * IMG, s["labels"]):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": aid, "image_id": i, "category_id": int(l) + 1, "bbox": [float(b[0]), float(b[1]), float(w), float(h)],
                         "area": float(w * h), "iscrowd": 0})
            aid += 1
        pb, ps, pl = preds[i]
        for b, sc, l in zip(np.asarray(pb).reshape(-1, 4) * IMG, ps, pl):
            dets.append({"image_id": i, "category_id": int(l) + 1,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(sc)})
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c + 1, "name": NAMES[c]} for c in range(NC)]}
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else None
        if dt is None:
            return {"map50": 0.0, "map50_95": 0.0}
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    res = {"map50": float(ev.stats[1]), "map50_95": float(ev.stats[0])}
    if per_class:
        prec = ev.eval["precision"]  # [T, R, K, A, M]
        pc = {}
        for k in range(NC):
            p50 = prec[0, :, k, 0, 2]
            p = prec[:, :, k, 0, 2]
            pc[NAMES[k]] = {"ap50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan"),
                            "ap50_95": float(p[p > -1].mean()) if (p > -1).any() else float("nan")}
        res["per_class"] = pc
    return res


# ── Fast AP50 for bootstrap (COCO-style 101-point, maxDets 100) ─────────────
def match_image(pred, gt_b, gt_l, thr=0.5):
    """COCO-style per-class greedy matching. Returns (labels, scores, tp) for dets."""
    b, s, l = pred
    b = np.asarray(b).reshape(-1, 4); s = np.asarray(s); l = np.asarray(l)
    if len(s) > 100:
        keep = np.argsort(-s)[:100]
        b, s, l = b[keep], s[keep], l[keep]
    tp = np.zeros(len(s), bool)
    for c in np.unique(l):
        di = np.where(l == c)[0]
        di = di[np.argsort(-s[di], kind="mergesort")]
        g = gt_b[gt_l == c]
        if len(g) == 0:
            continue
        ious = miou.iou_matrix(b[di], g)
        used = np.zeros(len(g), bool)
        for r, d in enumerate(di):
            cand = np.where(used, -1, ious[r])
            j = int(cand.argmax())
            if cand[j] >= thr:
                used[j] = True
                tp[d] = True
    return l, s, tp


def precompute(preds, samples):
    per = []
    for p, sm in zip(preds, samples):
        l, s, tp = match_image(p, sm["boxes"], sm["labels"])
        per.append((l, s, tp, np.bincount(sm["labels"], minlength=NC)))
    return per


def fast_ap50(per, idx):
    L = np.concatenate([per[i][0] for i in idx]) if len(idx) else np.zeros(0, int)
    S = np.concatenate([per[i][1] for i in idx]) if len(idx) else np.zeros(0)
    T = np.concatenate([per[i][2] for i in idx]) if len(idx) else np.zeros(0, bool)
    G = np.sum([per[i][3] for i in idx], axis=0)
    aps = []
    rs = np.linspace(0, 1, 101)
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
        pre = ctp / np.maximum(ctp + cfp, 1e-9)
        pre = np.maximum.accumulate(pre[::-1])[::-1]
        ii = np.searchsorted(rec, rs, side="left")
        q = np.where(ii < len(pre), pre[np.minimum(ii, len(pre) - 1)], 0.0)
        aps.append(q.mean())
    return float(np.mean(aps))


def bootstrap_delta(per_a, per_b, samples, n=2000, cluster=False, seed=0):
    """CI for AP50(b) - AP50(a), resampling images or whole scenes."""
    rng = np.random.default_rng(seed)
    if cluster:
        groups = {}
        for i, s in enumerate(samples):
            groups.setdefault(s["scene"], []).append(i)
        keys = list(groups)
    deltas = []
    for _ in range(n):
        if cluster:
            idx = np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        else:
            idx = rng.integers(0, len(samples), len(samples))
        deltas.append(fast_ap50(per_b, idx) - fast_ap50(per_a, idx))
    d = np.array(deltas)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


# ── Operating-point P/R/F1 ──────────────────────────────────────────────────
def prf1(preds, samples):
    tp = fp = fn = 0
    for p, s in zip(preds, samples):
        _, _, t = match_image(p, s["boxes"], s["labels"])
        tp += int(t.sum()); fp += int((~t).sum())
        fn += len(s["labels"]) - int(t.sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "tp": tp, "fp": fp, "fn": fn}


# ── Calibration ─────────────────────────────────────────────────────────────
def temp_scale(scores, T):
    s = np.clip(np.asarray(scores, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(s / (1 - s)) / T))


def calib_data(preds, samples):
    S, C = [], []
    for p, s in zip(preds, samples):
        _, sc, t = match_image(p, s["boxes"], s["labels"])
        S.append(sc); C.append(t)
    return np.concatenate(S), np.concatenate(C).astype(float)


def ece(scores, correct, bins=10, lo=0.0):
    edges = np.linspace(lo, 1, bins + 1)
    e, curve = 0.0, []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (scores >= a) & (scores < b if b < 1 else scores <= b)
        if m.sum() == 0:
            continue
        acc, conf = correct[m].mean(), scores[m].mean()
        e += m.sum() / len(scores) * abs(acc - conf)
        curve.append((float(conf), float(acc), int(m.sum())))
    return float(e), curve


def fit_temperature(scores, correct):
    best = (1.0, 1e9)
    for T in np.exp(np.linspace(np.log(0.2), np.log(5), 200)):
        p = np.clip(temp_scale(scores, T), 1e-6, 1 - 1e-6)
        nll = -np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p))
        if nll < best[1]:
            best = (float(T), float(nll))
    return best[0]


# ── Main analysis on the existing (development-split) models ────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    samples = load_samples()
    R = {}

    raws = {tag: raw_predictions(tag, *ck, samples, args.device) for tag, ck in MODELS.items()}

    # 1. standard metrics, every model
    for tag, raw in raws.items():
        st = streams(raw)
        R[tag] = {}
        for k, preds in st.items():
            m = coco_eval(preds, samples, per_class=(tag == "seed42"))
            m.update(prf1(preds, samples))
            m["per_condition"] = {c: coco_eval(preds, samples, [i for i, s in enumerate(samples) if s["cond"] == c])
                                  for c in CONDITIONS}
            R[tag][k] = m
        print(tag, {k: round(v["map50"], 4) for k, v in R[tag].items()})

    # 2. paired seeds (fused - rgb), t-based CI (df = n-1)
    seeds = ["seed42", "seed7", "seed123"]
    d = np.array([R[s]["fused"]["map50"] - R[s]["rgb"]["map50"] for s in seeds])
    t975 = {2: 4.303, 4: 2.776}[len(d) - 1]
    R["paired_seeds"] = {"deltas": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                         "ci95": [float(d.mean() - t975 * d.std(ddof=1) / np.sqrt(len(d))),
                                  float(d.mean() + t975 * d.std(ddof=1) / np.sqrt(len(d)))]}
    print("paired", R["paired_seeds"])

    # 3. bootstrap (seed 42): fused vs rgb
    st = streams(raws["seed42"])
    per = {k: precompute(v, samples) for k, v in st.items()}
    allidx = np.arange(len(samples))
    R["fast_ap50_check"] = {k: fast_ap50(per[k], allidx) for k in per}
    R["bootstrap"] = {
        "image": bootstrap_delta(per["rgb"], per["fused"], samples, args.boot),
        "scene": bootstrap_delta(per["rgb"], per["fused"], samples, args.boot, cluster=True),
    }
    print("bootstrap", R["bootstrap"], "fast check", R["fast_ap50_check"])

    # 4. calibration (seed 42, detections >= 0.25)
    R["calibration"] = {}
    for k in ("rgb", "ir", "fused"):
        s, c = calib_data(st[k], samples)
        e, curve = ece(s, c, lo=0.25, bins=15)
        R["calibration"][k] = {"ece": e, "curve": curve, "n": int(len(s)), "mean_conf": float(s.mean()),
                               "precision": float(c.mean())}
    print("ECE", {k: round(v["ece"], 4) for k, v in R["calibration"].items()})

    # 5. WBF sensitivity (seed 42)
    grid = []
    for wr in (0.5, 0.67, 1.0, 1.5, 2.0, 3.0):
        for iou in (0.4, 0.5, 0.55, 0.6, 0.7):
            f = fuse(raws["seed42"], (wr, 1.0), iou, OP_CONF)
            grid.append({"w_rgb": wr, "iou": iou, "map50": fast_ap50(precompute(f, samples), allidx)})
    conf_sweep = []
    for cf in (0.05, 0.1, 0.15, 0.25, 0.35, 0.5):
        f = fuse(raws["seed42"], TUNED_W, WBF_IOU, cf)
        r = [threshold(p, cf) for p in raws["seed42"]["rgb"]]
        conf_sweep.append({"conf": cf, "fused": fast_ap50(precompute(f, samples), allidx),
                           "rgb": fast_ap50(precompute(r, samples), allidx)})
    R["wbf_grid"], R["conf_sweep"] = grid, conf_sweep
    print("grid best", max(grid, key=lambda g: g["map50"]), "worst", min(grid, key=lambda g: g["map50"]))

    with open(OUT / "analysis_results.json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    print("saved", OUT / "analysis_results.json")


if __name__ == "__main__":
    main()
