#!/usr/bin/env python3
"""
Generate the result figures for manuscript/manuscript1.tex.

Figures (written to manuscript/figures/):
  fig_training_curves.pdf   validation mAP50 per epoch, baseline RGB and NIR streams
  fig_miou_conditions.pdf   box mIoU per condition, RGB / NIR / WBF-fused (baseline pipeline)
  fig_confusion.pdf         row-normalised confusion matrices, RGB-only vs WBF-fused
  fig_modality_compare.jpg  RGB-only vs NIR-only vs fused detections on two test scenes

The proposed pipeline is the baseline RGB/NIR RT-DETR pair with the tuned WBF
weighting (1.5 RGB : 1.0 NIR). Predictions are cached so re-plotting is instant.

Usage:
  ~/miniconda3/envs/env/bin/python scripts/scripts/manuscript_figures.py --device 0
"""

import argparse
import csv
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import miou  # noqa: E402

ROOT      = miou.PROJECT_ROOT
FIG_DIR   = ROOT / "manuscript" / "figures"
CACHE     = ROOT / "pipeline_output" / "miou" / "baseline_tuned_wbf_preds.pkl"
MIOU_CSV  = ROOT / "pipeline_output" / "miou" / "all_experiments_tuned_wbf" / "miou_summary.csv"
BASE_RES  = miou.EVAL_ROOT / "experiments" / "baseline" / "results"
TUNED_WBF = [1.5, 1.0]

# Reference categorical palette, slots 1-3 (validated all-pairs, light mode)
C_RGB, C_NIR, C_FUSED = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

COND_LABEL = {"fog": "Fog", "lowlight": "Low light", "rain": "Rain", "snow": "Snow", "overall": "Overall"}
SHORT = {"autorickshaw": "Auto-rick.", "bicycle": "Bicycle", "bus": "Bus", "car": "Car",
         "caravan": "Caravan", "motorcycle": "Motorcycle", "trailer": "Trailer",
         "truck": "Truck", "vehicle_fallback": "Veh.-fallback"}

COL_W = 3.5  # IEEE single-column width, inches


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


# ── Predictions ─────────────────────────────────────────────────────────────
def get_predictions(device):
    samples = miou.load_test_samples()
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            preds = pickle.load(f)
        if len(preds["rgb"]) == len(samples):
            return samples, preds
    miou.WBF_WEIGHTS = TUNED_WBF
    preds = miou.predict_all(miou.BASELINE_DIR / "rgb_stream_best.pt",
                             miou.BASELINE_DIR / "ir_stream_best.pt", samples, device)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(preds, f)
    return samples, preds


def match_any_class(pred, gt_boxes, iou_thr=0.5):
    """Greedy score-ordered one-to-one matching ignoring class.
    Returns (pairs [(gt_idx, pred_idx)], unmatched_gt, unmatched_pred)."""
    boxes, scores, _ = pred
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores))
    ious = miou.iou_matrix(gt_boxes, boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    pairs, fp = [], []
    for j in order:
        if len(gt_boxes) == 0:
            fp.append(j)
            continue
        cand = np.where(taken, -1.0, ious[:, j])
        k = int(cand.argmax())
        if cand[k] >= iou_thr:
            taken[k] = True
            pairs.append((k, j))
        else:
            fp.append(j)
    return pairs, np.where(~taken)[0], fp


# ── Figure 1: training curves ───────────────────────────────────────────────
LF_RUNS = ROOT / "pipeline_output" / "leakfree" / "runs"


def fig_training_curves(seed=42):
    """Leakage-free streams (validated on held-out training scenes) if finished,
    otherwise the development-protocol baseline streams."""
    lf = all((LF_RUNS / f"seed{seed}_{m}" / "results.csv").exists() for m in ("rgb", "nir"))
    src = {"rgb": LF_RUNS / f"seed{seed}_rgb" / "results.csv", "ir": LF_RUNS / f"seed{seed}_nir" / "results.csv"} if lf \
        else {k: BASE_RES / f"results_{k}_stream.csv" for k in ("rgb", "ir")}
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    lo = 1.0
    for stream, color, label, dy in (("rgb", C_RGB, "RGB stream", 7), ("ir", C_NIR, "NIR stream", -12)):
        with open(src[stream]) as f:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        ep = np.array([int(r["epoch"]) for r in rows])
        m50 = np.array([float(r["metrics/mAP50(B)"]) for r in rows])
        m5095 = np.array([float(r["metrics/mAP50-95(B)"]) for r in rows])
        lo = min(lo, m50[2:].min() if len(m50) > 2 else m50.min())
        best = int(np.argmax(0.1 * m50 + 0.9 * m5095))  # Ultralytics best.pt fitness
        ax.plot(ep, m50, color=color, lw=1.4, label=label)
        ax.plot(ep[best], m50[best], "o", ms=5, color=color, mec="white", mew=1.2, zorder=3)
        ax.annotate(f"retained ckpt (ep. {ep[best]})", (ep[best], m50[best]), xytext=(0, dy),
                    textcoords="offset points", ha="center", fontsize=6.5, color=INK_2)
    ax.axvspan(60.5, 70.5, color=GRID, alpha=0.6, lw=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val.-scene mAP50" if lf else "Eval.-split mAP50")
    ax.set_xlim(0, 71)
    ymin = np.floor((lo - 0.02) * 20) / 20
    ax.set_ylim(ymin, ax.get_ylim()[1] + 0.02)
    ax.text(65.5, ax.get_ylim()[1] - 0.012, "mosaic off", ha="center", va="top", fontsize=6.5, color=INK_2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(0.86, 0.0))
    fig.savefig(FIG_DIR / "fig_training_curves.pdf")
    plt.close(fig)
    return lf


# ── Figure 2: per-condition best-IoU coverage ───────────────────────────────
def _per_image_best(pred, gt_b, gt_l):
    """Best same-class IoU for each GT box of one image (0 if no same-class prediction)."""
    b, _, l = pred
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    l = np.asarray(l)
    best = np.zeros(len(gt_b), np.float32)
    for c in np.unique(gt_l):
        g = gt_l == c
        p = b[l == c]
        if len(p):
            best[g] = miou.iou_matrix(gt_b[g], p).max(1)
    return gt_l, best


EVAL_CLASSES = None  # set in fig_coverage_conditions: classes with >= 50 test instances


def _coverage(per, idx):
    L = np.concatenate([per[i][0] for i in idx]) if len(idx) else np.zeros(0, int)
    B = np.concatenate([per[i][1] for i in idx]) if len(idx) else np.zeros(0)
    cls = [B[L == c].mean() for c in np.unique(L) if EVAL_CLASSES is None or c in EVAL_CLASSES]
    return float(np.mean(cls)) if cls else 0.0


def fig_coverage_conditions(samples, preds, n_boot=1000, min_inst=50):
    global EVAL_CLASSES
    counts = np.bincount(np.concatenate([sm[4] for sm in samples]), minlength=miou.NC)
    EVAL_CLASSES = {c for c in range(miou.NC) if counts[c] >= min_inst}
    conds = ["fog", "lowlight", "rain", "snow", "overall"]
    series = (("rgb", C_RGB, "RGB only", ""), ("ir", C_NIR, "NIR only", "////"),
              ("wbf_fused", C_FUSED, "WBF-fused", "\\\\\\\\"))
    per = {s: [_per_image_best(p, sm[3], sm[4]) for p, sm in zip(preds[s], samples)] for s, *_ in series}
    idx = {c: np.array([i for i, sm in enumerate(samples) if c == "overall" or sm[0] == c]) for c in conds}
    rng = np.random.default_rng(0)
    res = {}
    for s, *_ in series:
        for c in conds:
            v = _coverage(per[s], idx[c])
            bs = [_coverage(per[s], rng.choice(idx[c], len(idx[c]))) for _ in range(n_boot)]
            res[(s, c)] = (v, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    x = np.arange(len(conds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    plt.rcParams["hatch.linewidth"] = 0.5
    for i, (s, color, label, hatch) in enumerate(series):
        v = np.array([res[(s, c)][0] for c in conds])
        err = np.array([[v[k] - res[(s, c)][1], res[(s, c)][2] - v[k]] for k, c in enumerate(conds)]).T
        xs = x + (i - 1) * (w + 0.02)
        bars = ax.bar(xs, v, w, color=color, label=label, hatch=hatch, edgecolor="white", linewidth=0.6)
        ax.errorbar(xs, v, yerr=err, fmt="none", ecolor=INK_2, elinewidth=0.6, capsize=1.5)
        if s == "wbf_fused":
            for b, val, e in zip(bars, v, err[1]):
                ax.text(b.get_x() + b.get_width() / 2, val + e + 0.006, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.axvline(3.55, color=GRID, lw=0.8)
    ax.set_xticks(x, [f"{COND_LABEL[c]}\n(n={len(idx[c])})" for c in conds])
    ax.set_ylabel("Best-IoU coverage")
    ax.set_ylim(0.3, 0.82)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0, 1.1))
    fig.savefig(FIG_DIR / "fig_miou_conditions.pdf")
    plt.close(fig)
    return res


# ── Figure 3: confusion matrices ────────────────────────────────────────────
def confusion(samples, preds_stream):
    """Rows: GT class (+ last row: unmatched predictions); cols: predicted class + 'missed'. Counts."""
    cm = np.zeros((miou.NC + 1, miou.NC + 1), dtype=np.int64)
    for pred, (_, _, _, gt_b, gt_l) in zip(preds_stream, samples):
        pairs, missed, fp = match_any_class(pred, gt_b)
        labels = np.asarray(pred[2], dtype=np.int64)
        for g, p in pairs:
            cm[gt_l[g], labels[p]] += 1
        for g in missed:
            cm[gt_l[g], miou.NC] += 1
        for p in fp:
            cm[miou.NC, labels[p]] += 1
    return cm


def fig_confusion(samples, preds, stacked=False, name="fig_confusion.pdf"):
    cmaps = {s: confusion(samples, preds[s]) for s in ("rgb", "wbf_fused")}
    rows = [c for c in range(miou.NC) if cmaps["rgb"][c].sum() > 0]
    frac = {s: cm[rows] / cm[rows].sum(1, keepdims=True) for s, cm in cmaps.items()}
    grey = LinearSegmentedColormap.from_list("grey", ["#fcfcfb", "#b9b8b3"])
    cols = [c for c in range(miou.NC)
            if c in rows or any(frac[s][:, c].max() >= 0.005 for s in frac)] + [miou.NC]
    names = [SHORT[miou.NAMES[c]] for c in range(miou.NC)] + ["Missed"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

    fig, axes = plt.subplots(*((2, 1) if stacked else (1, 2)), figsize=(4.8, 5.6) if stacked else (7.16, 3.05),
                             constrained_layout=True)
    for ax, (s, title) in zip(axes, (("rgb", "(a) RGB stream only"), ("wbf_fused", "(b) Fused pipeline (WBF)"))):
        cm = cmaps[s][np.ix_(rows, cols)].astype(float)
        norm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                if norm[i, j] >= 0.005:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.55 else INK)
        fp = cmaps[s][miou.NC, cols[:-1]].astype(float)
        nr = len(rows)
        ax.imshow(np.append(fp, np.nan)[None, :] / max(fp.max(), 1), cmap=grey, vmin=0, vmax=1, aspect="auto",
                  extent=(-0.5, len(cols) - 0.5, nr + 0.5 + 0.9, nr + 0.5 - 0.1))
        for j, v in enumerate(fp):
            ax.text(j, nr + 0.9, f"{int(v)}", ha="center", va="center", fontsize=6, color=INK)
        ax.set_ylim(nr + 1.4, -0.5)
        ax.set_xticks(range(len(cols)), [names[c] for c in cols], rotation=40, ha="right")
        ax.set_yticks(list(range(nr)) + [nr + 0.9],
                      [f"{names[r]} ({int(cmaps[s][r].sum())})" for r in rows] + [f"False pos. ({int(cmaps[s][miou.NC, :miou.NC].sum())})"])
        ax.set_xlabel("Predicted class")
        ax.set_title(title)
        ax.axvline(len(cols) - 1.5, color="white", lw=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Ground-truth class (instances)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("Fraction of ground-truth row")
    cb.outline.set_visible(False)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    return cmaps


# ── Figure 4: modality comparison images ────────────────────────────────────
def _stretch(img):
    lo, hi = np.percentile(img, (1, 99.5))
    return np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def _draw(img, gt_b, pred, color_pred):
    H, W = img.shape[:2]
    out = img.copy()
    scale = np.array([W, H, W, H])
    t = max(2, W // 400)
    for b in gt_b * scale:
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 0), t)            # cyan (BGR)
    for b in np.asarray(pred[0]).reshape(-1, 4) * scale:
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color_pred, t)
    return out


def fig_modality_compare(samples, preds, conds=("snow", "lowlight")):
    tiles_rows = []
    for cond in conds:
        best, best_gain = None, -1
        for i, (c, _, _, gt_b, _) in enumerate(samples):
            if c != cond or not (6 <= len(gt_b) <= 25):
                continue
            tp = {s: len(match_any_class(preds[s][i], gt_b)[0]) for s in miou.STREAMS}
            gain = tp["wbf_fused"] - max(tp["rgb"], tp["ir"])
            if gain > best_gain:
                best, best_gain = i, gain
        _, rgb_p, nir_p, gt_b, _ = samples[best]
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        nir = cv2.imread(str(nir_p), cv2.IMREAD_UNCHANGED)
        nir = _stretch(nir if nir.ndim == 2 else nir[..., 0])
        nir = cv2.cvtColor(nir, cv2.COLOR_GRAY2BGR)
        row = []
        for s, base in (("rgb", rgb), ("ir", nir), ("wbf_fused", rgb)):
            tile = _draw(base, gt_b, preds[s][best], (0, 220, 0))
            tp = len(match_any_class(preds[s][best], gt_b)[0])
            tile = cv2.resize(tile, (800, int(800 * tile.shape[0] / tile.shape[1])))
            label = {"rgb": "RGB only", "ir": "NIR only", "wbf_fused": "Fused"}[s]
            txt = f"{COND_LABEL[cond]} | {label}: {tp}/{len(gt_b)} matched"
            cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(tile, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            row.append(tile)
        tiles_rows.append(np.hstack([row[0], np.full((row[0].shape[0], 8, 3), 255, np.uint8),
                                     row[1], np.full((row[0].shape[0], 8, 3), 255, np.uint8), row[2]]))
        print(f"  {cond}: {samples[best][1].relative_to(ROOT)} (fused gain {best_gain})")
    gap = np.full((8, tiles_rows[0].shape[1], 3), 255, np.uint8)
    grid = np.vstack([tiles_rows[0], gap, tiles_rows[1]])
    cv2.imwrite(str(FIG_DIR / "fig_modality_compare.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def fig_failure_cases(samples, preds, conds=("snow", "fog")):
    """Scenes with the LOWEST fused recall (>= 6 GT) per condition: worst-case examples."""
    tiles = []
    for cond in conds:
        worst, worst_r = None, 2.0
        for i, (c, _, _, gt_b, _) in enumerate(samples):
            if c != cond or len(gt_b) < 6:
                continue
            r = len(match_any_class(preds["wbf_fused"][i], gt_b)[0]) / len(gt_b)
            if r < worst_r:
                worst, worst_r = i, r
        _, rgb_p, _, gt_b, _ = samples[worst]
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        tile = _draw(rgb, gt_b, preds["wbf_fused"][worst], (0, 220, 0))
        tp = len(match_any_class(preds["wbf_fused"][worst], gt_b)[0])
        tile = cv2.resize(tile, (800, int(800 * tile.shape[0] / tile.shape[1])))
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(tile, f"{COND_LABEL[cond]} | Fused: {tp}/{len(gt_b)} matched (worst case)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
        print(f"  failure {cond}: {samples[worst][1].relative_to(ROOT)} recall {worst_r:.2f}")
    grid = np.hstack([tiles[0], np.full((tiles[0].shape[0], 8, 3), 255, np.uint8), tiles[1]])
    cv2.imwrite(str(FIG_DIR / "fig_failure_cases.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def fig_calibration(analysis_json, lncs=False):
    import json
    A = json.loads(Path(analysis_json).read_text())
    if lncs:
        fig, ax_d = plt.subplot_mosaic([["a", "c"], ["b", "b"]], figsize=(4.8, 4.1), constrained_layout=True)
        axes = [ax_d["a"], ax_d["b"], ax_d["c"]]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15), constrained_layout=True)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    for k, color, label, mk in (("rgb", C_RGB, "RGB", "o"), ("ir", C_NIR, "NIR", "s"), ("fused", C_FUSED, "Fused", "^")):
        cur = np.array(A["calibration"][k]["curve"])
        ax.plot(cur[:, 0], cur[:, 1], color=color, lw=1.4, marker=mk, ms=3.5,
                label=f"{label} (ECE {A['calibration'][k]['ece']:.3f})")
    ax.set_xlim(0.25, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean confidence"); ax.set_ylabel("Fraction correct (IoU$\\geq$0.5)")
    ax.set_title("(a) Reliability, detections $\\geq$0.25")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.grid(color=GRID, lw=0.5)
    ax = axes[1]
    g = A["wbf_grid"]
    ws = sorted({r["w_rgb"] for r in g}); ious = sorted({r["iou"] for r in g})
    M = np.array([[next(r["map50"] for r in g if r["w_rgb"] == w and r["iou"] == i) for w in ws] for i in ious])
    im = ax.imshow(M, cmap=LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP[1:]), aspect="auto", origin="lower")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            ax.text(b, a, f"{M[a, b]:.3f}", ha="center", va="center", fontsize=5.5,
                    color="white" if M[a, b] > M.min() + 0.6 * (M.max() - M.min()) else INK)
    ax.set_xticks(range(len(ws)), [f"{w:g}" for w in ws]); ax.set_yticks(range(len(ious)), [f"{i:g}" for i in ious])
    ax.set_xlabel("RGB weight (NIR = 1)"); ax.set_ylabel("WBF cluster IoU")
    ax.set_title("(b) Fused AP50 vs. WBF setting")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax = axes[2]
    cs = A["conf_sweep"]
    ax.plot([c["conf"] for c in cs], [c["rgb"] for c in cs], color=C_RGB, lw=1.4, marker="o", ms=3.5, label="RGB")
    ax.plot([c["conf"] for c in cs], [c["fused"] for c in cs], color=C_FUSED, lw=1.4, marker="^", ms=3.5, label="Fused")
    ax.set_xlabel("Per-stream confidence threshold"); ax.set_ylabel("AP50")
    ax.set_title("(c) Threshold sensitivity")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(color=GRID, lw=0.5)
    fig.savefig(FIG_DIR / ("fig_calibration_lncs.pdf" if lncs else "fig_calibration.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    style()
    print("training curves from leak-free runs:", fig_training_curves())
    samples, preds = get_predictions(args.device)
    cov = fig_coverage_conditions(samples, preds)
    for k, v in cov.items():
        print("  coverage", k, "%.4f [%.4f, %.4f]" % v)
    ajson = ROOT / "pipeline_output" / "analysis" / "analysis_results.json"
    if ajson.exists():
        fig_calibration(ajson)
        fig_calibration(ajson, lncs=True)
    cmaps = fig_confusion(samples, preds)
    fig_confusion(samples, preds, stacked=True, name="fig_confusion_lncs.pdf")
    for s, cm in cmaps.items():
        print(f"  {s}: unmatched predictions {int(cm[miou.NC].sum())}")
        cm = cm[:miou.NC]
        missed = cm[:, -1].sum() / cm.sum()
        correct = np.trace(cm[:, :-1]) / cm.sum()
        print(f"  {s}: correct-class {correct:.3f}  missed {missed:.3f}  "
              f"per-class missed " + ", ".join(f"{miou.NAMES[c]}={cm[c, -1] / cm[c].sum():.2f}"
                                               for c in range(miou.NC) if cm[c].sum()))
        vf, car, mc = 8, 3, 5
        print(f"    veh-fallback->car {cm[vf, car] / cm[vf].sum():.3f}  car->veh-fallback {cm[car, vf] / cm[car].sum():.3f}"
              f"  motorcycle->veh-fallback {cm[mc, vf] / cm[mc].sum():.3f}")
    fig_modality_compare(samples, preds)
    fig_failure_cases(samples, preds)
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
