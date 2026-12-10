#!/usr/bin/env python3
"""Figures for the IEEE manuscript (v7) that come from cached predictions; nothing is retrained.

  fig_cond_delta.pdf
      paired difference in mAP50 (NIR design minus the same detector on RGB) per condition, ten designs
  fig_qualitative.pdf
      one test image per condition on both datasets, seed 42, one jointly trained model per dataset scored on each band:
        IDD-AW (fog, low light, rain, snow): the selected model, YOLO26-l trained jointly on RGB and NIR, on RGB vs. on NIR
        RASMD (clear, rain, snow):           YOLO26-m trained jointly on RGB and SWIR (the largest RASMD joint model), on RGB vs. on SWIR
      (until 10 Oct 2026 this figure compared YOLO26-m on RGB with the ACM branch and with RGB+SWIR late fusion)

accuracy_vs_compute.pdf comes from github/scripts/make_figures.py.

Image choice for fig_qualitative is a fixed rule, not hand-picked: among the condition's test images with 4 to
20 vehicles (legible at print size), the image that is most typical of the condition, i.e. that minimises
|F1_RGB(image) - F1_RGB(condition)| + |dF1(image) - dF1(condition)|, with dF1 = F1_NIR (or F1_SWIR) - F1_RGB; ties go to more
vehicles. Panels are zoomed on the vehicles (wide crop); NIR and SWIR are contrast-stretched for display. Boxes are
drawn at each model's F1-optimal confidence on the validation scenes (the mAP threshold, 0.01, keeps too many
low-scoring boxes to show).

  cd manuscript && ~/miniconda3/envs/env/bin/python make_v7_figures.py
"""

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts" / "scripts"))
import miou  # noqa: E402
import pipeline_analysis as pa  # noqa: E402
import rasmd_eval as RE  # noqa: E402

FIG = HERE / "figures"
CACHE = ROOT / "pipeline_output" / "single_model" / "cache"
SUMMARY = json.loads((ROOT / "github" / "results" / "summary.json").read_text())
RASMD_RES = json.loads((ROOT / "pipeline_output" / "rasmd" / "rasmd_results.json").read_text())

C_4CH, C_ACM, C_JOINT = "#eb6834", "#1baf7a", "#6f6e6a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CONDS = ("fog", "lowlight", "rain", "snow")
COND_LABEL = {"fog": "Fog", "lowlight": "Low light", "rain": "Rain", "snow": "Snow", "clear": "Clear"}
GRID_C = np.round(np.arange(0.05, 0.951, 0.05), 2)


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


# ------------------------------------------------------------------ per-condition differences
DESIGNS = [("yolo26n", "4-channel"), ("yolo26n", "acm"), ("yolo26n", "joint (on RGB)"),
           ("yolo26s", "4-channel"), ("yolo26s", "acm"), ("yolo26s", "joint (on RGB)"),
           ("yolo26m", "4-channel"), ("yolo26m", "acm"), ("yolo26m", "joint (on RGB)"), ("rtdetr-l", "4-channel")]
COLOR = {"4-channel": C_4CH, "acm": C_ACM, "joint (on RGB)": C_JOINT}
MARKER = {"yolo26n": "o", "yolo26s": "s", "yolo26m": "^", "rtdetr-l": "D"}


def fig_cond_delta(name, size):
    pc = SUMMARY["per_condition_delta"]
    fig, ax = plt.subplots(figsize=size)
    offs = np.linspace(-0.33, 0.33, len(DESIGNS))
    for g, c in enumerate(CONDS):
        ax.axvspan(g - 0.45, g + 0.45, color="#f4f3ef", zorder=0, lw=0)
        above = 0
        for k, (arch, design) in enumerate(DESIGNS):
            d = pc[f"{arch}|{design}"][c]; m, (lo, hi) = d["mean"], d["ci95"]
            sig = lo > 0 or hi < 0; above += m > 0
            ax.plot(g + offs[k], m, MARKER[arch], ms=5.2, color=COLOR[design], mec=COLOR[design], mew=1.0,
                    mfc=COLOR[design] if sig else "white", zorder=3)
        ax.text(g, 0.0395, f"{above}/10 above 0", ha="center", va="top", fontsize=6.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.set_xlim(-0.5, len(CONDS) - 0.5); ax.set_ylim(-0.042, 0.042)
    ax.set_xticks(range(len(CONDS)), [COND_LABEL[c] for c in CONDS])
    ax.set_ylabel(r"$\Delta$ mAP50 vs. same detector on RGB")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    h = [Line2D([], [], color=COLOR[d], marker="s", ls="none", ms=5, label=lab)
         for d, lab in (("4-channel", "4-channel"), ("acm", "ACM"), ("joint (on RGB)", "Joint (on RGB)"))]
    h += [Line2D([], [], color=INK2, marker=MARKER[a], ls="none", ms=4.5, mfc="white", label=lab)
          for a, lab in (("yolo26n", "YOLO26-n"), ("yolo26s", "YOLO26-s"), ("yolo26m", "YOLO26-m"), ("rtdetr-l", "RT-DETR-L"))]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4,
              frameon=False, handletextpad=0.3, columnspacing=0.9)
    fig.savefig(FIG / name); plt.close(fig)


# ------------------------------------------------------------------ matching, F1, operating points
def match(pred, gt_b, gt_l, thr=0.5):
    """Class-aware greedy matching as in the paper's evaluation; returns (tp flags per det, matched flags per GT)."""
    b, s, l = (np.asarray(x) for x in pred)
    b = b.reshape(-1, 4)
    tp = np.zeros(len(s), bool); used = np.zeros(len(gt_b), bool)
    for c in np.unique(l):
        di = np.where(l == c)[0]; di = di[np.argsort(-s[di], kind="mergesort")]
        gi = np.where(gt_l == c)[0]
        if len(gi) == 0:
            continue
        ious = miou.iou_matrix(b[di], gt_b[gi])
        for r, d in enumerate(di):
            cand = np.where(used[gi], -1, ious[r]); j = int(cand.argmax())
            if cand[j] >= thr:
                used[gi[j]] = True; tp[d] = True
    return tp, used


def counts(pred, s):
    tp, used = match(pred, s["boxes"], s["labels"])
    return int(tp.sum()), int((~tp).sum()), int((~used).sum())


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def f1_conf(P, S):
    """F1-optimal confidence on the validation scenes (display operating point)."""
    assert len(P) == len(S), (len(P), len(S))
    return float(max(GRID_C, key=lambda c: f1(*np.array([counts(pa.threshold(p, c), s) for p, s in zip(P, S)]).sum(0))))


def typical(conds, S, P_base, P_fus):
    """Fixed rule: per condition, the image closest to the condition's pooled F1 and pooled F1 difference."""
    chosen = {}
    for c in conds:
        idx = [i for i, s in enumerate(S) if s["cond"] == c]
        pb = f1(*np.array([counts(P_base[i], S[i]) for i in idx]).sum(0))
        pf = f1(*np.array([counts(P_fus[i], S[i]) for i in idx]).sum(0))
        cand = []
        for i in idx:
            if not 4 <= len(S[i]["labels"]) <= 20:
                continue
            fr = f1(*counts(P_base[i], S[i])); d = f1(*counts(P_fus[i], S[i])) - fr
            cand.append((abs(fr - pb) + abs(d - (pf - pb)), -len(S[i]["labels"]), i))
        chosen[c] = sorted(cand)[0][2]
        print(f"  {c}: pooled F1 base {pb:.3f} fusion {pf:.3f}; image {Path(S[chosen[c]]['rgb']).name} "
              f"with {len(S[chosen[c]]['labels'])} vehicles")
    return chosen


# ------------------------------------------------------------------ IDD-AW: the selected joint model on RGB and on NIR
SELECTED = "yolo26l_joint_seed42"


def iddaw():
    test = pa.load_samples()
    val = pa.load_samples((ROOT / ".cache" / "scene_split" / "rgb" / "val", ROOT / ".cache" / "scene_split" / "nir" / "val"))
    out = {}
    for mode in ("rgb", "nir"):
        c = f1_conf(pickle.loads((CACHE / f"{SELECTED}_val_{mode}.pkl").read_bytes()), val)
        out[mode] = [pa.threshold(p, c) for p in pickle.loads((CACHE / f"{SELECTED}_test_{mode}.pkl").read_bytes())]
        print(f"IDD-AW {SELECTED} on {mode}: display confidence {c}")
    rows = (out["rgb"], out["nir"])
    print("IDD-AW images:")
    chosen = typical(CONDS, test, *rows)
    return test, rows, chosen, ("rgb", "nir")


# ------------------------------------------------------------------ RASMD: the joint YOLO26-m on RGB and on SWIR
def rasmd_samples(split):
    out = []
    for s in RE.samples(RE.SETS["ours"][0], split):
        w, h = s["w"], s["h"]
        b = np.array([[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in s["boxes"]], np.float32).reshape(-1, 4)
        out.append(dict(cond=s["cond"], rgb=s["rgb"], swir=s["swir"], boxes=b, labels=np.asarray(s["labels"], np.int64)))
    return out


def rasmd():
    val, test = rasmd_samples("val"), rasmd_samples("test")
    load = lambda tag, split, mode: pickle.loads((RE.CACHE / f"ours_{tag}_{split}_{mode}.pkl").read_bytes())
    rows = []
    for mode in ("rgb", "swir"):
        c = f1_conf(load("yolo26m_joint_seed42", "val", mode), val)
        rows.append([pa.threshold(p, c) for p in load("yolo26m_joint_seed42", "test", mode)])
        print(f"RASMD yolo26m_joint_seed42 on {mode}: display confidence {c}")
    print("RASMD images:")
    chosen = typical(("clear", "rain", "snow"), test, *rows)
    return test, rows, chosen, ("rgb", "swir")


# ------------------------------------------------------------------ drawing
def draw(img, pred, s):
    H, W = img.shape[:2]; sc = np.array([W, H, W, H]); t = max(4, W // 220)
    tp, used = match(pred, s["boxes"], s["labels"]); out = img.copy()
    for k, gb in enumerate(s["boxes"] * sc):
        if not used[k]:
            x1, y1, x2, y2 = gb.astype(int); cv2.rectangle(out, (x1, y1), (x2, y2), (0, 215, 255), t)
    for k, b in enumerate(np.asarray(pred[0]).reshape(-1, 4) * sc):
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0) if tp[k] else (0, 0, 255), t)
    return out


def band(img, boxes, aspect, min_w=0.5, pad=0.12):
    """Crop of the given height/width ratio around the vehicles (union of ground-truth boxes plus a margin)."""
    H, W = img.shape[:2]
    if len(boxes):
        x1, y1 = boxes[:, 0].min() * W, boxes[:, 1].min() * H; x2, y2 = boxes[:, 2].max() * W, boxes[:, 3].max() * H
    else:
        x1, y1, x2, y2 = 0, 0, W, H
    w = max((x2 - x1) * (1 + 2 * pad), (y2 - y1) * (1 + 2 * pad) / aspect, min_w * W); w = min(w, W, H / aspect)
    h = w * aspect; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    xa = int(np.clip(cx - w / 2, 0, W - w)); ya = int(np.clip(cy - h / 2, 0, H - h))
    return img[ya:ya + int(h), xa:xa + int(w)]


def stretch(img):
    g = img[..., 0] if img.ndim == 3 else img
    lo, hi = np.percentile(g, (1, 99.5)); g = np.clip((g.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255)
    return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def panels(data, aspect):
    S, rows, chosen, (m0, m1) = data
    out = []
    for r, (P, mode) in enumerate(zip(rows, (m0, m1))):
        row = []
        for c, i in chosen.items():
            s = S[i]
            base = cv2.imread(str(s[mode]), cv2.IMREAD_COLOR if mode == "rgb" else cv2.IMREAD_UNCHANGED)
            if mode != "rgb":
                base = stretch(base)
            im = band(draw(base, P[i], s), s["boxes"], aspect)
            im = cv2.resize(im, (1000, int(1000 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
            tp, fp, fn = counts(P[i], s)
            row.append((c, im[:, :, ::-1], f"{tp}/{tp + fn} found, {fp} FP"))
        out.append(row)
    return out


def fig_qualitative(name="fig_qualitative.pdf", width=7.16):
    A, B = 0.36, 0.30                       # crop aspect (height/width) of the IDD-AW and RASMD panels
    pa_, pb_ = panels(iddaw(), A), panels(rasmd(), B)
    left, gap, title_h, block_gap = 0.55, 0.03, 0.2, 0.12
    wa = (width - left - 3 * gap) / 4; wb = (width - left - 2 * gap) / 3
    ha, hb = wa * A, wb * B
    heights = [title_h + ha, title_h + ha, block_gap + title_h + hb, title_h + hb]
    H = sum(heights) + 0.05
    fig = plt.figure(figsize=(width, H))
    labels = ("IDD-AW\nRGB", "IDD-AW\nNIR", "RASMD\nRGB", "RASMD\nSWIR")
    y = H
    for r, (row, wcell, hcell) in enumerate(((pa_[0], wa, ha), (pa_[1], wa, ha), (pb_[0], wb, hb), (pb_[1], wb, hb))):
        y -= heights[r]
        for k, (c, im, txt) in enumerate(row):
            ax = fig.add_axes([(left + k * (wcell + gap)) / width, y / H, wcell / width, hcell / H])
            ax.imshow(im, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            first = r in (0, 2)
            ax.set_title((f"{COND_LABEL[c]}: " if first else "") + txt, fontsize=6.5, pad=1.5)
        fig.text(0.005, (y + hcell / 2) / H, labels[r], fontsize=6.5, va="center", ha="left", linespacing=1.0)
    fig.savefig(FIG / name, dpi=300, bbox_inches=None, pad_inches=0); plt.close(fig)


def main():
    style()
    fig_cond_delta("fig_cond_delta.pdf", (3.45, 2.05))
    fig_qualitative()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
