#!/usr/bin/env python3
"""
Box mIoU comparison: baseline vs best fine-tuned RT-DETR (RGB / NIR / WBF-fused).

Models
  baseline   : best_model_eval/experiments/baseline/weights/{rgb,ir}_stream_best.pt
  fine-tuned : best_model_eval/<experiment>/rtdetr_{rgb,ir}_stream/weights/best.pt
               --finetuned auto (default) picks the experiment with the highest
               mAP50 in its final_results.csv; pass a name (e.g. experiment8) to
               force one, or "all" to evaluate every experiment.

Inference recipe is identical to evaluate_all_stages.evaluate_stage3_rtdetr():
per-stream predict(conf=0.25), WBF weights=[1.0 rgb, 1.5 ir], iou_thr=0.5.

Metrics (per stream × condition, plus per class), IoU computed class-aware:
  mIoU          : class-averaged mean over GT boxes of the best IoU with any
                  same-class prediction (0 if the GT is missed). Penalises misses.
  mIoU_matched  : mean IoU of true-positive pairs (greedy one-to-one matching by
                  score, same class, IoU >= --match-iou). Localisation quality only.
  P / R / F1    : at the same one-to-one matching.

Outputs (in --out-dir, default pipeline_output/miou):
  miou_summary.csv, miou_per_class.csv, miou_report.txt

Usage:
  ~/miniconda3/envs/env/bin/python scripts/scripts/miou.py --device 0
  ~/miniconda3/envs/env/bin/python scripts/scripts/miou.py --finetuned all
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
EVAL_ROOT    = PROJECT_ROOT / "best_model_eval"
BASELINE_DIR = EVAL_ROOT / "experiments" / "baseline" / "weights"
OUT_DIR      = PROJECT_ROOT / "pipeline_output" / "miou"

CONDITIONS = ["fog", "lowlight", "rain", "snow"]
NC = 9
NAMES = ["autorickshaw", "bicycle", "bus", "car", "caravan",
         "motorcycle", "trailer", "truck", "vehicle_fallback"]
STREAMS = ["rgb", "ir", "wbf_fused"]

WBF_CONF    = 0.25
WBF_WEIGHTS = [1.0, 1.5]
WBF_IOU     = 0.5
EVAL_CLASSES = None  # class ids averaged in the class-mean; None = every class present


# ── Model discovery ─────────────────────────────────────────────────────────
def experiment_ckpts(exp_dir: Path):
    return (exp_dir / "rtdetr_rgb_stream" / "weights" / "best.pt",
            exp_dir / "rtdetr_ir_stream" / "weights" / "best.pt")


def list_experiments():
    """Return [(name, map50_from_final_results_or_None)] for experiments with both ckpts."""
    exps = []
    for d in sorted(EVAL_ROOT.glob("experiment*")):
        rgb, ir = experiment_ckpts(d)
        if not (rgb.exists() and ir.exists()):
            continue
        map50 = None
        res = d / "final_results.csv"
        if res.exists():
            with open(res) as f:
                row = next(csv.DictReader(f), None)
            if row and row.get("mAP50"):
                map50 = float(row["mAP50"])
        exps.append((d.name, map50))
    return exps


def resolve_models(finetuned: str):
    models = [("baseline", BASELINE_DIR / "rgb_stream_best.pt", BASELINE_DIR / "ir_stream_best.pt")]
    exps = list_experiments()
    if not exps:
        sys.exit(f"No fine-tuned experiments with rgb/ir best.pt found under {EVAL_ROOT}")

    if finetuned == "all":
        chosen = [name for name, _ in exps]
    elif finetuned == "auto":
        scored = [(m, n) for n, m in exps if m is not None]
        if not scored:
            sys.exit("--finetuned auto: no experiment has a final_results.csv with mAP50")
        best_map, best_name = max(scored)
        print(f"Auto-selected fine-tuned model: {best_name} (final_results.csv mAP50={best_map:.4f})")
        chosen = [best_name]
    else:
        if finetuned not in {n for n, _ in exps}:
            sys.exit(f"Unknown experiment '{finetuned}'. Available: {', '.join(n for n, _ in exps)}")
        chosen = [finetuned]

    for name in chosen:
        rgb, ir = experiment_ckpts(EVAL_ROOT / name)
        models.append((name, rgb, ir))
    for name, rgb, ir in models:
        for p in (rgb, ir):
            if not p.exists():
                sys.exit(f"Missing checkpoint for {name}: {p}")
    return models


# ── Data ────────────────────────────────────────────────────────────────────
def load_test_samples():
    """[(condition, rgb_path, nir_path, gt_boxes_norm_xyxy, gt_labels)] over the test split."""
    samples = []
    for cond in CONDITIONS:
        img_base = DATASET_ROOT / "rgb" / "test" / cond / "image"
        lbl_base = DATASET_ROOT / "rgb" / "test" / cond / "labels"
        nir_base = DATASET_ROOT / "nir" / "test" / cond / "image"
        for img_path in sorted(img_base.glob("*/*.png")):
            rel = img_path.relative_to(img_base)
            lbl_path = (lbl_base / rel).with_suffix(".txt")
            boxes, labels = [], []
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls, cx, cy, w, h = map(float, parts[:5])
                    boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                    labels.append(int(cls))
            samples.append((
                cond, img_path, nir_base / rel,
                np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                np.asarray(labels, dtype=np.int64),
            ))
    if not samples:
        sys.exit(f"No test images found under {DATASET_ROOT}/rgb/test")
    return samples


# ── Inference ───────────────────────────────────────────────────────────────
def _extract(result, H, W):
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
    xyxy = result.boxes.xyxy.cpu().numpy()
    return (xyxy / np.array([W, H, W, H]),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(np.int64))


def predict_all(rgb_ckpt, ir_ckpt, samples, device):
    """Return {stream: [(boxes_norm, scores, labels) per sample]}."""
    import torch
    from ultralytics import RTDETR

    rgb_model, ir_model = RTDETR(str(rgb_ckpt)), RTDETR(str(ir_ckpt))
    preds = {s: [] for s in STREAMS}
    for i, (_, rgb_path, nir_path, _, _) in enumerate(samples, 1):
        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        H, W = rgb_bgr.shape[:2]
        nir_bgr = cv2.imread(str(nir_path), cv2.IMREAD_COLOR) if nir_path.exists() else rgb_bgr

        r = _extract(rgb_model.predict(rgb_bgr, conf=WBF_CONF, verbose=False, device=device)[0], H, W)
        n = _extract(ir_model.predict(nir_bgr, conf=WBF_CONF, verbose=False, device=device)[0], H, W)
        f = weighted_box_fusion([r[0], n[0]], [r[1], n[1]], [r[2], n[2]],
                                weights=WBF_WEIGHTS, iou_thr=WBF_IOU)
        preds["rgb"].append(r)
        preds["ir"].append(n)
        preds["wbf_fused"].append(f)
        if i % 100 == 0:
            print(f"    {i}/{len(samples)} images")

    del rgb_model, ir_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


# ── IoU metrics ─────────────────────────────────────────────────────────────
def iou_matrix(a, b):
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


class IoUAccumulator:
    """Collects per-class GT best-IoUs, matched-pair IoUs and TP/FP/FN counts."""

    def __init__(self):
        self.gt_best = [[] for _ in range(NC)]   # best IoU per GT box
        self.tp_iou  = [[] for _ in range(NC)]   # IoU of each true-positive pair
        self.fp = np.zeros(NC, dtype=np.int64)

    def add(self, pred, gt_boxes, gt_labels, match_iou):
        p_boxes, p_scores, p_labels = pred
        p_boxes = np.asarray(p_boxes, dtype=np.float32).reshape(-1, 4)
        p_labels = np.asarray(p_labels, dtype=np.int64)
        p_scores = np.asarray(p_scores, dtype=np.float32)
        for c in range(NC):
            g = gt_boxes[gt_labels == c]
            pm = p_labels == c
            p = p_boxes[pm]
            p = p[np.argsort(-p_scores[pm])]
            ious = iou_matrix(g, p)
            if len(g):
                self.gt_best[c].extend(ious.max(1) if len(p) else np.zeros(len(g)))
            # greedy one-to-one matching, highest score first
            taken = np.zeros(len(g), dtype=bool)
            for j in range(len(p)):
                if len(g) == 0:
                    self.fp[c] += 1
                    continue
                cand = np.where(taken, -1.0, ious[:, j])
                k = int(cand.argmax())
                if cand[k] >= match_iou:
                    taken[k] = True
                    self.tp_iou[c].append(float(cand[k]))
                else:
                    self.fp[c] += 1

    def per_class(self):
        rows = []
        for c in range(NC):
            n_gt, tp = len(self.gt_best[c]), len(self.tp_iou[c])
            rows.append({
                "class": NAMES[c], "n_gt": n_gt, "tp": tp,
                "fp": int(self.fp[c]), "fn": n_gt - tp,
                "miou": float(np.mean(self.gt_best[c])) if n_gt else float("nan"),
                "miou_matched": float(np.mean(self.tp_iou[c])) if tp else float("nan"),
            })
        return rows

    def summary(self):
        cls = self.per_class()
        present = [r for i, r in enumerate(cls) if r["n_gt"] > 0 and (EVAL_CLASSES is None or i in EVAL_CLASSES)]
        tp = sum(r["tp"] for r in cls)
        fp = sum(r["fp"] for r in cls)
        fn = sum(r["fn"] for r in cls)
        all_gt = np.concatenate([np.asarray(x) for x in self.gt_best if len(x)] or [np.zeros(0)])
        all_tp = np.concatenate([np.asarray(x) for x in self.tp_iou if len(x)] or [np.zeros(0)])
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {
            "miou": float(np.mean([x["miou"] for x in present])) if present else 0.0,
            "miou_instance": float(all_gt.mean()) if len(all_gt) else 0.0,
            "miou_matched": float(all_tp.mean()) if len(all_tp) else 0.0,
            "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "n_gt": int(len(all_gt)), "tp": tp, "fp": fp, "fn": fn,
        }


def evaluate(preds, samples, match_iou):
    """Return {stream: {condition|'overall': IoUAccumulator}}."""
    out = {}
    for stream in STREAMS:
        accs = {c: IoUAccumulator() for c in CONDITIONS + ["overall"]}
        for pred, (cond, _, _, gt_b, gt_l) in zip(preds[stream], samples):
            accs[cond].add(pred, gt_b, gt_l, match_iou)
            accs["overall"].add(pred, gt_b, gt_l, match_iou)
        out[stream] = accs
    return out


# ── Reporting ───────────────────────────────────────────────────────────────
SUMMARY_FIELDS = ["model", "stream", "condition", "miou", "miou_instance", "miou_matched",
                  "precision", "recall", "f1", "n_gt", "tp", "fp", "fn"]
CLASS_FIELDS = ["model", "stream", "class", "n_gt", "tp", "fp", "fn", "miou", "miou_matched"]


def build_report(results, match_iou):
    lines = []
    w = lines.append
    w("Box mIoU — baseline vs fine-tuned RT-DETR (test split, 475 images)")
    w(f"conf={WBF_CONF}  WBF weights={WBF_WEIGHTS} iou_thr={WBF_IOU}  TP match IoU>={match_iou}")
    w("mIoU = class-mean of each GT's best same-class IoU (misses count as 0)")
    w("mIoU_matched = mean IoU of true-positive pairs only")
    w("")

    for stream in STREAMS:
        w(f"=== {stream} ===")
        header = f"{'model':34s} " + " ".join(f"{c:>9s}" for c in CONDITIONS + ["OVERALL"])
        header += f" {'mIoU_match':>10s} {'P':>6s} {'R':>6s} {'F1':>6s}"
        w(header)
        w("-" * len(header))
        for model, accs in results.items():
            s = {c: accs[stream][c].summary() for c in CONDITIONS + ["overall"]}
            o = s["overall"]
            w(f"{model:34s} " + " ".join(f"{s[c]['miou']:9.4f}" for c in CONDITIONS + ["overall"])
              + f" {o['miou_matched']:10.4f} {o['precision']:6.3f} {o['recall']:6.3f} {o['f1']:6.3f}")
        w("")

    models = list(results)
    base = results[models[0]]
    ft_scores = {m: results[m]["wbf_fused"]["overall"].summary()["miou"] for m in models[1:]}
    best = max(ft_scores, key=ft_scores.get)
    w(f"=== Overall mIoU delta: {best} vs {models[0]} ===")
    for stream in STREAMS:
        b = base[stream]["overall"].summary()
        f = results[best][stream]["overall"].summary()
        w(f"{stream:10s} mIoU {b['miou']:.4f} -> {f['miou']:.4f} ({f['miou'] - b['miou']:+.4f})   "
          f"mIoU_matched {b['miou_matched']:.4f} -> {f['miou_matched']:.4f} "
          f"({f['miou_matched'] - b['miou_matched']:+.4f})")
    if len(ft_scores) > 1:
        w("")
        w("Fine-tuned ranking by WBF-fused overall mIoU:")
        for m in sorted(ft_scores, key=ft_scores.get, reverse=True):
            w(f"  {m:34s} {ft_scores[m]:.4f}")

    w("")
    w("=== Per-class mIoU (wbf_fused, overall) ===")
    header = f"{'class':18s} {'n_gt':>5s} " + " ".join(f"{m:>26s}" for m in models)
    w(header)
    w("-" * len(header))
    per_cls = {m: results[m]["wbf_fused"]["overall"].per_class() for m in models}
    for c in range(NC):
        w(f"{NAMES[c]:18s} {per_cls[models[0]][c]['n_gt']:5d} "
          + " ".join(f"{per_cls[m][c]['miou']:26.4f}" for m in models))
    return "\n".join(lines)


def write_outputs(results, out_dir, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "miou_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        wr.writeheader()
        for model, accs in results.items():
            for stream in STREAMS:
                for cond in CONDITIONS + ["overall"]:
                    s = accs[stream][cond].summary()
                    wr.writerow({"model": model, "stream": stream, "condition": cond,
                                 **{k: round(v, 6) if isinstance(v, float) else v for k, v in s.items()}})
    with open(out_dir / "miou_per_class.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CLASS_FIELDS)
        wr.writeheader()
        for model, accs in results.items():
            for stream in STREAMS:
                for row in accs[stream]["overall"].per_class():
                    wr.writerow({"model": model, "stream": stream,
                                 **{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}})
    (out_dir / "miou_report.txt").write_text(report + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0", help="CUDA index or 'cpu'")
    ap.add_argument("--finetuned", default="auto",
                    help="'auto' (best final_results.csv mAP50), 'all', or an experiment dir name")
    ap.add_argument("--match-iou", type=float, default=0.5, help="IoU threshold for a true positive")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--min-class-instances", type=int, default=0,
                    help="average the class-mean only over classes with at least this many test instances")
    ap.add_argument("--wbf-weights", type=float, nargs=2, default=WBF_WEIGHTS, metavar=("RGB", "NIR"),
                    help="WBF stream weights (default 1.0 1.5 = training-script recipe; 1.5 1.0 = tuned pipeline)")
    return ap.parse_args()


def main():
    global WBF_WEIGHTS
    args = parse_args()
    WBF_WEIGHTS = list(args.wbf_weights)
    models = resolve_models(args.finetuned)
    samples = load_test_samples()
    global EVAL_CLASSES
    if args.min_class_instances > 0:
        counts = np.bincount(np.concatenate([s[4] for s in samples]), minlength=NC)
        EVAL_CLASSES = {c for c in range(NC) if counts[c] >= args.min_class_instances}
        print("class-mean over:", [NAMES[c] for c in sorted(EVAL_CLASSES)])
    print(f"Test images: {len(samples)}   Output: {args.out_dir}")

    results = {}
    for name, rgb_ckpt, ir_ckpt in models:
        label = name if name == "baseline" else f"{name} (fine-tuned)"
        print(f"\n[{label}] rgb={rgb_ckpt.relative_to(PROJECT_ROOT)}  ir={ir_ckpt.relative_to(PROJECT_ROOT)}")
        t0 = time.time()
        preds = predict_all(rgb_ckpt, ir_ckpt, samples, args.device)
        results[label] = evaluate(preds, samples, args.match_iou)
        o = results[label]["wbf_fused"]["overall"].summary()
        print(f"    wbf_fused mIoU={o['miou']:.4f}  mIoU_matched={o['miou_matched']:.4f}  ({time.time() - t0:.0f}s)")

    report = build_report(results, args.match_iou)
    write_outputs(results, args.out_dir, report)
    print("\n" + report)
    print(f"\nSaved: {args.out_dir}/miou_summary.csv, miou_per_class.csv, miou_report.txt")


if __name__ == "__main__":
    main()
