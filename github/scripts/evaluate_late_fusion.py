#!/usr/bin/env python3
"""Step 5: leakage-free evaluation of the two-stream late-fusion reference pipeline.

Uses the runs rtdetr-l_rgb_seed<s> and rtdetr-l_nir_seed<s> (train them with scripts/train.py
or configs/experiments/late_fusion.txt). For each seed, on the validation scenes only:
choose the WBF RGB weight, cluster IoU and confidence threshold for the fused output, each
single stream's own threshold, and a per-stream temperature; then score the test images
once. Aggregates: mean and s.d. over seeds, paired fused-minus-RGB t-interval, and pooled
image and scene bootstrap intervals. Output: <work>/results/late_fusion_results.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import metrics, paths  # noqa: E402
from rgbnir_det.constants import CONDITIONS, CONF_GRID, SEEDS, WBF_IOU_GRID, WBF_W_GRID  # noqa: E402
from rgbnir_det.data import load_samples  # noqa: E402
from rgbnir_det.inference import load_model, predict_samples  # noqa: E402
from rgbnir_det.wbf import weighted_box_fusion  # noqa: E402

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
DEV_W, DEV_IOU, DEV_CONF = (1.5, 1.0), 0.5, 0.25  # settings of the earlier development study, for reference


def fuse(raw, w, iou, conf, temps=None):
    out = []
    for r, n in zip(raw["rgb"], raw["nir"]):
        r, n = metrics.threshold(r, conf), metrics.threshold(n, conf)
        rs, ns = (r[1], n[1]) if temps is None else (metrics.temp_scale(r[1], temps[0]), metrics.temp_scale(n[1], temps[1]))
        out.append(weighted_box_fusion([r[0], n[0]], [rs, ns], [r[2], n[2]], weights=list(w), iou_thr=iou))
    return out


def score(preds, samples):
    m = metrics.coco_eval(preds, samples, per_class=True)
    m.update(metrics.prf1(preds, samples))
    m["per_condition"] = {c: metrics.coco_eval(preds, samples, [i for i, s in enumerate(samples) if s["cond"] == c]) for c in CONDITIONS}
    return m


def raw_for(seed, split, samples, device, suffix):
    raw = {}
    for mod in ("rgb", "nir"):
        run = paths.runs_dir() / f"rtdetr-l_{mod}_seed{seed}" / "weights" / "best.pt"
        model = load_model(run, "rtdetr-l")
        raw[mod] = predict_samples(model, samples, mod, f"rtdetr-l_{mod}_seed{seed}_{split}_{mod}{suffix}", device)
        del model
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=None, help="first N images per split only (quick check)")
    args = ap.parse_args()
    paths.configure_from_args(args)
    val, test = load_samples("val", args.limit), load_samples("test", args.limit)
    suffix = f"_n{args.limit}" if args.limit else ""
    R, per_seed = {"n_val": len(val), "n_test": len(test), "seeds": {}}, {}
    for seed in SEEDS:
        if not all((paths.runs_dir() / f"rtdetr-l_{m}_seed{seed}" / "weights" / "best.pt").exists() for m in ("rgb", "nir")):
            print(f"seed {seed}: rtdetr-l_rgb / rtdetr-l_nir runs missing, skipped")
            continue
        raw_v, raw_t = raw_for(seed, "val", val, args.device, suffix), raw_for(seed, "test", test, args.device, suffix)
        vidx = np.arange(len(val))
        grid = [{"conf": cf, "w_rgb": w, "iou": iou, "val_map50": metrics.fast_ap50(metrics.precompute(fuse(raw_v, (w, 1.0), iou, cf), val), vidx)}
                for cf in CONF_GRID for w in WBF_W_GRID for iou in WBF_IOU_GRID]
        best = max(grid, key=lambda g: g["val_map50"])
        own = {k: max(((cf, metrics.fast_ap50(metrics.precompute([metrics.threshold(p, cf) for p in raw_v[k]], val), vidx))
                       for cf in CONF_GRID), key=lambda t: t[1])[0] for k in ("rgb", "nir")}
        temps = [metrics.fit_temperature(*metrics.calib_data([metrics.threshold(p, best["conf"]) for p in raw_v[k]], val))
                 for k in ("rgb", "nir")]
        cf = best["conf"]
        preds = {
            "rgb": [metrics.threshold(p, own["rgb"]) for p in raw_t["rgb"]],
            "nir": [metrics.threshold(p, own["nir"]) for p in raw_t["nir"]],
            "rgb_at_fused_conf": [metrics.threshold(p, cf) for p in raw_t["rgb"]],
            "rgb_dev_conf": [metrics.threshold(p, DEV_CONF) for p in raw_t["rgb"]],
            "fused_val_tuned": fuse(raw_t, (best["w_rgb"], 1.0), best["iou"], cf),
            "fused_dev_setting": fuse(raw_t, DEV_W, DEV_IOU, DEV_CONF),
            "fused_calibrated": fuse(raw_t, (best["w_rgb"], 1.0), best["iou"], cf, temps=temps),
        }
        res = {k: score(v, test) for k, v in preds.items()}
        cal = {}
        for i, k in enumerate(("rgb", "nir")):
            s, c = metrics.calib_data([metrics.threshold(p, cf) for p in raw_t[k]], test)
            cal[k] = {"ece_raw": metrics.ece(s, c, lo=cf), "ece_temp": metrics.ece(metrics.temp_scale(s, temps[i]), c), "temperature": temps[i]}
        R["seeds"][seed] = {"selected": best, "own_conf": own, "val_grid": grid, "test": res, "calibration": cal}
        per_seed[seed] = {k: metrics.precompute(preds[k], test) for k in ("rgb", "fused_val_tuned")}
        print(f"seed {seed}: selected {best}; test mAP50 rgb={res['rgb']['map50']:.4f} nir={res['nir']['map50']:.4f} "
              f"fused={res['fused_val_tuned']['map50']:.4f}", flush=True)

    seeds = list(R["seeds"])
    agg = {}
    for k in ("rgb", "nir", "rgb_at_fused_conf", "rgb_dev_conf", "fused_val_tuned", "fused_dev_setting", "fused_calibrated"):
        for m in ("map50", "map50_95", "precision", "recall", "f1"):
            v = np.array([R["seeds"][s]["test"][k][m] for s in seeds])
            agg[f"{k}.{m}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    if len(seeds) > 1:
        d = np.array([R["seeds"][s]["test"]["fused_val_tuned"]["map50"] - R["seeds"][s]["test"]["rgb"]["map50"] for s in seeds])
        h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
        agg["paired_delta_map50"] = {"values": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                                     "ci95": [float(d.mean() - h), float(d.mean() + h)]}
    if seeds:
        rng = np.random.default_rng(0)
        groups = {}
        for i, s in enumerate(test):
            groups.setdefault(s["scene"], []).append(i)
        keys = list(groups)
        for mode in ("image", "scene"):
            ds = []
            for _ in range(2000):
                idx = (rng.integers(0, len(test), len(test)) if mode == "image"
                       else np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]))
                ds.append(np.mean([metrics.fast_ap50(per_seed[s]["fused_val_tuned"], idx) - metrics.fast_ap50(per_seed[s]["rgb"], idx)
                                   for s in seeds]))
            ds = np.array(ds)
            agg[f"bootstrap_{mode}"] = {"ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "p_le_0": float((ds <= 0).mean())}
    R["aggregate"] = agg
    out = paths.results_dir() / "late_fusion_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
