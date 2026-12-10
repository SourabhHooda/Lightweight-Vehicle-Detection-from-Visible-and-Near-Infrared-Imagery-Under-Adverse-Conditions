#!/usr/bin/env python3
"""
Leakage-free evaluation of the retrained RT-DETR + WBF pipeline.

For each seed (streams trained by train_leakfree_rtdetr.py on scene-disjoint
train scenes, best.pt selected on held-out val scenes):
  1. predict on val (431 images) and test (475 images, IDD-AW validation split)
  2. choose WBF stream weight, cluster IoU, and confidence threshold on VAL only
  3. fit a per-stream temperature on VAL only
  4. evaluate once on TEST: RGB, NIR, fused (val-tuned), fused (development-tuned
     1.5:1.0 / 0.5 / 0.25, for reference), fused (temperature-calibrated)
Then aggregates across seeds: mean, sd, paired fused-minus-RGB t-interval, and a
pooled image / scene bootstrap of the seed-averaged difference.

Output: pipeline_output/leakfree/leakfree_results.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline_analysis as pa  # noqa: E402

ROOT = pa.ROOT
RUNS = ROOT / "pipeline_output" / "leakfree" / "runs"
SPLIT = ROOT / ".cache" / "scene_split"
OUT = ROOT / "pipeline_output" / "leakfree" / "leakfree_results.json"
SEEDS = [42, 7, 123]
W_GRID = (0.5, 0.67, 1.0, 1.5, 2.0, 3.0)
IOU_GRID = (0.4, 0.5, 0.55, 0.6, 0.7)
CONF_GRID = (0.01, 0.05, 0.1, 0.15, 0.25, 0.4)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def evaluate(preds, samples):
    m = pa.coco_eval(preds, samples, per_class=True)
    m.update(pa.prf1(preds, samples))
    m["per_condition"] = {c: pa.coco_eval(preds, samples, [i for i, s in enumerate(samples) if s["cond"] == c])
                          for c in pa.CONDITIONS}
    return m


def main(device="0"):
    val = pa.load_samples((SPLIT / "rgb" / "val", SPLIT / "nir" / "val"))
    test = pa.load_samples()
    R = {"n_val": len(val), "n_test": len(test), "seeds": {}}
    per_seed_per = {}
    for seed in SEEDS:
        ck = (RUNS / f"seed{seed}_rgb" / "weights" / "best.pt", RUNS / f"seed{seed}_nir" / "weights" / "best.pt")
        if not all(p.exists() for p in ck):
            print(f"seed {seed}: missing checkpoints, skipped")
            continue
        raw_v = pa.raw_predictions(f"lf_seed{seed}_val", *ck, val, device)
        raw_t = pa.raw_predictions(f"lf_seed{seed}_test", *ck, test, device)
        vidx = np.arange(len(val))

        # 2. WBF selection on val
        grid = []
        for cf in CONF_GRID:
            for w in W_GRID:
                for iou in IOU_GRID:
                    f = pa.fuse(raw_v, (w, 1.0), iou, cf)
                    grid.append({"conf": cf, "w_rgb": w, "iou": iou,
                                 "val_map50": pa.fast_ap50(pa.precompute(f, val), vidx)})
        best = max(grid, key=lambda g: g["val_map50"])
        # single-stream baselines get their own val-selected threshold (fair comparison)
        own = {}
        for k in ("rgb", "ir"):
            sc = [(cf, pa.fast_ap50(pa.precompute([pa.threshold(p, cf) for p in raw_v[k]], val), vidx)) for cf in CONF_GRID]
            own[k] = max(sc, key=lambda t: t[1])[0]

        # 3. temperatures on val (detections >= selected conf)
        temps = []
        for k in ("rgb", "ir"):
            s, c = pa.calib_data([pa.threshold(p, best["conf"]) for p in raw_v[k]], val)
            temps.append(pa.fit_temperature(s, c))

        # 4. test, once
        cf = best["conf"]
        preds = {
            "rgb": [pa.threshold(p, own["rgb"]) for p in raw_t["rgb"]],
            "ir": [pa.threshold(p, own["ir"]) for p in raw_t["ir"]],
            "rgb_at_fused_conf": [pa.threshold(p, cf) for p in raw_t["rgb"]],
            "rgb_dev_conf": [pa.threshold(p, pa.OP_CONF) for p in raw_t["rgb"]],
            "fused_val_tuned": pa.fuse(raw_t, (best["w_rgb"], 1.0), best["iou"], cf),
            "fused_dev_setting": pa.fuse(raw_t, pa.TUNED_W, pa.WBF_IOU, pa.OP_CONF),
            "fused_calibrated": pa.fuse(raw_t, (best["w_rgb"], 1.0), best["iou"], cf, temps=temps),
        }
        res = {k: evaluate(v, test) for k, v in preds.items()}
        # calibration on test, before/after temperature
        cal = {}
        for i, k in enumerate(("rgb", "ir")):
            s, c = pa.calib_data([pa.threshold(p, cf) for p in raw_t[k]], test)
            cal[k] = {"ece_raw": pa.ece(s, c, lo=cf, bins=15)[0],
                      "ece_temp": pa.ece(pa.temp_scale(s, temps[i]), c, lo=0.0, bins=15)[0],
                      "temperature": temps[i]}
        R["seeds"][seed] = {"selected": best, "own_conf": own, "val_grid": grid, "test": res, "calibration": cal}
        per_seed_per[seed] = {k: pa.precompute(preds[k], test) for k in ("rgb", "fused_val_tuned")}
        print(f"seed {seed}: sel={best}  test mAP50 rgb={res['rgb']['map50']:.4f} ir={res['ir']['map50']:.4f} "
              f"fused={res['fused_val_tuned']['map50']:.4f} dev-setting={res['fused_dev_setting']['map50']:.4f} "
              f"calibrated={res['fused_calibrated']['map50']:.4f}")

    seeds = list(R["seeds"])
    agg = {}
    for k in ("rgb", "ir", "rgb_at_fused_conf", "rgb_dev_conf", "fused_val_tuned", "fused_dev_setting", "fused_calibrated"):
        for m in ("map50", "map50_95", "precision", "recall", "f1"):
            v = np.array([R["seeds"][s]["test"][k][m] for s in seeds])
            agg[f"{k}.{m}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                               "values": v.tolist()}
    d = np.array([R["seeds"][s]["test"]["fused_val_tuned"]["map50"] - R["seeds"][s]["test"]["rgb"]["map50"]
                  for s in seeds])
    if len(d) > 1:
        h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
        agg["paired_delta_map50"] = {"values": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                                     "ci95": [float(d.mean() - h), float(d.mean() + h)]}

    # pooled bootstrap of the seed-averaged fused - RGB AP50 difference
    rng = np.random.default_rng(0)
    groups = {}
    for i, s in enumerate(test):
        groups.setdefault(s["scene"], []).append(i)
    keys = list(groups)
    for mode in ("image", "scene"):
        ds = []
        for _ in range(2000):
            if mode == "image":
                idx = rng.integers(0, len(test), len(test))
            else:
                idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
            ds.append(np.mean([pa.fast_ap50(per_seed_per[s]["fused_val_tuned"], idx) -
                               pa.fast_ap50(per_seed_per[s]["rgb"], idx) for s in seeds]))
        ds = np.array(ds)
        agg[f"bootstrap_{mode}"] = {"ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                                    "p_le_0": float((ds <= 0).mean())}
    R["aggregate"] = agg
    OUT.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in agg.items()}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "0")
