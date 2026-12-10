#!/usr/bin/env python3
"""Step 4: evaluate every finished run (single models) on the scene-level split.

For each run in <work>/runs:
  1. predict on the 431 validation and 475 test images (raw predictions cached)
  2. choose the confidence threshold on validation only
  3. score the test images once: COCO mAP50 / mAP50-95, per condition, per class,
     precision / recall / F1, and best-IoU coverage
  4. count parameters and GFLOPs at 640x640 with the model's true input channels

Inputs by run type: rgb -> RGB frame; nir -> NIR frame; rgbn / -acm -> 4-channel image;
joint -> evaluated on the RGB frame, on the NIR frame, and on WBF of the two passes.
Results are appended to <work>/results/single_model_results.json.

  python scripts/evaluate.py            # accuracy for all finished runs
  python scripts/evaluate.py --latency  # batch-1 GPU and CPU latency; run on an idle machine
"""

import argparse
import copy
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import metrics, paths  # noqa: E402
from rgbnir_det.constants import CONDITIONS, CONF_GRID, NC  # noqa: E402
from rgbnir_det.data import load_samples, read_input  # noqa: E402
from rgbnir_det.inference import load_model, predict_samples  # noqa: E402
from rgbnir_det.wbf import weighted_box_fusion  # noqa: E402

MODES = {"rgb": ["rgb"], "nir": ["nir"], "rgbn": ["rgbn"], "joint": ["rgb", "nir"]}
MIN_EVAL_INSTANCES = 50  # classes with fewer evaluation instances are excluded from the coverage mean


def out_file():
    return paths.results_dir() / "single_model_results.json"


def finished_runs(include_smoke=False):
    runs = []
    for d in sorted(paths.runs_dir().glob("*_seed*")):
        m = re.match(r"(.+)_(rgb|nir|rgbn|joint)_seed(\d+)(_smoke)?$", d.name)
        if not m or (m.group(4) and not include_smoke):
            continue
        csv, args = d / "results.csv", d / "args.yaml"
        if not ((d / "weights" / "best.pt").exists() and csv.exists() and args.exists()):
            continue
        epochs = next((int(l.split(":")[1]) for l in args.read_text().splitlines() if l.startswith("epochs:")), 0)
        if len(csv.read_text().strip().splitlines()) - 1 >= epochs:
            runs.append((d.name, m.group(1), m.group(2), int(m.group(3)), d / "weights" / "best.pt"))
    return runs


def select_conf(preds, val):
    idx = np.arange(len(val))
    return max(((c, metrics.fast_ap50(metrics.precompute([metrics.threshold(p, c) for p in preds], val), idx))
                for c in CONF_GRID), key=lambda t: t[1])


def score(preds, test, conf, classes):
    p = [metrics.threshold(x, conf) for x in preds]
    m = metrics.coco_eval(p, test, per_class=True)
    m.update(metrics.prf1(p, test))
    m["coverage"] = metrics.coverage(p, test, classes)
    m["per_condition"] = {c: metrics.coco_eval(p, test, [i for i, s in enumerate(test) if s["cond"] == c]) for c in CONDITIONS}
    m["conf"] = conf
    return m


def static_complexity(model, inp):
    """Parameters and GFLOPs of the inference model at 640x640, counted with thop on an input
    with the true channel count (Ultralytics' get_flops would miss the ACM NIR branch)."""
    import thop
    net = copy.deepcopy(model.model).float().cpu().eval()
    macs = thop.profile(net, inputs=[torch.zeros(1, 4 if inp == "rgbn" else 3, 640, 640)], verbose=False)[0]
    return {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "gflops_640": 2 * macs / 1e9}


def wbf_two_pass(a_list, b_list, w, cf):
    return [weighted_box_fusion(*[[metrics.threshold(p, cf)[k] for p in (a, b)] for k in range(3)], weights=[w, 1.0], iou_thr=0.55)
            for a, b in zip(a_list, b_list)]


def evaluate(args):
    val, test = load_samples("val", args.limit), load_samples("test", args.limit)
    counts = np.bincount(np.concatenate([s["labels"] for s in load_samples("test")]), minlength=NC)
    classes = {c for c in range(NC) if counts[c] >= MIN_EVAL_INSTANCES}
    R = json.loads(out_file().read_text()) if out_file().exists() else {}
    for tag, arch, inp, seed, ck in finished_runs(args.include_smoke):
        if tag in R:
            continue
        model = load_model(ck, arch)
        entry, preds = {"arch": arch, "input": inp, "seed": seed, "eval": {}}, {}
        suffix = f"_n{args.limit}" if args.limit else ""
        for mode in MODES[inp]:
            pv = predict_samples(model, val, mode, f"{tag}_val_{mode}{suffix}", args.device)
            pt = predict_samples(model, test, mode, f"{tag}_test_{mode}{suffix}", args.device)
            preds[mode] = (pv, pt)
            conf, vap = select_conf(pv, val)
            entry["eval"][mode] = score(pt, test, conf, classes) | {"val_ap50": vap}
        if inp == "joint":  # two passes of one model merged by WBF (two forward passes, reported for reference)
            best = max(((metrics.fast_ap50(metrics.precompute(wbf_two_pass(*[preds[m][0] for m in ("rgb", "nir")], w, cf), val),
                                           np.arange(len(val))), w, cf) for w in (1.0, 1.5, 2.0, 3.0) for cf in (0.1, 0.15, 0.25)))
            _, w, cf = best
            fused = wbf_two_pass(*[preds[m][1] for m in ("rgb", "nir")], w, cf)
            entry["eval"]["rgb+nir_wbf"] = score(fused, test, 0.0, classes) | {"w_rgb": w, "conf_in": cf}
        entry["complexity"] = static_complexity(model, inp)
        R[tag] = entry
        out_file().parent.mkdir(parents=True, exist_ok=True)
        out_file().write_text(json.dumps(R, indent=1, default=float))
        print(tag, {k: round(v["map50"], 4) for k, v in entry["eval"].items()}, flush=True)
        del model
        torch.cuda.empty_cache()


def time_predict(model, im, dev, warm, iters):
    for _ in range(warm):
        model.predict(im, conf=0.25, verbose=False, device=dev)
    ts = []
    for _ in range(iters):
        if dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(im, conf=0.25, verbose=False, device=dev)
        if dev != "cpu":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts)), float(np.std(ts))


def latency(args):
    """Batch-1 latency of one checkpoint per (arch, input). Run with nothing else on the machine."""
    R = json.loads(out_file().read_text())
    test = load_samples("test")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()) \
        if Path("/proc/cpuinfo").exists() else platform.processor()
    done = set()
    for tag, e in sorted(((t, e) for t, e in R.items() if not t.startswith("_")), key=lambda kv: kv[1]["seed"] != 42):
        key = (e["arch"], e["input"])
        if key in done:
            continue
        done.add(key)
        model = load_model(paths.runs_dir() / tag / "weights" / "best.pt", e["arch"])
        im = read_input(test[0], MODES[e["input"]][0])
        g = time_predict(model, im, args.device, 50, 300) if torch.cuda.is_available() else (float("nan"), float("nan"))
        c = time_predict(model, im, "cpu", 5, 30)
        lat = {"gpu_ms": g[0], "gpu_sd": g[1], "cpu_ms": c[0], "cpu_sd": c[1]}
        for t2, e2 in R.items():
            if not t2.startswith("_") and (e2["arch"], e2["input"]) == key:
                e2["latency"] = lat
        print(key, {k: round(v, 2) for k, v in lat.items()}, flush=True)
        del model
    R["_latency_protocol"] = {"batch": 1, "imgsz": 640, "precision": "FP32",
                              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                              "cpu": cpu, "cpu_threads": torch.get_num_threads(), "gpu_iters": 300, "cpu_iters": 30,
                              "includes": "Ultralytics predict end to end (pre-processing, forward, post-processing); image in memory"}
    out_file().write_text(json.dumps(R, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--device", default="0")
    ap.add_argument("--latency", action="store_true", help="measure latency (idle machine) instead of accuracy")
    ap.add_argument("--limit", type=int, default=None, help="first N images per split only (quick check)")
    ap.add_argument("--include-smoke", action="store_true", help="also evaluate *_smoke runs (quick check)")
    args = ap.parse_args()
    paths.configure_from_args(args)
    latency(args) if args.latency else evaluate(args)


if __name__ == "__main__":
    main()
