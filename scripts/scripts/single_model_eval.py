#!/usr/bin/env python3
"""
Evaluate the single-model RGB+NIR candidates on the leakage-free split.

For every finished run in pipeline_output/single_model/runs (plus the RT-DETR-L
RGB streams from the late-fusion study):
  1. predict on the 431 validation and 475 test images (cached, conf 0.01)
  2. choose the confidence threshold on validation only
  3. score the test images once: COCO mAP50 / mAP50-95 (pycocotools), per condition,
     precision / recall at the chosen threshold
  4. measure parameters, GFLOPs at 640, and batch-1 latency on GPU and CPU

Inputs per run type:
  rgb            RGB frame (3 channels)
  rgbn, *-acm    4-channel R,G,B,NIR image from .cache/scene_split/rgbn
  joint          evaluated on the RGB frame, on the NIR frame, and on WBF of both passes

Output: pipeline_output/single_model/single_model_results.json
"""

import json
import pickle
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import acm_fusion  # noqa: F401,E402  (needed to unpickle ACM checkpoints)
import fusion_variants  # noqa: F401,E402  (CFT / gated ACM / luminance control checkpoints)
import miou  # noqa: E402
import pipeline_analysis as pa  # noqa: E402
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

ROOT = pa.ROOT
SPLIT = ROOT / ".cache" / "scene_split"
RUNS = ROOT / "pipeline_output" / "single_model" / "runs"
LF_RUNS = ROOT / "pipeline_output" / "leakfree" / "runs"
CACHE = ROOT / "pipeline_output" / "single_model" / "cache"
OUT = ROOT / "pipeline_output" / "single_model" / "single_model_results.json"
CONF_GRID = (0.01, 0.05, 0.1, 0.15, 0.25, 0.4)


def rgbn_path(s, split):
    rel = Path(s["scene"]) / Path(s["rgb"]).name
    return SPLIT / "rgbn" / split / "images" / rel


def load_model(ckpt, arch):
    from ultralytics import RTDETR, YOLO
    return (RTDETR if arch.startswith("rtdetr") else YOLO)(str(ckpt))


def read_input(s, split, mode):
    if mode == "rgbn":
        return cv2.imread(str(rgbn_path(s, split)), cv2.IMREAD_UNCHANGED)
    return cv2.imread(str(s["rgb"] if mode == "rgb" else s["nir"]), cv2.IMREAD_COLOR)


def predict(model, samples, split, mode, tag, device):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}_{split}_{mode}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = []
    for s in samples:
        im = read_input(s, split, mode)
        H, W = im.shape[:2]
        r = model.predict(im, conf=0.01, verbose=False, device=device, max_det=300)[0]
        out.append(miou._extract(r, H, W))
    f.write_bytes(pickle.dumps(out))
    return out


def select_conf(preds, val):
    idx = np.arange(len(val))
    scored = [(c, pa.fast_ap50(pa.precompute([pa.threshold(p, c) for p in preds], val), idx)) for c in CONF_GRID]
    return max(scored, key=lambda t: t[1])


def score(preds, test, conf):
    p = [pa.threshold(x, conf) for x in preds]
    m = pa.coco_eval(p, test, per_class=True)
    m.update(pa.prf1(p, test))
    m["per_condition"] = {c: pa.coco_eval(p, test, [i for i, s in enumerate(test) if s["cond"] == c])
                          for c in pa.CONDITIONS}
    m["conf"] = conf
    return m


def static_complexity(model, inp):
    """Parameters and GFLOPs at 640x640 with the model's true input channels (thop).
    Ultralytics' get_flops infers channels from the first layer (3 for the ACM
    model), which would skip the NIR branch, so FLOPs are counted directly."""
    import copy
    import thop
    net = copy.deepcopy(model.model).float().cpu().eval()
    ch = 4 if inp == "rgbn" else 3
    macs = thop.profile(net, inputs=[torch.zeros(1, ch, 640, 640)], verbose=False)[0]
    return {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "gflops_640": 2 * macs / 1e9}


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


def latency(device):
    """Batch-1 latency, one checkpoint per (arch, input), on an otherwise idle machine."""
    import platform
    R = json.loads(OUT.read_text())
    test = pa.load_samples()
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    done = set()
    for tag, e in sorted(R.items(), key=lambda kv: kv[1].get("seed") != 42):
        if tag.startswith("_") or "latency" in e:  # time only model types not yet measured
            continue
        key = (e["arch"], e["input"])
        if key in done:
            continue
        done.add(key)
        ck = (LF_RUNS / f"seed{e['seed']}_rgb" / "weights" / "best.pt") if (e["arch"], e["input"]) == ("rtdetr-l", "rgb") \
            else RUNS / tag / "weights" / "best.pt"
        model = load_model(ck, e["arch"])
        im = read_input(test[0], "test", "rgbn" if e["input"] == "rgbn" else "rgb")
        g = time_predict(model, im, device, 50, 300)
        c = time_predict(model, im, "cpu", 5, 30)
        lat = {"gpu_ms": g[0], "gpu_sd": g[1], "cpu_ms": c[0], "cpu_sd": c[1]}
        for t2, e2 in R.items():
            if not t2.startswith("_") and (e2["arch"], e2["input"]) == key:
                e2["latency"] = lat
        print(key, {k: round(v, 2) for k, v in lat.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    R["_latency_protocol"] = {"batch": 1, "imgsz": 640, "precision": "FP32", "gpu": torch.cuda.get_device_name(0),
                              "cpu": cpu, "cpu_threads": torch.get_num_threads(), "gpu_iters": 300, "cpu_iters": 30,
                              "includes": "Ultralytics predict end to end (pre-processing, forward, post-processing); image already in memory"}
    OUT.write_text(json.dumps(R, indent=1, default=float))


def runs():
    """(tag, arch, input, seed, ckpt) for every finished run."""
    out = []
    for d in sorted(RUNS.glob("*_seed*")):
        m = re.match(r"(.+)_(rgb|rgbn|joint|nir)_seed(\d+)$", d.name)
        ck = d / "weights" / "best.pt"
        done = (d / "results.csv").exists() and (d / "results.csv").read_text().strip().splitlines()[-1].lstrip().startswith("70,")
        if m and ck.exists() and done:
            out.append((d.name, m.group(1), m.group(2), int(m.group(3)), ck))
    for d in sorted(LF_RUNS.glob("seed*_rgb")):
        seed = int(re.match(r"seed(\d+)_rgb", d.name).group(1))
        out.append((f"rtdetr-l_rgb_seed{seed}", "rtdetr-l", "rgb", seed, d / "weights" / "best.pt"))
    return out


def main(device="0"):
    val = pa.load_samples((SPLIT / "rgb" / "val", SPLIT / "nir" / "val"))
    test = pa.load_samples()
    R = json.loads(OUT.read_text()) if OUT.exists() else {}
    for tag, arch, inp, seed, ck in runs():
        if tag in R or tag.startswith("_"):
            continue
        model = load_model(ck, arch)
        modes = {"rgb": ["rgb"], "rgbn": ["rgbn"], "joint": ["rgb", "nir"], "nir": ["nir"]}[inp]
        entry = {"arch": arch, "input": inp, "seed": seed, "eval": {}}
        preds = {}
        for mode in modes:
            pv = predict(model, val, "val", mode, tag, device)
            pt = predict(model, test, "test", mode, tag, device)
            preds[mode] = (pv, pt)
            conf, vap = select_conf(pv, val)
            entry["eval"][mode] = score(pt, test, conf) | {"val_ap50": vap}
        if inp == "joint":  # two passes of the same model, merged by WBF (reported, not single-pass)
            best = None
            for w in (1.0, 1.5, 2.0, 3.0):
                for cf in (0.1, 0.15, 0.25):
                    fv = [weighted_box_fusion(*[[pa.threshold(p, cf)[k] for p in (a, b)] for k in range(3)],
                                              weights=[w, 1.0], iou_thr=0.55)
                          for a, b in zip(preds["rgb"][0], preds["nir"][0])]
                    ap = pa.fast_ap50(pa.precompute(fv, val), np.arange(len(val)))
                    if best is None or ap > best[0]:
                        best = (ap, w, cf)
            _, w, cf = best
            ft = [weighted_box_fusion(*[[pa.threshold(p, cf)[k] for p in (a, b)] for k in range(3)],
                                      weights=[w, 1.0], iou_thr=0.55)
                  for a, b in zip(preds["rgb"][1], preds["nir"][1])]
            entry["eval"]["rgb+nir_wbf"] = score(ft, test, 0.0) | {"w_rgb": w, "conf_in": cf}
        entry["complexity"] = static_complexity(model, inp)
        R[tag] = entry
        OUT.write_text(json.dumps(R, indent=1, default=float))
        e = entry["eval"]
        print(tag, {k: round(v["map50"], 4) for k, v in e.items()},
              {k: round(v, 2) for k, v in entry["complexity"].items()}, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("device", nargs="?", default="0")
    ap.add_argument("--latency", action="store_true", help="time one checkpoint per model type (run on an idle machine)")
    a = ap.parse_args()
    latency(a.device) if a.latency else main(a.device)
