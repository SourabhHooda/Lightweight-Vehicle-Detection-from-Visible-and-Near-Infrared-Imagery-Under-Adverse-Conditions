#!/usr/bin/env python3
"""
Latency / complexity benchmark for the RT-DETR + WBF pipeline.

Protocol: batch 1, one 2048x1536 test frame per modality read into memory once
(disk I/O excluded), Ultralytics predict() end to end (letterbox/resize,
normalization, host-to-device copy, forward, output decoding), FP32 unless
--half, 50 warm-up iterations, 500 timed iterations with torch.cuda.synchronize()
around each call. Streams run sequentially; WBF (CPU, NumPy) is timed separately.
Also reports parameters and GFLOPs at 640x640 (Ultralytics model.info) and peak
GPU memory.

Output: pipeline_output/analysis/latency.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import miou  # noqa: E402
from feature_fusion_modules import weighted_box_fusion  # noqa: E402


def timed(fn, n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts), out


def stats(ts):
    return {"mean_ms": float(ts.mean()), "sd_ms": float(ts.std()), "median_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)), "fps_from_mean": float(1000 / ts.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()
    from ultralytics import RTDETR

    s = miou.load_test_samples()[0]
    rgb = cv2.imread(str(s[1]), cv2.IMREAD_COLOR)
    nir = cv2.imread(str(s[2]), cv2.IMREAD_COLOR)
    H, W = rgb.shape[:2]
    m_rgb = RTDETR(str(miou.BASELINE_DIR / "rgb_stream_best.pt"))
    m_nir = RTDETR(str(miou.BASELINE_DIR / "ir_stream_best.pt"))
    kw = dict(conf=0.25, verbose=False, device=args.device, half=args.half, imgsz=640)

    info = m_rgb.info(verbose=False)  # (layers, params, gradients, GFLOPs)
    for _ in range(args.warmup):
        m_rgb.predict(rgb, **kw); m_nir.predict(nir, **kw)
    torch.cuda.reset_peak_memory_stats()

    t_rgb, r = timed(lambda: m_rgb.predict(rgb, **kw)[0], args.iters)
    t_nir, n = timed(lambda: m_nir.predict(nir, **kw)[0], args.iters)
    rb, nb = miou._extract(r, H, W), miou._extract(n, H, W)
    wbf = lambda: weighted_box_fusion([rb[0], nb[0]], [rb[1], nb[1]], [rb[2], nb[2]], weights=[1.5, 1.0], iou_thr=0.5)
    t_wbf, _ = timed(wbf, args.iters)

    def full():
        a = miou._extract(m_rgb.predict(rgb, **kw)[0], H, W)
        b = miou._extract(m_nir.predict(nir, **kw)[0], H, W)
        return weighted_box_fusion([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], weights=[1.5, 1.0], iou_thr=0.5)
    t_full, _ = timed(full, args.iters)

    R = {
        "protocol": {"batch": 1, "precision": "FP16" if args.half else "FP32", "warmup": args.warmup,
                     "iters": args.iters, "input": f"{W}x{H} frame, resized to 640x640", "gpu": torch.cuda.get_device_name(0),
                     "torch": torch.__version__},
        "params_per_stream_M": float(info[1]) / 1e6 if info else None,
        "gflops_per_stream_640": float(info[3]) if info else None,
        "rgb_stream": stats(t_rgb), "nir_stream": stats(t_nir), "wbf_cpu": stats(t_wbf), "full_pipeline": stats(t_full),
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2**20,
    }
    out = miou.PROJECT_ROOT / "pipeline_output" / "analysis" / ("latency_fp16.json" if args.half else "latency.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
