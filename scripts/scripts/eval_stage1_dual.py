#!/usr/bin/env python3
"""
Score the Stage 1 feature-fusion detectors (train_stage1_dual.py) exactly like every other Stage 1 cell:
evaluate_vehicle's VehicleTestDataset order and 640x640 ground truth, prediction on the 640x640-resized
image at conf 0.001, evaluate_vehicle.coco_evaluate (pycocotools), per condition and pooled.
Input is the 4-channel R, G, B, NIR image of the same pair (.cache/scene_split/rgbn/test).

  python eval_stage1_dual.py [device]      -> tests/stage1_dual_results.json, appended rows in tests/stage1_dual_results.csv
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import evaluate_vehicle as ev  # noqa: E402
import dualstream_fusion  # noqa: E402,F401  (unpickle)

ROOT = HERE.parents[1]
ev.DATASET_ROOT = ROOT / "dataset"
RGBN = ROOT / ".cache" / "scene_split" / "rgbn" / "test" / "images"
RUNS = ROOT / "pipeline_output" / "stage1_dual" / "runs"
OUT = ROOT / "tests" / "stage1_dual_results"


def score(ckpt, arch, device):
    from ultralytics import RTDETR, YOLO
    model = (RTDETR if arch.startswith("rtdetr") else YOLO)(str(ckpt))
    res, P, G, off = {}, [], [], 0
    for cond in ev.CONDITIONS:
        ds = ev.VehicleTestDataset(cond, "rgb")
        preds, gts = [], []
        for k, (img_path, _, img_id) in enumerate(ds.samples):
            _, gt_b, gt_l, _ = ds[k]
            im = cv2.imread(str(RGBN / cond / img_path.relative_to(ds.img_base)), cv2.IMREAD_UNCHANGED)
            assert im is not None and im.shape[2] == 4, img_path
            im = cv2.resize(im, (ev.IMG_SIZE, ev.IMG_SIZE))
            r = model.predict(im, conf=0.001, verbose=False, device=device)[0]
            b = r.boxes
            preds.append({"img_id": img_id + off, "boxes": b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4)),
                          "scores": b.conf.cpu().numpy() if len(b) else np.zeros(0),
                          "labels": b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, int)})
            gts.append({"img_id": img_id + off, "boxes": gt_b.numpy(), "labels": gt_l.numpy()})
        res[cond] = ev.coco_evaluate(preds, gts, ev.VEHICLE_NC)
        P += preds; G += gts; off += len(ds)
        print(f"  {arch} {cond:9s} mAP50 {res[cond]['map50']:.4f}", flush=True)
    res["overall"] = ev.coco_evaluate(P, G, ev.VEHICLE_NC)
    res["params_M"] = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"  {arch} OVERALL mAP50 {res['overall']['map50']:.4f}  mAP50-95 {res['overall']['map50_95']:.4f}", flush=True)
    del model; torch.cuda.empty_cache()
    return res


def main(device="cuda:0"):
    R = json.loads(OUT.with_suffix(".json").read_text()) if OUT.with_suffix(".json").exists() else {}
    for d in sorted(RUNS.glob("*-dual_seed*")):
        if d.name in R or d.name.endswith("_smoke"):
            continue
        ck = d / "weights" / "best.pt"
        if not ck.exists():
            continue
        R[d.name] = score(ck, d.name.split("-dual")[0], device)
        OUT.with_suffix(".json").write_text(json.dumps(R, indent=1, default=float))
    with open(OUT.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "overall_map50", "overall_map50_95"] + [f"{c}_map50" for c in ev.CONDITIONS] + ["params_M"])
        for k, r in R.items():
            w.writerow([k, f"{r['overall']['map50']:.4f}", f"{r['overall']['map50_95']:.4f}"]
                       + [f"{r[c]['map50']:.4f}" for c in ev.CONDITIONS] + [f"{r['params_M']:.1f}"])
    print("written", OUT.with_suffix(".csv"))


if __name__ == "__main__":
    main(*sys.argv[1:])
