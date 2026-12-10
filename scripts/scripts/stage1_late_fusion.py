#!/usr/bin/env python3
"""
Stage 1 late fusion for all six detector families, with the recipe and evaluator of the RT-DETR
late-fusion row of evaluate_all_stages.py (stage 3 "rtdetr" = WBF of an RGB and a NIR detector):
  per-model confidence pre-filter 0.25, WBF weights [1.0 RGB, 1.5 NIR], IoU 0.5,
  scored with evaluate_vehicle.coco_evaluate (pycocotools) on the 475 IDD-AW validation pairs.

Each family fuses its own Stage 1 RGB and NIR checkpoints (scripts/checkpoints/separate/).
Check 1: the single-model mAP50 at conf 0.001 must reproduce eval_results_all_stages.csv (stage 1).
Check 2: the same procedure on the RT-DETR-L streams in checkpoints/stage3/rtdetr_stage3 must
reproduce the published late-fusion value (0.5911).

  python stage1_late_fusion.py [device]
Output: tests/stage1_late_fusion.json and .csv
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
# torchaudio in this env is built for another torch and fails to load; transformers only needs it for
# speech losses, so report it as unavailable before Deformable DETR imports transformers.modeling_utils
import transformers.utils as _tu  # noqa: E402
import transformers.utils.import_utils as _tiu  # noqa: E402
_tu.is_torchaudio_available = _tiu.is_torchaudio_available = lambda: False
import evaluate_vehicle as ev  # noqa: E402
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

ROOT = HERE.parents[1]
ev.DATASET_ROOT = ROOT / "dataset"            # scripts still point at the old /home/faculty1
ev.CKPT_DIR = ROOT / "scripts" / "checkpoints" / "separate"
OUT = ROOT / "tests" / "stage1_late_fusion"
WBF_CONF, WEIGHTS, IOU = 0.25, [1.0, 1.5], 0.5
S = float(ev.IMG_SIZE)

FAMILIES = {name: {m: f for (n, m, f) in ev.MODELS_TO_EVAL if n == name}
            for name in ("rtdetr", "faster_rcnn", "yolov5xu", "retinanet", "fcos", "def_detr")}


def predict(model_type, modality, ckpt, device, cond):
    """Predictions at conf 0.001 for one condition, exactly as ev.evaluate_one makes them."""
    ds = ev.VehicleTestDataset(cond, modality)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=ev.collate_fn)
    if model_type in ("faster_rcnn", "fcos", "retinanet", "def_detr"):
        model, nc, agnostic, in_ch = ev.load_torchvision_model(model_type, ckpt, device, modality)
        preds, gts = ev.infer_torchvision(model, model_type, loader, device, 0.001, agnostic,
                                          modality=modality, in_channels=in_ch)
        del model
    elif model_type == "rtdetr":
        preds, gts, agnostic = *ev.infer_rtdetr(ckpt, loader, device, 0.001), False
    else:
        preds, gts, agnostic = *ev.infer_yolov5(ckpt, loader, device, 0.001), False
    torch.cuda.empty_cache()
    rel = [str(p.relative_to(ds.img_base)) for p, _, _ in ds.samples]
    return preds, gts, rel, agnostic


def fuse(pr, pn):
    out = []
    for a, b in zip(pr, pn):
        assert a["img_id"] == b["img_id"]
        lists = []
        for p in (a, b):
            k = np.asarray(p["scores"]) >= WBF_CONF
            lists.append((np.asarray(p["boxes"]).reshape(-1, 4)[k] / S, np.asarray(p["scores"])[k],
                          np.asarray(p["labels"])[k].astype(np.int64)))
        fb, fs, fl = weighted_box_fusion([l[0] for l in lists], [l[1] for l in lists], [l[2] for l in lists],
                                         weights=WEIGHTS, iou_thr=IOU)
        out.append({"img_id": a["img_id"], "boxes": fb * S if len(fb) else np.zeros((0, 4)),
                    "scores": fs, "labels": fl})
    return out


def run_family(model_type, rgb_ckpt, nir_ckpt, device):
    t0 = time.time()
    res = {m: {} for m in ("rgb", "nir", "late")}
    pools = {m: ([], []) for m in res}
    off = 0
    for cond in ev.CONDITIONS:
        pr, gr, rr, ar = predict(model_type, "rgb", rgb_ckpt, device, cond)
        pn, gn, rn, an = predict(model_type, "nir", nir_ckpt, device, cond)
        assert rr == rn, f"{model_type}/{cond}: RGB and NIR images are not paired in the same order"
        assert not (ar or an), f"{model_type}: class-agnostic checkpoint, cannot fuse labels"
        pl = fuse(pr, pn)
        for m, p in (("rgb", pr), ("nir", pn), ("late", pl)):
            res[m][cond] = ev.coco_evaluate(p, gr, ev.VEHICLE_NC)
            for q in p:
                q["img_id"] += off
        for g in gr:
            g["img_id"] += off
        for m, p in (("rgb", pr), ("nir", pn), ("late", pl)):
            pools[m][0].extend(p); pools[m][1].extend(gr)
        off += len(rr)
        print(f"  {model_type:12s} {cond:9s} rgb {res['rgb'][cond]['map50']:.4f}  nir {res['nir'][cond]['map50']:.4f}"
              f"  late {res['late'][cond]['map50']:.4f}  ({len(rr)} images)", flush=True)
    for m in res:
        res[m]["overall"] = ev.coco_evaluate(pools[m][0], pools[m][1], ev.VEHICLE_NC)
    print(f"  {model_type:12s} OVERALL rgb {res['rgb']['overall']['map50']:.4f}  nir {res['nir']['overall']['map50']:.4f}"
          f"  late {res['late']['overall']['map50']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return res


def main(device="0"):
    OUT.parent.mkdir(exist_ok=True)
    R = json.loads(OUT.with_suffix(".json").read_text()) if OUT.with_suffix(".json").exists() else {}
    jobs = [("check_rtdetr_l_stage3", "rtdetr",
             ROOT / "scripts/checkpoints/stage3/rtdetr_stage3/rtdetr_rgb_stream/weights/best.pt",
             ROOT / "scripts/checkpoints/stage3/rtdetr_stage3/rtdetr_ir_stream/weights/best.pt")]
    jobs += [(f, f, ev.CKPT_DIR / FAMILIES[f]["rgb"], ev.CKPT_DIR / FAMILIES[f]["nir"]) for f in FAMILIES]
    for key, model_type, rc, nc in jobs:
        if key in R:
            continue
        print(f"== {key}: {rc.relative_to(ROOT)} + {nc.relative_to(ROOT)}", flush=True)
        R[key] = run_family(model_type, rc, nc, device) | {"rgb_ckpt": str(rc.relative_to(ROOT)), "nir_ckpt": str(nc.relative_to(ROOT))}
        OUT.with_suffix(".json").write_text(json.dumps(R, indent=1, default=float))
    with open(OUT.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "output", "overall_map50", "overall_map50_95"] + [f"{c}_map50" for c in ev.CONDITIONS])
        for key, r in R.items():
            for m in ("rgb", "nir", "late"):
                w.writerow([key, m, f"{r[m]['overall']['map50']:.4f}", f"{r[m]['overall']['map50_95']:.4f}"]
                           + [f"{r[m][c]['map50']:.4f}" for c in ev.CONDITIONS])
    print("written", OUT.with_suffix(".json"), OUT.with_suffix(".csv"))


if __name__ == "__main__":
    main(*sys.argv[1:])
