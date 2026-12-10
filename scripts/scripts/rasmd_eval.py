#!/usr/bin/env python3
"""
Evaluate the RASMD (RGB + SWIR) runs with the protocol of the IDD-AW study.

For every finished run in pipeline_output/rasmd/runs:
  1. predict on the validation and test images (cached, conf 0.01)
  2. choose the confidence threshold on validation only
  3. score the test images once: COCO mAP50 / mAP50-95 (pycocotools, pixel coordinates),
     overall and per condition (clear / rain / snow)
Late fusion: the RGB and SWIR runs of the same detector and seed merged by WBF, with the
RGB weight and input confidence chosen on validation.

Official-split control (pipeline_output/rasmd/runs_official): RASMD's own split has no
validation set, so thresholds and fusion settings are chosen on its test set, as a
protocol without held-out selection would.

  python rasmd_eval.py [device]          evaluate everything not yet in the results
  python rasmd_eval.py --summary         print the seed-mean table with paired intervals

Output: pipeline_output/rasmd/rasmd_results.json
"""

import contextlib
import io
import json
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import acm_fusion  # noqa: F401,E402  (unpickle ACM checkpoints)
import fusion_variants  # noqa: F401,E402
import miou  # noqa: E402
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "pipeline_output" / "rasmd"
OUT = OUTD / "rasmd_results.json"
CACHE = OUTD / "cache"
SETS = {"ours": (ROOT / ".cache" / "rasmd", OUTD / "runs", "val"),
        "official": (ROOT / ".cache" / "rasmd_official", OUTD / "runs_official", "test")}
CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
CONDS = ["clear", "rain", "snow"]
CONF_GRID = (0.01, 0.05, 0.1, 0.15, 0.25, 0.4)
T975 = {1: 12.706, 2: 4.303, 3: 3.182}


def samples(base, split):
    out = []
    for img in sorted((base / "rgb" / split / "images").glob("*.jpg")):
        h, w = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE).shape
        boxes, labels = [], []
        for line in (base / "rgb" / split / "labels" / (img.stem + ".txt")).read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = map(float, p[:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])
                labels.append(int(c))
        cond = img.stem.split("_")[0] if not img.stem[0].isdigit() else "all"
        out.append(dict(stem=img.stem, w=w, h=h, cond=cond, boxes=boxes, labels=labels,
                        rgb=img, swir=base / "swir" / split / "images" / img.name,
                        rgbn=base / "rgbs" / split / "images" / (img.stem + ".png")))
    return out


def read(s, mode):
    if mode == "rgbn":
        return cv2.imread(str(s["rgbn"]), cv2.IMREAD_UNCHANGED)
    return cv2.imread(str(s[mode]), cv2.IMREAD_COLOR)


def predict(model, S, mode, tag, split, device):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{tag}_{split}_{mode}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = []
    for s in S:
        im = read(s, mode)
        r = model.predict(im, conf=0.01, verbose=False, device=device, max_det=300)[0]
        out.append(miou._extract(r, s["h"], s["w"]))  # normalised xyxy, scores, labels
    f.write_bytes(pickle.dumps(out))
    return out


def thr(p, c):
    b, s, l = p
    k = np.asarray(s) >= c
    return np.asarray(b).reshape(-1, 4)[k], np.asarray(s)[k], np.asarray(l)[k]


def coco(preds, S, idx=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    idx = range(len(S)) if idx is None else idx
    images, anns, dets, aid = [], [], [], 1
    for i in idx:
        s = S[i]
        images.append({"id": i, "width": s["w"], "height": s["h"]})
        for b, l in zip(s["boxes"], s["labels"]):
            anns.append({"id": aid, "image_id": i, "category_id": l + 1, "bbox": b, "area": b[2] * b[3], "iscrowd": 0})
            aid += 1
        pb, ps, pl = preds[i]
        for b, sc, l in zip(np.asarray(pb).reshape(-1, 4) * [s["w"], s["h"], s["w"], s["h"]], ps, pl):
            dets.append({"image_id": i, "category_id": int(l) + 1,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(sc)})
    if not dets:
        return {"map50": 0.0, "map50_95": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns,
                      "categories": [{"id": c + 1, "name": n} for c, n in enumerate(CLASSES)]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"map50": float(ev.stats[1]), "map50_95": float(ev.stats[0])}


def select(pv, V):
    return max(((c, coco([thr(p, c) for p in pv], V)["map50"]) for c in CONF_GRID), key=lambda t: t[1])


def score(pt, T, conf):
    p = [thr(x, conf) for x in pt]
    m = coco(p, T) | {"conf": conf}
    conds = sorted({s["cond"] for s in T})
    if conds != ["all"]:
        m["per_condition"] = {c: coco(p, T, [i for i, s in enumerate(T) if s["cond"] == c]) for c in conds}
    return m


def wbf(a, b, w, cf):
    return weighted_box_fusion(*[[thr(p, cf)[k] for p in (a, b)] for k in range(3)], weights=[w, 1.0], iou_thr=0.55)


def runs(runs_dir):
    for d in sorted(runs_dir.glob("*_seed*")):
        m = re.match(r"(.+)_(rgb|rgbn|swir|joint)_seed(\d+)$", d.name)
        csv = d / "results.csv"
        if m and (d / "weights" / "best.pt").exists() and csv.exists() \
                and csv.read_text().strip().splitlines()[-1].lstrip().startswith("70,"):
            yield d.name, m.group(1), m.group(2), int(m.group(3)), d / "weights" / "best.pt"


def main(device="0"):
    from ultralytics import YOLO
    from single_model_eval import static_complexity
    R = json.loads(OUT.read_text()) if OUT.exists() else {}
    for setname, (base, runs_dir, valsplit) in SETS.items():
        V, T = samples(base, valsplit), samples(base, "test")
        for tag, arch, inp, seed, ck in runs(runs_dir):
            # a joint model (trained on RGB and SWIR frames pooled) is scored on each band separately
            for mode in (("rgb", "swir") if inp == "joint" else (inp,)):
                key = f"{setname}/{tag}" + (f"@{mode}" if inp == "joint" else "")
                if key in R:
                    continue
                model = YOLO(str(ck))
                pv = predict(model, V, mode, f"{setname}_{tag}", valsplit, device)
                pt = predict(model, T, mode, f"{setname}_{tag}", "test", device)
                conf, vap = select(pv, V)
                R[key] = {"set": setname, "arch": arch, "input": inp if inp != "joint" else f"joint-{mode}", "seed": seed,
                          "eval": score(pt, T, conf) | {"val_ap50": vap},
                          "complexity": static_complexity(model, "rgb" if mode == "swir" else mode)}
                OUT.write_text(json.dumps(R, indent=1, default=float))
                print(key, round(R[key]["eval"]["map50"], 4), flush=True)
                del model
            torch.cuda.empty_cache()
        # late fusion of the RGB and SWIR runs of the same detector and seed
        for key in [k for k in R if R[k]["set"] == setname and R[k]["input"] == "rgb"]:
            e = R[key]
            lf = f"{setname}/{e['arch']}_late_seed{e['seed']}"
            sk = f"{setname}/{e['arch']}_swir_seed{e['seed']}"
            if lf in R or sk not in R:
                continue
            tr, ts = f"{setname}_{e['arch']}_rgb_seed{e['seed']}", f"{setname}_{e['arch']}_swir_seed{e['seed']}"
            load = lambda tag, split: pickle.loads((CACHE / f"{tag}_{split}_{tag.split('_')[-2]}.pkl").read_bytes())
            av, bv = load(tr, valsplit), load(ts, valsplit)
            best = max(((coco([wbf(a, b, w, cf) for a, b in zip(av, bv)], V)["map50"], w, cf)
                        for w in (1.0, 1.5, 2.0, 3.0) for cf in (0.05, 0.1, 0.15, 0.25)))
            _, w, cf = best
            at, bt = load(tr, "test"), load(ts, "test")
            R[lf] = {"set": setname, "arch": e["arch"], "input": "late", "seed": e["seed"],
                     "eval": score([wbf(a, b, w, cf) for a, b in zip(at, bt)], T, 0.0) | {"w_rgb": w, "conf_in": cf}}
            OUT.write_text(json.dumps(R, indent=1, default=float))
            print(lf, round(R[lf]["eval"]["map50"], 4), flush=True)


def summary():
    R = json.loads(OUT.read_text())
    by = {}
    for e in R.values():
        by.setdefault((e["set"], e["arch"], e["input"]), {})[e["seed"]] = e
    for (st, arch, inp), seeds in sorted(by.items()):
        base = arch.split("-")[0]
        rgb = by.get((st, base, "rgb"), {})
        v = [seeds[s]["eval"]["map50"] for s in sorted(seeds)]
        line = f"{st:8s} {arch:12s} {inp:5s} n={len(v)} mAP50 {np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"
        d = np.array([seeds[s]["eval"]["map50"] - rgb[s]["eval"]["map50"] for s in seeds if s in rgb])
        if len(d) > 1 and not (arch == base and inp == "rgb"):
            h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
            line += f"  Δ {d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]"
        pc = [seeds[s]["eval"].get("per_condition") for s in seeds]
        if pc[0]:
            line += "  " + " ".join(f"{c} {np.mean([p[c]['map50'] for p in pc]):.3f}" for c in pc[0])
        print(line)


if __name__ == "__main__":
    a = sys.argv[1:]
    summary() if "--summary" in a else main(*(a or ["0"]))
