#!/usr/bin/env python3
"""
Analysis of the review-response designs (CFT, illumination-gated ACM, luminance control).

  1. |gamma| per fusion scale for every NIR-branch run (ACM and the three variants)
  2. gated ACM: the per-image gate w on the test images, by condition
  3. per-condition paired difference to the same detector on RGB, 95% t-interval

Reads single_model_results.json; writes pipeline_output/single_model/review_analysis.json.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import single_model_eval as E  # noqa: E402

OUT = E.ROOT / "pipeline_output" / "single_model" / "review_analysis.json"
T975 = {1: 12.706, 2: 4.303, 3: 3.182}
CONDS = ["fog", "lowlight", "rain", "snow"]


def main(device="0"):
    R = {k: v for k, v in json.loads(E.OUT.read_text()).items() if not k.startswith("_")}
    test = E.pa.load_samples()
    res = {"gamma": {}, "gate": {}, "per_condition_delta": {}}
    for d in sorted(E.RUNS.glob("yolo26?-*_rgbn_seed*")):
        ck = d / "weights" / "best.pt"
        if not ck.exists() or d.name not in R:
            continue
        model = E.load_model(ck, "yolo26")
        net = model.model
        res["gamma"][d.name] = [abs(float(b.gamma)) for b in net.acm]
        if "-acmia" in d.name:
            g = {c: [] for c in CONDS}
            for s in test:
                model.predict(E.read_input(s, "test", "rgbn"), conf=0.25, verbose=False, device=device)
                g[s["cond"]].append(float(model.model.last_gate[0]))
            res["gate"][d.name] = {c: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for c, v in g.items()}
            print(d.name, {c: round(np.mean(v), 3) for c, v in g.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    groups = {}
    for tag, e in R.items():
        if e["input"] == "rgbn":
            groups.setdefault(e["arch"], {})[e["seed"]] = e["eval"]["rgbn"]
    for arch, seeds in groups.items():
        base = arch.split("-")[0] if arch.startswith("yolo26") else arch
        rgb = {e["seed"]: e["eval"]["rgb"] for e in R.values() if e["arch"] == base and e["input"] == "rgb"}
        out = {}
        for c in CONDS + ["all"]:
            get = (lambda m: m["map50"]) if c == "all" else (lambda m, c=c: m["per_condition"][c]["map50"])
            dd = np.array([get(seeds[s]) - get(rgb[s]) for s in seeds if s in rgb])
            if len(dd) > 1:
                h = T975[len(dd) - 1] * dd.std(ddof=1) / np.sqrt(len(dd))
                out[c] = {"mean": float(dd.mean()), "ci95": [float(dd.mean() - h), float(dd.mean() + h)], "n": len(dd)}
            elif len(dd):
                out[c] = {"mean": float(dd.mean()), "n": 1}
        res["per_condition_delta"][arch] = out
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res["gamma"].items():
        print(k, [round(x, 3) for x in v])
    for a, v in sorted(res["per_condition_delta"].items()):
        print(a, {c: (round(x["mean"], 3), [round(y, 3) for y in x.get("ci95", [])]) for c, x in v.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
