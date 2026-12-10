#!/usr/bin/env python3
"""
Summarize the single-model study (pipeline_output/single_model/single_model_results.json).

Per (architecture, input): test mAP50 / mAP50-95 mean and s.d. over seeds 42, 7,
123; per-condition mAP50; paired difference to the same architecture on RGB with a
t-interval; parameters and GFLOPs (inference model, BatchNorm folded); batch-1
latency on GPU and CPU. Writes pipeline_output/single_model/summary.md and .json.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline_output" / "single_model" / "single_model_results.json"
OUT = ROOT / "pipeline_output" / "single_model"
T975 = {1: 12.706, 2: 4.303, 3: 3.182}
ORDER = [f"yolo26{s}{v}" for s in "nsml" for v in ("", "-acm", "-cft", "-acmia", "-acmlum")] + ["rtdetr-l"]
CONDS = ["fog", "lowlight", "rain", "snow"]


def main():
    R = {k: v for k, v in json.loads(SRC.read_text()).items() if not k.startswith("_")}
    proto = json.loads(SRC.read_text()).get("_latency_protocol", {})
    rows, by = [], {}
    for e in R.values():
        for mode, m in e["eval"].items():
            by.setdefault((e["arch"], e["input"], mode), {})[e["seed"]] = (m, e)
    for (arch, inp, mode), seeds in by.items():
        ms = [seeds[s][0] for s in sorted(seeds)]
        e0 = next(iter(seeds.values()))[1]
        base_arch = arch.split("-")[0] if arch.startswith("yolo26") else arch
        rgb = by.get((base_arch, "rgb", "rgb"), {})
        paired = [seeds[s][0]["map50"] - rgb[s][0]["map50"] for s in seeds if s in rgb]
        d = np.array(paired) if paired else None
        row = {
            "arch": arch, "input": inp, "eval_on": mode, "n_seeds": len(ms),
            "map50": float(np.mean([m["map50"] for m in ms])), "map50_sd": float(np.std([m["map50"] for m in ms], ddof=1)) if len(ms) > 1 else 0.0,
            "map50_95": float(np.mean([m["map50_95"] for m in ms])),
            "per_condition": {c: float(np.mean([m["per_condition"][c]["map50"] for m in ms])) for c in CONDS},
            "params_M": e0["complexity"]["params_M"], "gflops": e0["complexity"]["gflops_640"],
            "gpu_ms": e0.get("latency", {}).get("gpu_ms"), "cpu_ms": e0.get("latency", {}).get("cpu_ms"),
        }
        if d is not None and len(d) > 1 and not (arch == base_arch and inp == "rgb"):
            h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
            row["delta_vs_rgb"] = {"mean": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)], "values": d.tolist()}
        rows.append(row)
    key = lambda r: (ORDER.index(r["arch"]) if r["arch"] in ORDER else 99, ["rgb", "nir", "rgbn", "joint"].index(r["input"]), r["eval_on"])
    rows.sort(key=key)
    (OUT / "summary.json").write_text(json.dumps({"rows": rows, "latency_protocol": proto}, indent=1))

    lines = ["| Model | Input | Evaluated on | mAP50 (mean ± s.d., 3 seeds) | mAP50-95 | Δ mAP50 vs same model on RGB [95% CI] | Params (M) | GFLOPs | GPU ms | CPU ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dv = r.get("delta_vs_rgb")
        ds = f"{dv['mean']:+.3f} [{dv['ci95'][0]:+.3f}, {dv['ci95'][1]:+.3f}]" if dv else "—"
        lines.append(f"| {r['arch']} | {r['input']} | {r['eval_on']} | {r['map50']:.3f} ± {r['map50_sd']:.3f} | {r['map50_95']:.3f} | {ds} | "
                     f"{r['params_M']:.2f} | {r['gflops']:.1f} | " + (f"{r['gpu_ms']:.2f} | {r['cpu_ms']:.1f} |" if r['gpu_ms'] is not None else "– | – |"))
    lines += ["", "Per-condition mAP50 (seed mean):", "", "| Model | Input | Eval | Fog | Low light | Rain | Snow |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        pc = r["per_condition"]
        lines.append(f"| {r['arch']} | {r['input']} | {r['eval_on']} | " + " | ".join(f"{pc[c]:.3f}" for c in CONDS) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
