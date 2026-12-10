#!/usr/bin/env python3
"""Step 6: build the result tables from the evaluation outputs.

Reads <results>/single_model_results.json and (if present) late_fusion_results.json, and
writes summary.json plus Markdown tables under <results>/tables/:
  main_results.md     mAP50 / mAP50-95 over seeds, paired difference to the same model on RGB
                      (t-interval), parameters, GFLOPs, GPU / CPU latency
  per_condition.md    seed-mean mAP50 per condition
  per_condition_delta.md  paired per-condition difference of every NIR design to the same model on RGB
  late_fusion.md      the two-stream late-fusion reference pipeline

  python scripts/summarize.py                          # tables for your own runs (<work>/results)
  python scripts/summarize.py --results-dir results    # rebuild the paper's tables from the released results
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402
from rgbnir_det.constants import CONDITIONS  # noqa: E402

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
ORDER = ["yolo26n", "yolo26n-acm", "yolo26s", "yolo26s-acm", "yolo26m", "yolo26m-acm", "rtdetr-l"]
INPUT_ORDER = ["rgb", "nir", "rgbn", "joint"]


def fmt(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def single_model_rows(R):
    by = {}
    for e in R.values():
        for mode, m in e["eval"].items():
            by.setdefault((e["arch"], e["input"], mode), {})[e["seed"]] = (m, e)
    rows = []
    for (arch, inp, mode), seeds in by.items():
        ms = [seeds[s][0] for s in sorted(seeds)]
        e0 = next(iter(seeds.values()))[1]
        rgb = by.get((arch.replace("-acm", ""), "rgb", "rgb"), {})
        d = np.array([seeds[s][0]["map50"] - rgb[s][0]["map50"] for s in seeds if s in rgb])
        row = {"arch": arch, "input": inp, "eval_on": mode, "n_seeds": len(ms),
               "map50": float(np.mean([m["map50"] for m in ms])),
               "map50_sd": float(np.std([m["map50"] for m in ms], ddof=1)) if len(ms) > 1 else 0.0,
               "map50_95": float(np.mean([m["map50_95"] for m in ms])),
               "per_condition": {c: float(np.mean([m["per_condition"][c]["map50"] for m in ms])) for c in CONDITIONS},
               "params_M": e0["complexity"]["params_M"], "gflops": e0["complexity"]["gflops_640"],
               "gpu_ms": e0.get("latency", {}).get("gpu_ms"), "cpu_ms": e0.get("latency", {}).get("cpu_ms")}
        if len(d) > 1 and not (inp == "rgb" and "-acm" not in arch):
            h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
            row["delta_vs_rgb"] = {"mean": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)], "values": d.tolist()}
        rows.append(row)
    rows.sort(key=lambda r: (ORDER.index(r["arch"]) if r["arch"] in ORDER else 99, INPUT_ORDER.index(r["input"]), r["eval_on"]))
    return rows


def per_condition_deltas(R):
    """Paired (by seed) per-condition mAP50 difference of each NIR design to the same model on RGB."""
    idx = {(e["arch"], e["input"], e["seed"]): e for e in R.values()}
    designs = {}
    for (arch, inp, seed), e in idx.items():
        base = arch.replace("-acm", "")
        mode = {"rgbn": "rgbn", "joint": "rgb"}.get(inp)
        if mode is None:
            continue
        name = "acm" if arch.endswith("-acm") else ("4-channel" if inp == "rgbn" else "joint (on RGB)")
        designs.setdefault((base, name, arch, inp, mode), []).append(seed)
    out = {}
    for (base, name, arch, inp, mode), seeds in sorted(designs.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1])):
        seeds = [s for s in seeds if (base, "rgb", s) in idx]
        if len(seeds) < 2:
            continue
        res = {}
        for c in CONDITIONS:
            d = np.array([idx[(arch, inp, s)]["eval"][mode]["per_condition"][c]["map50"]
                          - idx[(base, "rgb", s)]["eval"]["rgb"]["per_condition"][c]["map50"] for s in seeds])
            h = T975[len(d) - 1] * d.std(ddof=1) / np.sqrt(len(d))
            res[c] = {"mean": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)]}
        out[(base, name)] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--results-dir", default=None, help="directory with the result JSON files (default: <work>/results)")
    args = ap.parse_args()
    paths.configure_from_args(args)
    rdir = Path(args.results_dir) if args.results_dir else paths.results_dir()
    src = json.loads((rdir / "single_model_results.json").read_text())
    rows = single_model_rows({k: v for k, v in src.items() if not k.startswith("_")})
    (rdir / "tables").mkdir(parents=True, exist_ok=True)

    t = ["| Model | Input | Evaluated on | mAP50 (mean ± s.d.) | mAP50-95 | Δ mAP50 vs same model on RGB [95% CI] | Params (M) | GFLOPs | GPU ms | CPU ms |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dv = r.get("delta_vs_rgb")
        ds = f"{dv['mean']:+.3f} [{dv['ci95'][0]:+.3f}, {dv['ci95'][1]:+.3f}]" if dv else "—"
        t.append(f"| {r['arch']} | {r['input']} | {r['eval_on']} | {r['map50']:.3f} ± {r['map50_sd']:.3f} | {r['map50_95']:.3f} | {ds} | "
                 f"{r['params_M']:.2f} | {r['gflops']:.1f} | {fmt(r['gpu_ms'])} | {fmt(r['cpu_ms'], 1)} |")
    (rdir / "tables" / "main_results.md").write_text("\n".join(t) + "\n")

    c = ["| Model | Input | Evaluated on | Fog | Low light | Rain | Snow |", "|---|---|---|---|---|---|---|"]
    c += [f"| {r['arch']} | {r['input']} | {r['eval_on']} | " + " | ".join(f"{r['per_condition'][k]:.3f}" for k in CONDITIONS) + " |" for r in rows]
    (rdir / "tables" / "per_condition.md").write_text("\n".join(c) + "\n")

    R = {k: v for k, v in src.items() if not k.startswith("_")}
    deltas = per_condition_deltas(R)
    pd = ["| Model | Design | " + " | ".join(f"{c} Δ [95% CI]" for c in CONDITIONS) + " |", "|---|---|" + "---|" * len(CONDITIONS)]
    for (arch, design), v in deltas.items():
        pd.append(f"| {arch} | {design} | " + " | ".join(f"{v[c]['mean']:+.3f} [{v[c]['ci95'][0]:+.3f}, {v[c]['ci95'][1]:+.3f}]" for c in CONDITIONS) + " |")
    for c in CONDITIONS:
        pos = sum(v[c]["mean"] > 0 for v in deltas.values())
        pd.append(f"\n{c}: {pos}/{len(deltas)} designs above RGB")
    (rdir / "tables" / "per_condition_delta.md").write_text("\n".join(pd) + "\n")
    summary = {"rows": rows, "latency_protocol": src.get("_latency_protocol", {}),
               "per_condition_delta": {f"{a}|{d}": v for (a, d), v in deltas.items()}}
    lf_file = rdir / "late_fusion_results.json"
    if lf_file.exists():
        A = json.loads(lf_file.read_text())["aggregate"]
        names = {"rgb": "RGB stream (own threshold)", "nir": "NIR stream (own threshold)", "fused_val_tuned": "Late fusion (WBF), validation-tuned",
                 "fused_calibrated": "Late fusion + temperature scaling", "fused_dev_setting": "Late fusion, development setting",
                 "rgb_dev_conf": "RGB stream at threshold 0.25"}
        lf = ["| Output | mAP50 (mean ± s.d.) | mAP50-95 |", "|---|---|---|"]
        for k, n in names.items():
            key = k if f"{k}.map50" in A else k.replace("nir", "ir")
            if f"{key}.map50" in A:
                lf.append(f"| {n} | {A[key + '.map50']['mean']:.3f} ± {A[key + '.map50']['sd']:.3f} | {A[key + '.map50_95']['mean']:.3f} |")
        if "paired_delta_map50" in A:
            p = A["paired_delta_map50"]
            lf.append(f"| Fused − RGB (paired, 95% CI) | {p['mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | |")
        for mode in ("image", "scene"):
            if f"bootstrap_{mode}" in A:
                b = A[f"bootstrap_{mode}"]["ci95"]
                lf.append(f"| Fused − RGB, {mode} bootstrap 95% CI | [{b[0]:+.3f}, {b[1]:+.3f}] | |")
        (rdir / "tables" / "late_fusion.md").write_text("\n".join(lf) + "\n")
        summary["late_fusion"] = A
    (rdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(t))
    print(f"\ntables written to {rdir / 'tables'}")


if __name__ == "__main__":
    main()
