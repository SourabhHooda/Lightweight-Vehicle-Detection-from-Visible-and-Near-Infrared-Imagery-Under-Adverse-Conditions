#!/usr/bin/env python3
"""Check the numbers printed in the manuscript against the released result files.

Added during repository preparation. It is NOT part of the pipeline that produced the paper and
it never writes to pipeline_output/ or tests/. Everything is recomputed from the raw per-run
JSON (per-seed values), then compared with what the paper prints, at the paper's precision.

  python tools/verify_manuscript_numbers.py --pdf /path/to/manuscript_springer_LNCS.pdf
  python tools/verify_manuscript_numbers.py --paper-text paper.txt        # output of: pdftotext -layout paper.pdf paper.txt

Needs `pdftotext` (poppler) only when --pdf is used. Standard library otherwise.
Exit status 1 if any comparison fails.
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PO = ROOT / "pipeline_output"
SEEDS = (42, 7, 123)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # two-sided 95% t quantile by degrees of freedom, as in the pipeline's scripts

results = []  # (status, label, detail)


def check(ok, label, detail=""):
    results.append(("PASS" if ok else "FAIL", label, detail))


def info(label, detail):
    results.append(("INFO", label, detail))


def num(s):
    return float(s.replace("−", "-").replace("∗", "").replace("*", "").replace("+", "").replace(",", ""))


def close(paper, value, dec):
    """True if `value` rounds to `paper` at `dec` decimals (tolerance of half a unit in the last place)."""
    return abs(paper - value) <= 0.5 * 10 ** (-dec) + 1e-9


def decimals(token):
    t = token.replace("−", "-").replace("∗", "")
    return len(t.split(".")[1]) if "." in t else 0


def mean(x):
    return sum(x) / len(x)


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def paired(a, b):
    """mean difference a-b over seeds and its 95% t-interval."""
    d = [x - y for x, y in zip(a, b)]
    m, h = mean(d), T975[len(d) - 1] * sd(d) / math.sqrt(len(d))
    return m, m - h, m + h


R = json.load(open(PO / "single_model" / "single_model_results.json"))
RAS = json.load(open(PO / "rasmd" / "rasmd_results.json"))
LF = json.load(open(PO / "leakfree" / "leakfree_results.json"))
REL = json.load(open(ROOT / "github" / "results" / "summary.json"))  # carries the idle-machine latency rows


def runs(arch, inp):
    return [R[f"{arch}_{inp}_seed{s}"] for s in SEEDS]


def vals(arch, inp, mode, key="map50"):
    return [r["eval"][mode][key] for r in runs(arch, inp)]


def cond_vals(arch, inp, mode, cond):
    return [r["eval"][mode]["per_condition"][cond]["map50"] for r in runs(arch, inp)]


# --------------------------------------------------------------------------- paper text
def paper_text(a):
    if a.paper_text:
        return Path(a.paper_text).read_text()
    out = subprocess.run(["pdftotext", "-layout", a.pdf, "-"], capture_output=True, text=True, check=True).stdout
    return out


def block(text, start, end):
    i = text.index(start)
    return text[i: text.index(end, i)]


# --------------------------------------------------------------------------- Table 1
def table1(text):
    b = block(text, "Table 1.", "2.3")
    man = json.load(open(PO / "leakfree" / "split_manifest.json"))
    cc = man["class_counts"]
    names = {"Vehicle-fallback": "vehicle_fallback", "Car": "car", "Motorcycle": "motorcycle", "Truck": "truck",
             "Autorickshaw": "autorickshaw", "Bus": "bus"}
    for line in b.splitlines():
        m = re.match(r"\s*(Vehicle-fallback|Car|Motorcycle|Truck|Autorickshaw|Bus)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)", line)
        if m:
            n = names[m.group(1)]
            for split, tok in zip(("train", "val", "test"), m.groups()[1:]):
                check(int(tok.replace(",", "")) == cc[split][n], f"Table 1 {m.group(1)} {split}", f"paper {tok} file {cc[split][n]}")
    m = re.search(r"Bicycle / Caravan / Trailer\s+(\d+) / (\d+) / (\d+)\s+(\d+) / (\d+) / (\d+)\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", b)
    if m:
        g = list(map(int, m.groups()))
        for split, trio in zip(("train", "val", "test"), (g[0:3], g[3:6], g[6:9])):
            have = [cc[split]["bicycle"], cc[split]["caravan"], cc[split]["trailer"]]
            check(trio == have, f"Table 1 bicycle/caravan/trailer {split}", f"paper {trio} file {have}")
    m = re.search(r"Images\s+([\d,]+)\s+(\d+)\s+(\d+)", b)
    if m:
        for split, tok in zip(("train", "val", "test"), m.groups()):
            check(int(tok.replace(",", "")) == man["n_images"][split], f"Table 1 images {split}", f"paper {tok} file {man['n_images'][split]}")


# --------------------------------------------------------------------------- Table 2
def table2(text):
    b = block(text, "Table 2.", "5.1")
    stage = {}
    for row in csv.DictReader(open(ROOT / "tests" / "eval_results_all_stages.csv")):
        stage[(row["stage"], row["model"], row["modality"])] = float(row["overall_map50"])
    late = {(r["family"], r["output"]): float(r["overall_map50"]) for r in csv.DictReader(open(ROOT / "tests" / "stage1_late_fusion.csv"))}
    dual = {r["run"].split("-dual")[0].replace("rtdetr-x", "rtdetr"): float(r["overall_map50"]) for r in csv.DictReader(open(ROOT / "tests" / "stage1_dual_results.csv"))}
    fam = {"RT-DETR": "rtdetr", "Faster R-CNN": "faster_rcnn", "YOLOv5": "yolov5xu", "RetinaNet": "retinanet", "FCOS": "fcos", "Deformable DETR": "def_detr"}
    for line in b.splitlines():
        m = re.match(r"\s*(RT-DETR|Faster R-CNN|YOLOv5|RetinaNet|FCOS|Deformable DETR)\s+([\d.\s]+)$", line)
        if not m:
            continue
        f = fam[m.group(1)]
        paper = list(map(float, m.group(2).split()))
        feat = dual.get(f, stage.get(("stage3", f, "dual_stream")))
        src = [stage[("stage1", f, "rgb")], stage[("stage1", f, "nir")], stage[("stage2", f, "fusion")], feat, late[(f, "late")]]
        for col, p, s in zip(("RGB", "NIR", "Input", "Feature", "Late"), paper, src):
            check(close(p, s, 3), f"Table 2 {m.group(1)} {col}", f"paper {p:.3f} file {s:.4f}")


# --------------------------------------------------------------------------- Table 3
INPUTS = {"RGB": ("{a}", "rgb", "rgb"), "4-channel": ("{a}", "rgbn", "rgbn"), "ACM": ("{a}-acm", "rgbn", "rgbn"),
          "Joint (on RGB)": ("{a}", "joint", "rgb"), "CFT": ("{a}-cft", "rgbn", "rgbn"),
          "Gated ACM": ("{a}-acmia", "rgbn", "rgbn"), "Luminance control": ("{a}-acmlum", "rgbn", "rgbn")}
DETECTORS = {"YOLO26-n": "yolo26n", "YOLO26-s": "yolo26s", "YOLO26-m": "yolo26m", "YOLO26-l": "yolo26l", "RT-DETR-L": "rtdetr-l"}
NUM = r"([−+-]?\d+\.\d+)"
ROW = re.compile(r"^\s*(?:(YOLO26-[nsml]|RT-DETR-L(?: ×2)?)\s+)?(RGB|4-channel|ACM|Joint \(on RGB\)|CFT|Gated ACM|Luminance control|Late fusion)\s+"
                 r"(\d\.\d{3}) ± (\d\.\d{3})\s+(\d\.\d{3})\s+(?:–|" + NUM + r" \[" + NUM + r", " + NUM + r"\])\s+(\d+\.\d+)\s+(\d+\.\d)\s+(\d+\.\d)\s+(\d+\.\d|–)")


def rel_latency(arch, inp, mode):
    for r in REL["rows"]:
        if r["arch"] == arch and r["input"] == inp and r["eval_on"] == mode:
            return r.get("gpu_ms"), r.get("cpu_ms")
    return None, None


def table3(text):
    b = block(text, "Table 3.", "Fig. 2.")
    det = None
    n_rows = 0
    for line in b.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        d, label, mu, s, m95, dl, lo, hi, params, gf, gpu, cpu = m.groups()
        det = d or det
        if label == "Late fusion":
            agg = LF["aggregate"]
            check(close(float(mu), agg["fused_val_tuned.map50"]["mean"], 3) and close(float(s), agg["fused_val_tuned.map50"]["sd"], 3),
                  "Table 3 RT-DETR-L x2 late fusion mAP50", f"paper {mu} +- {s}; file {agg['fused_val_tuned.map50']['mean']:.4f} +- {agg['fused_val_tuned.map50']['sd']:.4f}")
            check(close(float(m95), agg["fused_val_tuned.map50_95"]["mean"], 3), "Table 3 late fusion mAP50-95", f"paper {m95}")
            dm, lo_, hi_ = paired(agg["fused_val_tuned.map50"]["values"], agg["rgb.map50"]["values"])
            check(close(num(dl), dm, 3) and close(num(lo), lo_, 3) and close(num(hi), hi_, 3), "Table 3 late fusion delta",
                  f"paper {dl} [{lo}, {hi}]; recomputed {dm:+.4f} [{lo_:+.4f}, {hi_:+.4f}]")
            continue
        n_rows += 1
        a = DETECTORS[det.replace(" ×2", "")]
        tmpl, inp, mode = INPUTS[label]
        arch = tmpl.format(a=a)
        tag = f"Table 3 {det} {label}"
        x = vals(arch, inp, mode)
        check(close(float(mu), mean(x), 3) and close(float(s), sd(x), 3), tag + " mAP50", f"paper {mu} +- {s}; recomputed {mean(x):.4f} +- {sd(x):.4f}")
        check(close(float(m95), mean(vals(arch, inp, mode, "map50_95")), 3), tag + " mAP50-95", f"paper {m95}")
        if dl is not None:
            dm, lo_, hi_ = paired(x, vals(a, "rgb", "rgb"))
            dec = decimals(dl)
            ok = close(num(dl), dm, dec) and close(num(lo), lo_, decimals(lo)) and close(num(hi), hi_, decimals(hi))
            check(ok, tag + " delta vs RGB", f"paper {dl} [{lo}, {hi}]; recomputed {dm:+.4f} [{lo_:+.4f}, {hi_:+.4f}]")
        cx = runs(arch, inp)[0]["complexity"]
        check(close(float(params), cx["params_M"], 2) and close(float(gf), cx["gflops_640"], 1), tag + " params/GFLOPs", f"paper {params}M {gf}G; file {cx['params_M']:.2f}M {cx['gflops_640']:.1f}G")
        g_rel, c_rel = rel_latency(arch, inp, mode)
        if g_rel is not None:
            ok = close(float(gpu), g_rel, 1) and (cpu == "–" or close(float(cpu), c_rel, 1))
            check(ok, tag + " latency vs github/results/summary.json", f"paper {gpu}/{cpu} ms; file {g_rel:.2f}/{c_rel:.1f} ms")
        g_raw = [runs(arch, inp)[0]["latency"].get("gpu_ms"), runs(arch, inp)[0]["latency"].get("cpu_ms")]
        if arch.startswith(("yolo26l", "rtdetr-l")) and g_raw[0] is not None and not (close(float(gpu), g_raw[0], 1) and close(float(cpu), g_raw[1], 1)):
            info(tag + " latency differs from pipeline_output/single_model/single_model_results.json",
                 f"paper {gpu}/{cpu} ms; raw {g_raw[0]:.2f}/{g_raw[1]:.1f} ms (raw values for YOLO26-l / joint RT-DETR-L were taken on a shared GPU)")
    check(n_rows == 26, "Table 3 parsed rows (26 expected: 7+7+7+2+3, plus the late-fusion row)", f"parsed {n_rows}")


# --------------------------------------------------------------------------- Table 4 (RASMD)
def rasmd_vals(tag):
    return [RAS[f"{tag}_seed{s}"]["eval"]["map50"] for s in SEEDS]


def table4(text):
    b = block(text, "Table 4.", "and -m. In snow")
    toks = re.findall(r"(YOLO26-[nsm](?:, official)?)|([−+-]?\d\.\d+)(\s?∗)?", b)
    rows, cur = {}, None
    for name, number, star in toks:
        if name:
            cur = name
            rows[cur] = []
        elif cur is not None and number:
            rows[cur].append((number, bool(star.strip()) if star else False))
    for det, cells in rows.items():
        a = det.split(",")[0].lower().replace("yolo26-", "yolo26")
        off = det.endswith("official")
        pre = "official" if off else "ours"
        rgb = rasmd_vals(f"{pre}/{a}_rgb")
        check(close(float(cells[0][0]), mean(rgb), 3), f"Table 4 {det} RGB mAP50", f"paper {cells[0][0]}; recomputed {mean(rgb):.4f}")
        cand = {"SWIR": rasmd_vals(f"{pre}/{a}_swir"), "Late": rasmd_vals(f"{pre}/{a}_late")}
        if not off:
            cand["4-channel"] = rasmd_vals(f"ours/{a}_rgbn")
            cand["ACM"] = rasmd_vals(f"ours/{a}-acm_rgbn")
            order = ["SWIR", "4-channel", "ACM", "Late"]
        else:
            order = ["SWIR", "Late"]
        for col, (tok, star) in zip(order, cells[1:]):
            dm, lo, hi = paired(cand[col], rgb)
            sig = lo > 0 or hi < 0
            check(close(num(tok), dm, 3) and sig == star, f"Table 4 {det} {col} delta (+significance mark)",
                  f"paper {tok}{'*' if star else ''}; recomputed {dm:+.4f} [{lo:+.3f}, {hi:+.3f}] significant={sig}")


# --------------------------------------------------------------------------- Table 5 and the selection rule
def table5(text):
    b = block(text, "Table 5.", "Deployment.")
    body = b[b.index("Joint model"):]
    joint ={"YOLO26-n": "yolo26n", "YOLO26-s": "yolo26s", "YOLO26-m": "yolo26m", "YOLO26-l": "yolo26l", "RT-DETR-L": "rtdetr-l"}
    stream = re.findall(r"(YOLO26-[nsml]|RT-DETR-L)|(\d+\.\d+)(∗?)", body[body.index("YOLO26-n"):])
    rows, cur = {}, None
    for name, number, star in stream:
        if name:
            cur = name
            rows[cur] = []
        elif cur:
            rows[cur].append((number, bool(star)))
    val = {a: {m: [R[f"{a}_joint_seed{s}"]["eval"][m]["val_ap50"] for s in SEEDS] for m in ("rgb", "nir")} for a in joint.values()}
    best = {m: max(val, key=lambda a: mean(val[a][m])) for m in ("rgb", "nir")}
    info("Table 5 most accurate joint model on validation", str(best))
    for det, a in joint.items():
        cells = rows[det]
        gf, cpu, vr, vn, tr, tn = cells[:6]
        cx = R[f"{a}_joint_seed42"]["complexity"]["gflops_640"]
        check(close(float(gf[0]), cx, 1), f"Table 5 {det} GFLOPs", f"paper {gf[0]}; file {cx:.1f}")
        for m, cell in (("rgb", vr), ("nir", vn)):
            dm, lo, hi = paired(val[a][m], val[best[m]][m]) if a != best[m] else (0, 0, 0)
            sig_below = (hi < 0) if a != best[m] else False
            check(close(float(cell[0]), mean(val[a][m]), 3) and sig_below == cell[1], f"Table 5 {det} validation {m.upper()} (+significance mark)",
                  f"paper {cell[0]}{'*' if cell[1] else ''}; recomputed {mean(val[a][m]):.4f}, diff to best {dm:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        for m, cell in (("rgb", tr), ("nir", tn)):
            check(close(float(cell[0]), mean(vals(a, "joint", m)), 3), f"Table 5 {det} test {m.upper()}", f"paper {cell[0]}; recomputed {mean(vals(a, 'joint', m)):.4f}")
    # the rule: fewest GFLOPs whose validation mAP50 is not significantly below the best on EITHER band
    ok_models = []
    for a in joint.values():
        below = False
        for m in ("rgb", "nir"):
            if a != best[m] and paired(val[a][m], val[best[m]][m])[2] < 0:
                below = True
        if not below:
            ok_models.append((R[f"{a}_joint_seed42"]["complexity"]["gflops_640"], a))
    sel = min(ok_models)[1]
    check(sel == "yolo26l", "Selection rule picks YOLO26-l", f"candidates not significantly below the best on both bands: {sorted(ok_models)}")


# --------------------------------------------------------------------------- Fig. 3 / Sect. 5.3 / in-text claims
def conditions(text):
    designs = []
    for a in ("yolo26n", "yolo26s", "yolo26m"):
        designs += [(f"{a} 4-channel", a, "rgbn", "rgbn"), (f"{a} ACM", f"{a}-acm", "rgbn", "rgbn"), (f"{a} joint", a, "joint", "rgb")]
    designs.append(("rtdetr-l 4-channel", "rtdetr-l", "rgbn", "rgbn"))
    base_arch = lambda a: re.sub(r"-(acm|acmia|acmlum|cft)$", "", a)
    above = {c: 0 for c in ("fog", "lowlight", "rain", "snow")}
    sig = []
    for name, a, inp, mode in designs:
        for c in above:
            dm, lo, hi = paired(cond_vals(a, inp, mode, c), cond_vals(base_arch(a), "rgb", "rgb", c))
            above[c] += dm > 0
            if lo > 0 or hi < 0:
                sig.append((name, c, round(dm, 3)))
    check(list(above.values()) == [4, 6, 6, 4], "Fig. 3: designs above RGB per condition (fog, low light, rain, snow)", f"paper 4,6,6,4 of 10; recomputed {list(above.values())} of {len(designs)}")
    check(len(sig) == 3, "Sect. 5.3: paired intervals excluding zero", f"paper 3 of 40; recomputed {len(sig)} of {4 * len(designs)}: {sig}")
    allm = []
    for name, a, inp, mode in designs + [("gated n", "yolo26n-acmia", "rgbn", "rgbn"), ("gated s", "yolo26s-acmia", "rgbn", "rgbn"), ("gated m", "yolo26m-acmia", "rgbn", "rgbn"),
                                          ("cft n", "yolo26n-cft", "rgbn", "rgbn"), ("cft s", "yolo26s-cft", "rgbn", "rgbn"), ("cft m", "yolo26m-cft", "rgbn", "rgbn"),
                                          ("joint l", "yolo26l", "joint", "rgb"), ("joint rtdetr", "rtdetr-l", "joint", "rgb")]:
        allm.append(paired(vals(a, inp, mode), vals(base_arch(a), "rgb", "rgb"))[0])
    check(close(-0.012, min(allm), 3) and close(0.008, max(allm), 3), "Abstract: NIR-design differences span -0.012 to +0.008", f"recomputed {min(allm):+.4f} to {max(allm):+.4f} (luminance control excluded: it has no NIR)")


def selected_model():
    a = "yolo26l"
    j_rgb, j_nir = vals(a, "joint", "rgb"), vals(a, "joint", "nir")
    check(close(0.575, mean(j_rgb), 3) and close(0.006, sd(j_rgb), 3) and close(0.544, mean(j_nir), 3) and close(0.004, sd(j_nir), 3),
          "Sect. 5.6 / abstract: selected model test mAP50", f"recomputed RGB {mean(j_rgb):.4f}+-{sd(j_rgb):.4f}, NIR {mean(j_nir):.4f}+-{sd(j_nir):.4f}")
    paper = {"rgb": [0.601, 0.596, 0.642, 0.379], "nir": [0.573, 0.567, 0.607, 0.333]}
    for m in ("rgb", "nir"):
        have = [mean(cond_vals(a, "joint", m, c)) for c in ("fog", "lowlight", "rain", "snow")]
        check(all(close(p, h, 3) for p, h in zip(paper[m], have)), f"Sect. 5.6 per-condition mAP50 on {m.upper()}", f"paper {paper[m]}; recomputed {[round(h, 3) for h in have]}")
    rt = "rtdetr-l"
    check(close(0.010, mean(vals(rt, "joint", "rgb")) - mean(j_rgb), 3) and close(0.008, mean(vals(rt, "joint", "nir")) - mean(j_nir), 3), "Sect. 5.6: within 0.010 and 0.008 of joint RT-DETR-L", "from raw per-seed values")
    g_l, g_r = R["yolo26l_joint_seed42"]["complexity"]["gflops_640"], R["rtdetr-l_joint_seed42"]["complexity"]["gflops_640"]
    check(round(100 * g_l / g_r) == 83, "Sect. 5.6: 83% of joint RT-DETR-L GFLOPs", f"{100 * g_l / g_r:.1f}%")
    check(round(100 * g_l / 232.4) == 37, "Sect. 5.6: 37% of RT-DETR-X (232 GFLOPs)", f"{100 * g_l / 232.4:.1f}% (232.4 from tests/stage1_model_sizes.txt)")
    lf = LF["aggregate"]
    ci_i, ci_s = lf["bootstrap_image"]["ci95"], lf["bootstrap_scene"]["ci95"]
    check(all(close(p, v, 3) for p, v in zip((-0.024, -0.012), ci_i)) and all(close(p, v, 3) for p, v in zip((-0.023, -0.013), ci_s)),
          "Sect. 5.2: late fusion image / scene bootstrap intervals", f"file image {[round(v, 4) for v in ci_i]} scene {[round(v, 4) for v in ci_s]}")
    lat = {r["arch"] + r["input"] + r["eval_on"]: r for r in REL["rows"]}
    cpu_l, cpu_r = lat["yolo26ljointrgb"]["cpu_ms"], lat["rtdetr-ljointrgb"]["cpu_ms"]
    check(round(100 * cpu_l / cpu_r) == 64, "Sect. 5.6: 64% of joint RT-DETR-L CPU latency", f"{100 * cpu_l / cpu_r:.1f}% from github/results/summary.json ({cpu_l} / {cpu_r:.1f} ms)")


def rasmd_split():
    m = json.load(open(PO / "rasmd" / "split_manifest.json"))
    n = {k: sum(v.values()) for k, v in m["images"].items()}
    check((n["train"], n["val"], n["test"]) == (3245, 548, 925), "Sect. 3: RASMD split sizes 3,245 / 548 / 925", f"manifest {n}")
    check((m["images"]["test"]["rain"], m["images"]["test"]["snow"]) == (40, 38), "Sect. 3: RASMD test has 40 rain and 38 snow images", str(m["images"]["test"]))
    lc = m["leakage_check"]
    check((m["n_stretches"], lc["official_split_test_frames_corr_gt_0.95"], lc["official_test_n"], lc["new_split_test_frames_corr_gt_0.95"]) == (105, 145, 944, 2),
          "Sect. 3: 105 stretches; 145 of 944 official test frames above 0.95; 2 remain", f"manifest {m['n_stretches']}, {lc}")


def protocol_claims():
    """Sect. 6 'Protocol': the confidence-threshold example and the old-seeding pattern."""
    A = json.load(open(PO / "analysis" / "analysis_results.json"))  # development-split analysis of September 2026 (before the seed fix)
    f3, r3 = mean([A[s]["fused"]["map50"] for s in ("seed42", "seed7", "seed123")]), mean([A[s]["rgb"]["map50"] for s in ("seed42", "seed7", "seed123")])
    f1, r1 = A["seed42"]["fused"]["map50"], A["seed42"]["rgb"]["map50"]
    own = max(c["rgb"] for c in A["conf_sweep"])
    check(close(0.595, f3, 3) and close(0.588, r3, 3), "Sect. 6: 'three-seed repeat': late fusion 0.595 vs RGB 0.588 at conf 0.25",
          f"three-seed means are fused {f3:.4f} vs RGB {r3:.4f}; the paper's 0.595 / 0.588 equal SEED 42 alone ({f1:.4f} / {r1:.4f}); RGB at its best threshold in the sweep {own:.4f}")
    check(close(0.609, own, 3), "Sect. 6: RGB reaches 0.609 at its own threshold (seed 42 sweep)", f"{own:.4f}")
    old = json.load(open(PO / "archive_fixed_dataorder_2026-10-06" / "single_model" / "single_model_results.json"))
    designs = [("{a}", "rgbn", "rgbn"), ("{a}-acm", "rgbn", "rgbn"), ("{a}", "joint", "rgb")]
    low = fog = n = 0
    for a in ("yolo26n", "yolo26s", "yolo26m"):
        for tmpl, inp, mode in designs:
            for cond in ("lowlight", "fog"):
                d, _, _ = paired([old[f"{tmpl.format(a=a)}_{inp}_seed{s}"]["eval"][mode]["per_condition"][cond]["map50"] for s in SEEDS],
                                 [old[f"{a}_rgb_seed{s}"]["eval"]["rgb"]["per_condition"][cond]["map50"] for s in SEEDS])
                if cond == "lowlight": low += d > 0
                else: fog += d < 0
        n += 3
    info("Sect. 6: archived fixed-data-order runs, 9 YOLO26 NIR designs (the paper counts ten, incl. RT-DETR-L 4-channel)", f"above RGB in low light: {low}/{n}; below RGB in fog: {fog}/{n}")


def learned_fusion():
    """Sect. 5.4: what the fusion models learned (gamma, gate, luminance control). The relative feature change (18-33 %, 0.2-6.5 %) is not stored anywhere and is not checked."""
    RA = json.load(open(PO / "single_model" / "review_analysis.json"))
    g = {k: [abs(x) for x in v] for k, v in RA["gamma"].items()}
    acm = [x for k, v in g.items() if "-acm_" in k for x in v]
    cft = [x for k, v in g.items() if "-cft_" in k for x in v]
    check(close(0.12, min(acm), 2) and close(0.20, max(acm), 2), "Sect. 5.4: ACM |gamma| ranges 0.12 to 0.20", f"recomputed {min(acm):.3f} to {max(acm):.3f} over {len(acm)} values")
    check(round(max(cft), 2) <= 0.01, "Sect. 5.4: CFT |gamma| stays at or below 0.01 (at the paper's precision)", f"max {max(cft):.4f}")
    gates = [c["mean"] for run in RA["gate"].values() for c in run.values()]
    check(min(gates) >= 0.99, "Sect. 5.4: illumination gate w >= 0.99 in every condition", f"min per-run per-condition mean {min(gates):.4f}")
    lum_gap, acm_gap = [], {}
    for a in ("yolo26n", "yolo26s", "yolo26m"):
        rgb = vals(a, "rgb", "rgb")
        lum_gap.append(paired(vals(f"{a}-acmlum", "rgbn", "rgbn"), rgb)[0])
        acm_gap[a] = paired(vals(f"{a}-acm", "rgbn", "rgbn"), vals(f"{a}-acmlum", "rgbn", "rgbn"))
    check(close(-0.019, min(lum_gap), 3) and close(-0.005, max(lum_gap), 3), "Sect. 5.4: luminance control trails RGB by 0.005 to 0.019", f"recomputed {[round(x, 4) for x in lum_gap]}")
    gaps = [v[0] for v in acm_gap.values()]
    check(close(0.011, min(gaps), 3) and close(0.018, max(gaps), 3), "Sect. 5.4: ACM with NIR beats the luminance control by 0.011 to 0.018", f"recomputed {[round(x, 4) for x in gaps]}")
    m, lo, hi = acm_gap["yolo26s"]
    check(close(0.006, lo, 3) and close(0.031, hi, 3) and lo > 0, "Sect. 5.4: significant for YOLO26-s, [+0.006, +0.031]", f"recomputed [{lo:+.4f}, {hi:+.4f}]")
    others = [v for a, v in acm_gap.items() if a != "yolo26s"]
    check(all(v[1] < 0 < v[2] for v in others), "Sect. 5.4: not significant for YOLO26-n and -m", str([(round(v[1], 3), round(v[2], 3)) for v in others]))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pdf")
    g.add_argument("--paper-text")
    ap.add_argument("--verbose", action="store_true", help="also list every passing comparison")
    a = ap.parse_args()
    text = paper_text(a)
    for fn in (table1, table2, table3, table4, table5):
        try:
            fn(text)
        except Exception as e:  # keep going; a parse failure must be visible, not silent
            results.append(("FAIL", fn.__name__ + " could not be evaluated", f"{type(e).__name__}: {e}"))
    conditions(text)
    selected_model()
    rasmd_split()
    protocol_claims()
    learned_fusion()
    n = {k: sum(1 for r in results if r[0] == k) for k in ("PASS", "FAIL", "INFO")}
    for status, label, detail in results:
        if status != "PASS":
            print(f"[{status}] {label}: {detail}")
    print(f"\n{n['PASS']} passed, {n['FAIL']} failed, {n['INFO']} informational")
    if "--verbose" in sys.argv:
        for status, label, detail in results:
            if status == "PASS":
                print(f"[PASS] {label}: {detail}")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
