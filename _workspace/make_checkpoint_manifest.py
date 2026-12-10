#!/usr/bin/env python3
"""Write git/docs/checkpoints_manifest.tsv: every weight file in the project with its role in the paper.

Reads git/_workspace/weights_manifest.tsv (SHA-256 of all 946 weights, computed before any change).
Also checks that every checkpoint path the evaluation scripts hard-code exists on disk.
"""
import csv
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/saurabh/Sourabh/vehicle (Copy)")
rows = list(csv.DictReader(open(ROOT / "git/_workspace/weights_manifest.tsv"), delimiter="\t"))

# files that evaluate_all_stages.py / evaluate_vehicle.py / tests/stage1_model_sizes.txt load for Table 2
S = "scripts/checkpoints/"
STAGE1_SINGLE = {S + "separate/" + p for p in (
    "faster_rcnn_rgb/faster_rcnn_rgb_best.pt", "faster_rcnn_nir/faster_rcnn_nir_best.pt", "fcos_rgb/fcos_best.pt", "fcos_nir/fcos_best.pt",
    "retinanet_rgb3/retinanet_rgb_best.pt", "retinanet_nir/retinanet_nir_best.pt", "def_detr_rgb/def_detr_best.pt", "def_detr_nir/def_detr_best.pt",
    "rtdetr_rgb/weights/best.pt", "rtdetr_nir/weights/best.pt", "yolov5xu_rgb_best.pt", "yolov5xu_nir_best.pt")}
STAGE1_INPUT = {S + "stage2/" + p for p in (
    "yolov5xu_fusion_rgb_best.pt", "faster_rcnn/faster_rcnn_fusion_best.pt", "fcos_fusion/fcos_fusion_best.pt", "retinanet_fusion/retinanet_fusion_best.pt",
    "rtdetr_fusion/rtdetr_fusion_best.pt", "def_rtdetr_fusion/def_detr_fusion_best.pt")}
STAGE1_FEATURE = {S + "stage3/" + p for p in (
    "faster_rcnn_stage3/faster_rcnn_stage3_best.pt", "fcos_stage3/fcos_stage3_best.pt", "retinanet_stage3/retinanet_stage3_best.pt",
    "defrtdetr_stage3/def_detr_feature_fusion_best.pt")}
STAGE3_RTDETR_CHECK = {S + "stage3/rtdetr_stage3/rtdetr_rgb_stream/weights/best.pt", S + "stage3/rtdetr_stage3/rtdetr_ir_stream/weights/best.pt"}


def role(p):
    n = p.split("/")
    if p in STAGE1_SINGLE: return "paper Table 2: Stage 1 single band"
    if p in STAGE1_INPUT: return "paper Table 2: Stage 1 input-level fusion"
    if p in STAGE1_FEATURE: return "paper Table 2: Stage 1 feature-level fusion"
    if p in STAGE3_RTDETR_CHECK: return "check used by stage1_late_fusion.py (reproduces 0.5911)"
    if p.startswith("pipeline_output/archive_fixed_dataorder_2026-10-06/"): return "superseded: trained before the data-loader seed fix"
    if p.startswith("github_release_assets/checkpoints/"): return "release candidate set; superseded models, NOT the paper's (see DISCREPANCIES D1)"
    if p.startswith("pipeline_output/single_model/runs/"):
        return "paper Stage 2 (Tables 3 and 5, Figs 2-4)" if n[-1] == "best.pt" else "paper Stage 2 run, last epoch (not used for reporting)"
    if p.startswith("pipeline_output/rasmd/runs_official/"):
        return "paper Table 4: RASMD official-split control" if n[-1] == "best.pt" else "RASMD official-split run, last epoch (not used for reporting)"
    if p.startswith("pipeline_output/rasmd/runs/"):
        return "paper Table 4: RASMD" if n[-1] == "best.pt" else "RASMD run, last epoch (not used for reporting)"
    if p.startswith("pipeline_output/leakfree/runs/"):
        return "paper Table 3: RT-DETR-L RGB/NIR streams, late fusion" if n[-1] == "best.pt" else "late-fusion stream, last epoch (not used for reporting)"
    if p.startswith("pipeline_output/stage1_dual/runs/"):
        return "paper Table 2: Stage 1 feature fusion (RT-DETR-X, YOLOv5xu)" if n[-1] == "best.pt" else "Stage 1 dual-stream run, last epoch (not used for reporting)"
    if re.search(r"_epoch_\d+\.pt$", p): return "intermediate per-epoch checkpoint (Stage 1 training)"
    if p.startswith("best_model_eval/") and n[-1] in ("rtdetr-l.pt", "yolo26n.pt"): return "third-party COCO-pretrained initialisation (rtdetr-l.pt is loaded by train_single_model.py)"
    if p.startswith("best_model_eval/"): return "exploratory experiment, Sept 2026 (not in the paper)"
    if "/" not in p or re.search(r"/(rtdetr-x|rtdetr-l|yolo26n|yolov5xu)\.pt$", p): return "third-party COCO-pretrained initialisation (Ultralytics)"
    if p.startswith("runs/"): return "Stage 1 copy of a checkpoint in scripts/checkpoints/separate"
    if p.startswith("scripts/checkpoints/"): return "Stage 1-3 development: last / duplicate / auxiliary checkpoint"
    return "other"


missing = sorted(p for p in STAGE1_SINGLE | STAGE1_INPUT | STAGE1_FEATURE | STAGE3_RTDETR_CHECK if not (ROOT / p).is_file())
known = {r["path"] for r in rows}
out = ROOT / "git/docs/checkpoints_manifest.tsv"
out.parent.mkdir(exist_ok=True)
cnt, size = Counter(), Counter()
with open(out, "w") as f:
    f.write("role\tpath\tbytes\tsha256\tover_100MB_git_limit\n")
    for r in rows:
        ro = role(r["path"])
        cnt[ro] += 1
        size[ro] += int(r["bytes"])
        f.write(f"{ro}\t{r['path']}\t{r['bytes']}\t{r['sha256']}\t{'yes' if int(r['bytes']) > 100_000_000 else 'no'}\n")
print(f"{len(rows)} weights -> {out}")
for k, v in sorted(cnt.items(), key=lambda kv: -size[kv[0]]):
    print(f"{v:4d} {size[k] / 1e9:8.3f} GB  {k}")
print("hard-coded evaluator checkpoint paths missing on disk:", missing or "none")
print("paper-relevant paths not in the manifest:", sorted(p for p in STAGE1_SINGLE | STAGE1_INPUT | STAGE1_FEATURE if p not in known) or "none")
