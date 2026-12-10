# Experiments and results

Everything below is taken from the project's result files, run configurations (`args.yaml`) and the authors' working notes; the provenance of
each statement is in [`CODE_TO_MANUSCRIPT.md`](CODE_TO_MANUSCRIPT.md). Numbers marked "verified" were recomputed from raw per-seed results by
`tools/verify_manuscript_numbers.py`.

## 1. Experiment families

| Family | What | Data and split | Seeds | Where |
|---|---|---|---|---|
| **Stage 1 screening** (paper Table 2) | Six detectors (Faster R-CNN, RetinaNet, FCOS, Deformable DETR, RT-DETR-X, YOLOv5xu) on RGB, on NIR, 4-channel input fusion, two-backbone feature fusion, WBF late fusion | 3,355 annotated IDD-AW training pairs for training; the 475 IDD-AW validation pairs for checkpoint choice **and** scoring (optimistic, for ranking only) | one run per cell | `scripts/scripts/stage{1..3}_*`, `tests/` |
| **Stage 2 benchmark** (Tables 3 and 5, Figs 2-4) | YOLO26 n/s/m/l and RT-DETR-L; designs RGB, NIR-only (references), 4-channel, ACM, Joint, CFT, gated ACM, luminance control; late fusion of two RT-DETR-L | scene-disjoint split 2,924 / 431 / 475 (`DATASET.md`); checkpoint, confidence threshold and fusion weights chosen on the 431 validation images; test scored once | 42, 7, 123 | `pipeline_output/single_model/`, `leakfree/` |
| **RASMD replication** (Table 4) | YOLO26 n/s/m: RGB, SWIR, 4-channel, ACM, joint, late fusion; control on RASMD's official split | leakage-free split of our own 3,245 / 548 / 925; official-split control | 42, 7, 123 | `pipeline_output/rasmd/` |
| **Selection** (Table 5) | Rule on validation scores of the joint models | validation scenes | 3 | `single_model_results.json` (`val_ap50`) |
| Earlier work, not in the submitted paper | Box-coverage ("mIoU") metric; exploratory RT-DETR feature-fusion experiments; development-split analysis (bootstrap, calibration, WBF grid) | 475-image development split | 1-3 | `pipeline_output/miou/`, `best_model_eval/`, `pipeline_output/analysis/` |

## 2. Recorded training settings (Stage 2, from each run's `args.yaml`)

All 84 IDD-AW runs, all 51 RASMD runs and the 6 late-fusion streams (141 runs) finished exactly 70 epochs (last row of `results.csv`: checked).

| Setting | YOLO26 (78 IDD-AW runs) | RT-DETR-L (6 runs + 6 streams) |
|---|---|---|
| start | COCO-pretrained `yolo26{n,s,m,l}.pt` | COCO-pretrained `best_model_eval/rtdetr-l.pt` |
| epochs / image size | 70 / 640 | 70 / 640 |
| batch | 16 | 8 |
| optimizer / lr0 / lrf | `auto` / 0.01 / 0.01 | `auto` / 5e-5 / 0.01 |
| warm-up / schedule | 3 epochs / linear | 10 epochs / cosine |
| other | `close_mosaic=10`, `patience=100`, AMP, `deterministic=True`, Ultralytics default augmentation | same |
| seed | 42, 7, 123 (28 runs each); initialisation **and** data order / augmentation (`ultralytics.data.build.RANK = seed`) | same |

Stage 1 feature-fusion runs for RT-DETR-X / YOLOv5xu (`pipeline_output/stage1_dual`): 70 epochs, batch 8; RT-DETR-X uses AdamW lr 5e-5, seed 0, `patience=0`; YOLOv5xu uses `auto`, seed 42, `patience=50`, `deterministic=False`.
The Stage 1 single-band RT-DETR-X and YOLOv5xu runs also recorded 70 epochs (`scripts/checkpoints/separate/*/args.yaml`), unlike the 150 in `scripts/README.md` (D9).

Protocol (`scripts/scripts/single_model_eval.py`): predict on the 431 validation and 475 test images at confidence 0.01; choose each model's threshold on validation only;
score test once with pycocotools (mAP50, mAP50-95, per condition). Parameters and GFLOPs: inference model (BatchNorm folded), 640 x 640, true input channels via `thop`.
Latency: batch 1, FP32, end to end, RTX 5000 Ada (300 timed iterations) and Intel Core Ultra 7 265 with 8 threads (30 iterations).

## 3. Main results (IDD-AW test, 475 images, mean over three seeds; verified)

| Detector | RGB mAP50 | 4-channel (delta) | ACM (delta) | Joint on RGB (delta) | Joint on NIR | NIR-only |
|---|---|---|---|---|---|---|
| YOLO26-n (2.4 M, 5.2 GFLOPs) | 0.484 +- 0.007 | 0.480 (-0.004) | 0.493 (+0.008) | 0.492 (+0.008) | 0.455 | 0.443 |
| YOLO26-s (9.5 M, 20.5) | 0.545 +- 0.006 | 0.543 (-0.002) | 0.544 (-0.001) | 0.538 (-0.007) | 0.500 | 0.508 |
| YOLO26-m (20.4 M, 67.9) | 0.575 +- 0.002 | 0.575 (+0.001) | 0.578 (+0.003) | 0.569 (-0.005) | 0.530 | 0.531 |
| YOLO26-l (24.8 M, 86.1) | 0.578 +- 0.003 | - | - | 0.575 (-0.003) | **0.544** | - |
| RT-DETR-L (32.0 M, 103.5) | 0.591 +- 0.008 | 0.580 (-0.011) | - | 0.585 (-0.006) | 0.552 | - |
| RT-DETR-L x 2, late fusion (64 M, 207) | 0.570 +- 0.006 (delta -0.021, 95 % CI [-0.027, -0.015]) | | | | | |

Every delta's 95 % t-interval (3 seeds) includes zero except gated ACM for YOLO26-m ([-0.013, -0.0001], see D7) and late fusion.
Full table with CFT, gated ACM, luminance control, mAP50-95, per-condition values and latency: `pipeline_output/single_model/summary.md`
(note D6 on its YOLO26-l and joint RT-DETR-L latency cells).

**Selected model** (Table 5 and Sect. 5.6): joint YOLO26-l. Validation mAP50 0.537 (RGB) / 0.492 (NIR) vs 0.544 / 0.498 for joint RT-DETR-L (not significantly below); joint
YOLO26-n, -s, -m are significantly below on both bands. Test: 0.575 +- 0.006 (RGB), 0.544 +- 0.004 (NIR); per condition (fog, low light, rain, snow)
0.601 / 0.596 / 0.642 / 0.379 on RGB and 0.573 / 0.567 / 0.607 / 0.333 on NIR; 24.75 M parameters, 86.1 GFLOPs, 4.9-5.0 ms GPU, 103.7 ms CPU (latency provenance: D6).

**RASMD** (test mAP50 of the RGB detector; delta to it, three seeds; verified): YOLO26-n 0.569 (SWIR -0.078, 4-channel -0.010, ACM -0.001, late -0.002);
YOLO26-s 0.640 (-0.058, -0.001, +0.002, -0.012); YOLO26-m 0.690 (-0.079, -0.027, -0.027, -0.011); official split, YOLO26-s 0.853 (SWIR -0.048, late -0.010).

## 4. Result files

| File | Content | Written by |
|---|---|---|
| `pipeline_output/single_model/single_model_results.json` | per run: validation and test metrics per evaluation mode, per condition, per class, complexity, latency (87 runs; 84 + the 3 RT-DETR-L RGB streams) | `single_model_eval.py` |
| `.../summary.md`, `summary.json` | seed means, paired deltas, per-condition table | `summarize_single_model.py` |
| `.../review_analysis.json` | |gamma| per scale, gate by condition, per-condition paired deltas | `review_analysis.py` |
| `pipeline_output/leakfree/leakfree_results.json` | late-fusion RT-DETR-L: per seed val grid, test, calibration; aggregates and bootstraps | `leakfree_eval.py` |
| `pipeline_output/rasmd/rasmd_results.json` | RASMD runs (63 `ours/` + 9 `official/` entries) | `rasmd_eval.py` |
| `tests/eval_results_all_stages.csv` (+ `.log`), `stage1_late_fusion.*`, `stage1_dual_results.*`, `stage1_model_sizes.txt`, `gpu_latency_round2.txt` | Stage 1 and latency records | see `CODE_TO_MANUSCRIPT.md` |
| `pipeline_output/*/runs/<run>/{args.yaml,results.csv}` | exact configuration and per-epoch curve of every run | Ultralytics |
| `pipeline_output/analysis/`, `miou/` | September development-split analysis and coverage metric | `pipeline_analysis.py`, `miou.py` |
| `pipeline_output/archive_fixed_dataorder_2026-10-06/` | summaries of the superseded runs | - |

## 5. History that explains the layout

(From the authors' working notes, `HANDOFF.md`, which is not published; each point can be checked against the files named.)

1. **Development study (July-August 2026).** Stage 1-4 scripts and checkpoints (`scripts/scripts/stage*`, `scripts/checkpoints/`), evaluated on the 475 IDD-AW validation pairs, which were also used for selection. These
   numbers are kept only for ranking (Table 2).
2. **Leakage-free re-evaluation (September 2026).** A scene-disjoint split with selection on held-out scenes (`build_scene_split.py`); `pipeline_output/analysis/` and `leakfree/`.
3. **Single-model study (September-October 2026)** with the 45 first runs, whose checkpoints went into `github_release_assets/` and whose numbers went into `github/README.md`.
4. **Seed bug (6 October 2026).** Ultralytics 8.4.95 seeds its data loader with a constant, so `--seed` changed only newly initialised weights and every reported interval was too narrow. The fix is `ultralytics.data.build.RANK = args.seed`
   in `train_single_model.py` and `train_leakfree_rtdetr.py`. All runs were repeated ("true-seed rerun", 114 runs plus 29 in a second round); the earlier results are in `pipeline_output/archive_fixed_dataorder_2026-10-06/`.
   The manuscript reports the rerun. The effect is visible in the archived results: for the nine YOLO26 NIR designs the archived runs are above RGB in low light in 9 of 9 cases and below it in fog in 9 of 9 (recomputed); in the rerun the pattern disappears (4/10 and 6/10, Fig. 3).
5. **Review experiments and RASMD (October 2026).** CFT, gated ACM and luminance-control designs; second dataset; YOLO26-l, joint RT-DETR-L and NIR-only references (round 2); Stage 1 feature fusion for RT-DETR and YOLOv5; selection rule applied on validation scores.
6. **Where the old results still live:** `github/README.md` (table), `github/results/run_logs/`, `github/checkpoints/SHA256SUMS` and `github_release_assets/checkpoints/` all describe step 3 (D1-D4).
