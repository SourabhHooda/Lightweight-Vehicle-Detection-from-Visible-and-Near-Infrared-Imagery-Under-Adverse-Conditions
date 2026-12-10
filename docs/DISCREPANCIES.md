# Discrepancies found while preparing the repository

Nothing listed here was corrected in the project or in the paper. Each item gives the evidence, the files involved, and what would resolve it. Severity: **High** = a reader
would get wrong weights, numbers or conclusions; **Medium** = a reader would be misled or blocked; **Low** = cosmetic or provenance. IDs are referred to from other documents.

## A. The old release (`github/`, `github_release_assets/`) no longer matches the submitted paper

**D1 (High). The 45 release checkpoints are not the paper's models.**
`github_release_assets/checkpoints/yolo26s_rgb_seed42.pt` has SHA-256 `21801ae2...`, identical to the archived pre-fix run
`pipeline_output/archive_fixed_dataorder_2026-10-06/single_model/runs/yolo26s_rgb_seed42/weights/best.pt`; the final run used for the paper is
`pipeline_output/single_model/runs/yolo26s_rgb_seed42/weights/best.pt` (`3d4fb962...`). The same holds for all 45 files (hash groups in the manifest). The selected model (joint YOLO26-l) is not among them.
The authors' notes already list "regenerate the release checkpoints from the new runs" as open. *Resolve:* build the release from `pipeline_output/*/runs/*/weights/best.pt` (`CHECKPOINTS.md`), regenerate `github/checkpoints/SHA256SUMS`.

**D2 (High). `github/README.md` shows superseded numbers.** Its table (YOLO26-n RGB 0.489, YOLO26-m 0.580, RT-DETR-L 0.594, late fusion 0.573; "the most efficient choice is RGB-only YOLO26-m") comes from the 45 first runs. The paper and
`github/results/tables/main_results.md` have 0.484 / 0.575 / 0.591 / 0.570 and a different conclusion (joint YOLO26-l selected). *Resolve:* regenerate the README table from `github/results/` and update the abstract text.

**D3 (High). `github/` cannot reproduce Tables 3-5.** `github/scripts/train.py` does not apply the data-loader seed fix (`ultralytics.data.build.RANK = seed`) that every paper run used (it is in `scripts/scripts/train_single_model.py` line 74);
`github/configs/experiments/all.txt` has 45 runs (paper: 84 IDD-AW + 51 RASMD + 6 streams); the package has no CFT / gated-ACM / luminance-control models, no YOLO26-l, no RASMD code, no Stage 1 scripts and no selection step.
Not run (training is expensive); established by reading the code. *Resolve:* either add these pieces to the package or state clearly that `scripts/scripts/` is the reference implementation (this repository's README does).

**D4 (Medium). Superseded records inside `github/`.** `github/results/run_logs/` holds `results.csv` / `args.yaml` of the superseded runs (hash-identical to the archived runs; e.g. `yolo26s_rgb_seed42/results.csv` `7bbf4e49...` vs final `1b08c1e3...`), while `github/results/*.json` and `tables/` are final.
`github/checkpoints/SHA256SUMS` and `github/checkpoints/README.md` ("45 files") describe the old set. `github/docs/PAPER_MAPPING.md` says "all numbers in the paper were reproduced from these scripts on released checkpoints", which refers to the first 45 runs.

**D5 (Medium). Author metadata.** `github/pyproject.toml` lists the authors "Sourabh, Deepak Dhillon, Vijay Khatkar". The paper, `LICENSE` and `CITATION.cff` list Abhishek Pawar as the third author. *Resolve:* the authors decide and edit.

## B. Paper versus result files

**D6 (Medium). Latency provenance.** `pipeline_output/single_model/{single_model_results.json,summary.json,summary.md}` contain latencies measured while the GPU was shared: YOLO26-l 9.62 ms (RGB), 8.76 ms (joint), joint RT-DETR-L 20.03 ms, with
s.d. of about 5 ms. Table 3 uses 4.9 / 5.0 / 8.7 ms, which match `github/results/summary.json` (its `latency_note` explains the replacement) and, for YOLO26-l, the raw file `tests/gpu_latency_round2.txt` (4.91 / 5.01 ms).
The YOLO26-l CPU latency of 103.7 ms (Table 3, and the "64 % of CPU latency" in Sect. 5.6) has **only the note as evidence**; no raw CPU measurement file exists in the project (the shared-run values were 97.4 / 113.5 ms).
The joint RT-DETR-L latency is taken from the RGB RT-DETR-L model (same architecture, stated in the caption). *Resolve:* keep or re-run the CPU measurement and store its log; consider updating `pipeline_output/single_model/summary.*` or adding a note.

**D7 (Low). Two rounding differences in Table 3** (`tools/verify_manuscript_numbers.py` reports both as FAIL):
(a) YOLO26-s CFT GPU latency: stored 4.845 ms, printed 4.9 (4.8 if rounded once); CPU 44.0 matches.
(b) YOLO26-m gated ACM: delta -0.006 [-0.013, -0.0001]; recomputed -0.0064 [-0.0128, -0.00005]. The upper bound is -4.8e-5 (the text says "just below RGB"); the conclusion that the interval excludes zero is correct, the printed -0.0001 is not the rounded value.

**D8 (Medium). The selection rule is not in any saved script.** Sect. 4.1 / Table 5 (fewest GFLOPs among joint models whose validation mAP50 on each band is not significantly below the most accurate one, paired t-interval over seeds) has no implementation in the project.
The inputs are stored (`val_ap50` per run). `tools/verify_manuscript_numbers.py` implements the rule from the text and reproduces all 25 cells of Table 5 and the selection (YOLO26-l); it is a check written afterwards, not the code that produced the table.

**D14 (Medium). Sect. 6 "Protocol", first effect.** The text says "in a three-seed RT-DETR-L repeat of Stage 1, late fusion led RGB, 0.595 vs. 0.588, only with both scored at 0.25; at its own threshold RGB reached 0.609".
In `pipeline_output/analysis/analysis_results.json` these values are **seed 42 only** (fused 0.5945, RGB 0.5881; RGB 0.6089 at confidence 0.05). The three-seed means in the same file are fused 0.5928 vs RGB 0.5908 (paired difference +0.002, 95 % CI [-0.0075, +0.0115]).
The file is the September development-split analysis, i.e. produced before the seed fix whose effect the paragraph's third item describes. *Resolve:* the authors correct the sentence (state seed 42, or the three-seed means) or point to a different source.

**D19 (Low). Not re-derivable from stored data.** The relative feature change in Sect. 5.4 ("18 to 33 %", "0.2 to 6.5 %") is not stored in `review_analysis.json` (only |gamma|, gate and per-condition deltas are); checking it needs the checkpoints and data.
The Stage 1 parameter ratios (1.6-3.1 x) were not recomputed from checkpoints; only the 232.4 GFLOPs of RT-DETR-X is in `tests/stage1_model_sizes.txt`.

## C. Code, documentation and environment

**D9 (Medium). Stage 1 recipes versus `scripts/README.md`.** The README documents 150 epochs for RT-DETR and YOLOv5xu; the recorded `args.yaml` of the Stage 1 single-band runs says 70 epochs (RT-DETR-X batch 16, lr0 5e-5, seed 0; YOLOv5xu batch 16, seed 42).
The torchvision detectors have no `args.yaml`, so their epochs could not be checked. Table 2 cells come from different recipes ("each framework's default recipe", Sect. 4.1) and single runs with different seeds (RT-DETR-X seed 0, YOLOv5xu seed 42); the YOLOv5xu feature-fusion run has `deterministic: False`.
The paper says Stage 1 rests on single runs and serves only for ranking, which is consistent; it does not mention the differing seeds or epochs.

**D10 (Medium). Missing module.** `scripts/scripts/stage3_feature_fusion/fusion_trainer.py` imports `fusion_yolo_dataset`, which exists nowhere in the project (searched everything except the dataset and caches). That Stage 3 YOLO development trainer cannot run as shipped. It is not behind a number in the paper.

**D11 (Medium). Hard-coded paths and layout dependencies** (listed with the files in `REPRODUCING.md` section 2): `ROOT = parents[2]` (scripts must stay at `scripts/scripts/`); `scheduler.py` interpreter path; shell drivers `cd ~/Sourabh/vehicle`;
`build_rasmd_split.py` source path; `/home/faculty1/...` defaults in 20 of the 46 scripts under `scripts/scripts/` (Stage 1-4 trainers, `evaluate_vehicle.py`, `evaluate_all_stages.py`, `stage1_late_fusion.py`, `pipeline_rgb_nir_vehicle_detection.py`), `scripts/data.yaml`, `scripts/data_yolo.yaml`; `manuscript/make_v7_figures.py` reads `github/results/summary.json` (hence `github/` was not renamed);
`train_single_model.py` loads `best_model_eval/rtdetr-l.pt`. `.cache/` contains 19,150 broken symlinks into `/home/faculty1/...` (the old `rtdetr_yolo*` caches) and `dataset.yaml` files with absolute paths. All left as they are.

**D12 (Low). `scripts/README.md` is the early development-study README.** It says NIR frames are 16-bit PNG (the stored frames are 8-bit, 3 channels, identical channels: sampled), tells the reader to `cd /home/faculty1/...`, describes only Stages 1-4, and ends with an empty "Comparison Table (fill after Stage 1 evaluation)". It is kept unchanged.

**D13 (Medium). Round-2 coordinator and queue are missing.** The authors' notes mention `scripts/scripts/cluster_scheduler.py` and `pipeline_output/single_model/queue_round2.txt`; neither is in the project. The 29 round-2 runs (YOLO26-l RGB and joint, NIR-only YOLO26-n/s/m, RT-DETR-L joint,
RASMD joint models, the two Stage 1 feature-fusion models) are named in `cluster_manifest_round2.json`; their command lines follow from `train_single_model.py` / `train_stage1_dual.py`. The selected model comes from this round.

**D15 (Low). Environment.** `torchaudio==2.6.0+cu124` is installed next to `torch==2.13.0+cu130`; `import torchaudio` fails and takes `import transformers` with it. `stage1_late_fusion.py` disables torchaudio first; `evaluate_all_stages.py` does not and failed to import (observed).

**D16 (Medium). Private information in run records and checkpoints.** No credentials, tokens or keys were found (strict pattern scan of all text files, 0 hits). User names and directories (`/home/saurabh`, `/home/faculty1`, `/home/deepak`) appear in `args.yaml` / `train_args` of the runs and in logs;
`HANDOFF.md` (not copied) names hosts, a LAN address and collaborators. The author e-mail address appears only in the paper's front matter (`manuscript/to_springer.py`). Run records were copied verbatim. See `CHECKPOINTS.md` for the checkpoint metadata.

## D. Items in the project root that should not be published, and open items

**D17 (Info).** Not copied into the repository, left in place: `HANDOFF.md` (internal log); `Camera_ready_PaperID22_260928_130924.pdf` (another group's DNAT-Track paper, copyrighted); `Word Template/` (Springer template);
`manuscript/Previous Work on IDD-AW and Related Research.pdf` (third-party); `manuscript/response_to_reviewers.md` and the journal drafts (correspondence about a different submission); `submission/work_abstract.txt`
(a July 2026 abstract that says RGB-NIR fusion improves detection; the final paper finds the opposite); five COCO-pretrained weights in the root (Ultralytics).

**D18 (Info).** Items the authors' own notes list as open and that no file can settle: (a) IDD-AW's terms for redistributing our boxes; (b) the annotation protocol (tool, annotators, guidelines, quality control, agreement) and why 75 training images are unannotated; (c) whether faces and plates were blurred and the ethics status;
(d) the MIT licence choice given the AGPL-3.0 dependency; (e) the paper's data statement promises "code, annotations, splits and models" at `https://github.com/SourabhHooda/Lightweight-Vehicle-Detection-from-Visible-and-Near-Infrared-Imagery-Under-Adverse-Conditions`;
whether that repository exists, is public, and what it holds could not be checked (no GitHub access was used), and the models it should hold are the ones in D1.

**D20 (Info). `tests/` contains results, not tests.** The only unit-test file there, `tests/test_train_fcos_utils.py`, passes (1 test) when `scripts/` and `tests/` are side by side. The packaged tests are in `github/tests/` (7, all pass).
