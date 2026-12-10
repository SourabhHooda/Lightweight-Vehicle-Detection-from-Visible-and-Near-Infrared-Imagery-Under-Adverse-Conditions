# Phase 1: inspection, inventory, backup and proposed organization

Date: 2026-10-22. Scope: `/home/saurabh/Sourabh/vehicle (Copy)` (190 GB, 59,739 real files, 57,172 symlinks).
Nothing outside `git/` was modified. Every step below was read-only on the project.

## 1. What the submitted paper is

`manuscript_springer_LNCS.pdf` is byte-identical (SHA-256) to
`manuscript/manuscript.springer/manuscript.springer.pdf`, so `manuscript.springer.tex` is the source.
Title: *Lightweight Vehicle Detection from Visible and Near-Infrared Imagery Under Adverse Conditions*
(Sourabh, Deepak Dhillon, Abhishek Pawar; Bennett University). 12 pages, 5 tables, 4 figures.

Experiments: Stage 1 screening of six detector families (Table 2); Stage 2 leakage-free benchmark of
YOLO26 n/s/m/l and RT-DETR-L with seven NIR designs, three seeds (Table 3, Figs. 2-3); learned-fusion
analysis (Sect. 5.4); RASMD replication (Table 4); selection rule and selected model, joint YOLO26-l
(Table 5, Fig. 4).

## 2. Inventory (see `file_inventory.tsv.gz`, `sha256_manifest_all_non_cache_files.txt`)

| Area | Real files | Size | Nature |
|---|---|---|---|
| `scripts/` | 838 | 107 GB | research code (`scripts/scripts`) + Stage 1-4 checkpoints (`scripts/checkpoints`, 100 GB) |
| `.cache/` | 36,005 (+57,172 symlinks) | 50.6 GB | derived: dataset symlinks, 4-channel PNGs, label caches. Regenerable. 19,150 symlinks are broken (`/home/faculty1/...`) |
| `dataset/` | 15,320 | 19.6 GB | IDD-AW images + our labels (3,830 RGB-NIR pairs) |
| `pipeline_output/` | 6,778 | 18.8 GB | runs, results JSON/CSV, logs, caches; includes a 7 GB archive of superseded runs |
| `best_model_eval/` | 434 | 3.0 GB | exploratory RT-DETR feature-fusion experiments, Sept 2026, not in the paper |
| `runs/` | 8 | 2.5 GB | Deformable-DETR and RT-DETR Stage 1 weights only |
| `github_release_assets/` | 47 | 1.5 GB | 45 checkpoints + labels zip prepared for a GitHub Release |
| `manuscript/` | 92 | 24 MB | drafts v4-v7, journal manuscript, Springer source, figures, build scripts |
| `github/` | 176 | 2.6 MB | packaged, installable re-release (`rgbnir_det`) |
| `tests/` | 24 | 0.2 MB | Stage 1-2 re-evaluation CSV/JSON/logs (not unit tests, despite the name) |
| root | 8 | 0.26 GB | submitted PDF, camera-ready PDF of a third-party paper, HANDOFF.md, 5 COCO-pretrained `.pt` |

Code: 126 Python files, all parse (0 syntax errors). 9 shell drivers.

## 3. Model weights (all verified)

946 weight files, 129.70 GB. No other model formats (`.onnx`, `.pth`, `.ckpt`) exist.
SHA-256 of every file is in `weights_manifest.tsv`. The same 946 files exist at identical paths in the
older `~/Sourabh/vehicle`; I hashed those too (`weights_sha256_from_original_dir.txt`): **0 mismatches,
0 missing**. So every weight exists in two independent locations with identical content.

| Location | Files | GB | Role |
|---|---|---|---|
| `pipeline_output/single_model/runs/` | 168 (84 runs x best/last) | 5.09 | **paper Stage 2 (final, true-seed)**, incl. selected joint YOLO26-l |
| `pipeline_output/rasmd/runs*/` | 102 | 2.39 | paper Table 4 (RASMD) |
| `pipeline_output/leakfree/runs/` | 12 | 0.80 | paper late-fusion RT-DETR-L streams |
| `pipeline_output/stage1_dual/runs/` | 4 | 1.06 | paper Table 2 "Feature" cells for RT-DETR, YOLOv5 |
| `scripts/checkpoints/separate/` | 307 | 96.3 | Stage 1 (Table 2). 273 of these are per-epoch checkpoints of Faster R-CNN/RetinaNet (86.4 GB) |
| `scripts/checkpoints/stage2,3` | 35 | 9.9 | Stage 1 "Input"/"Feature" cells (Table 2) |
| `pipeline_output/archive_fixed_dataorder_2026-10-06/` | 210 | 6.5 | **superseded** (pre seed-fix) runs, kept for provenance |
| `github_release_assets/checkpoints/` | 45 | 1.46 | **NOT the paper's models**: byte-identical to the superseded runs |
| `best_model_eval/` (43), `runs/` (8), root (5), `scripts/scripts/` (7) | 63 | 6.22 | exploratory runs; Stage 1 originals; COCO-pretrained inits (third-party) |

352 weight files exceed GitHub's 100 MB hard limit and 128 more exceed the 50 MB warning.
Duplicated weight content: about 10 GB (nothing will be deleted).

## 4. Findings that change how the repository must be prepared

1. **The release checkpoints do not match the paper.** `github_release_assets/checkpoints/yolo26s_rgb_seed42.pt`
   has the SHA-256 of the *archived fixed-data-order* run (`21801ae2...`), not of the final run
   (`3d4fb962...`). The paper's numbers come from the true-seed rerun (Oct 2026). The selected model
   (joint YOLO26-l) is not in the release set at all.
2. **`github/` is partly stale.** Its `results/` tables carry the final numbers, but its `README.md` table
   shows the old ones (YOLO26-n RGB 0.489 vs paper 0.484; YOLO26-m 0.580 vs 0.575; RT-DETR-L 0.594 vs
   0.591). Its `scripts/train.py` has no seed fix, so it reproduces the old fixed-data-order behaviour. Its
   queue has 45 runs; it has no YOLO26-l, no CFT / gated-ACM / luminance-control variants, no RASMD, no
   Stage 1 re-evaluation. `pyproject.toml` lists "Vijay Khatkar" as an author; the paper, LICENSE and
   CITATION list Abhishek Pawar.
3. **The code that produced the paper is `scripts/scripts/`**, and it only runs from that location:
   every script computes `ROOT = Path(__file__).resolve().parents[2]`; `scheduler.py` hard-codes
   `PY=/home/saurabh/miniconda3/envs/env/bin/python`; the shell drivers `cd ~/Sourabh/vehicle`;
   RT-DETR-L training loads `best_model_eval/rtdetr-l.pt`. **None of these files can be moved or edited.**
4. **No saved script implements the paper's selection rule** (Table 5: fewest GFLOPs among joint models
   not significantly below the best on validation). The inputs (`val_ap50`) are in
   `single_model_results.json`. I will add a clearly labelled verification helper, not alter any result.
5. `scripts/scripts/stage3_feature_fusion/fusion_trainer.py` imports `fusion_yolo_dataset`, which exists
   nowhere in the project (the YOLO Stage 3 development script cannot run as shipped).
6. Paper latency for YOLO26-l (4.9 / 5.0 ms GPU, 103.7 ms CPU) matches `github/results/summary.json`
   (whose `latency_note` says the shared-GPU round-2 rows were replaced by idle measurements) and the raw
   GPU file `tests/gpu_latency_round2.txt` (4.91 / 5.01 ms). It does **not** match
   `pipeline_output/single_model/summary.{md,json}` / `single_model_results.json`, which still hold the
   shared-GPU values (9.62 / 8.76 ms GPU, s.d. 5 ms; CPU 97.4 / 113.5 ms). The 103.7 ms CPU value has
   only that note behind it: no raw CPU measurement file for it exists in the project.
7. `scripts/README.md` is the early dev-study README: says NIR is 16-bit (the stored frames are 8-bit,
   3-channel), tells readers to `cd /home/faculty1/...`, and describes Stages 1-4 only.
8. Private information: no credentials or tokens (strict pattern scan, 0 hits). Usernames, host names,
   a LAN IP and collaborators' names appear in `HANDOFF.md`, in `args.yaml`/log files (`/home/faculty1`),
   and in the Dataset yaml files. Author email appears only in the paper.
9. Third-party material in the project root: `Camera_ready_PaperID22...pdf` (another group's paper),
   `Word Template/` (Springer template), `manuscript/Previous Work ... .pdf`, five Ultralytics COCO
   weights (AGPL-3.0). Not for publication.
10. `submission/work_abstract.txt` is a July abstract claiming fusion improves detection, which contradicts
    the final paper. Not for publication.
11. `torchaudio==2.6.0+cu124` is installed beside `torch==2.13.0`; `transformers` imports it and breaks
    (HANDOFF notes the workaround in `stage1_late_fusion.py`).

## 5. Dataset (verified, read-only)

3,830 aligned pairs: 3,355 train (1,011 fog / 654 low-light / 1,062 rain / 628 snow) + 475 test
(154 / 100 / 120 / 101). Labels: one YOLO `.txt` per image, identical for RGB and NIR (3,830 / 3,830
byte-identical). 37,221 boxes, nine classes. **The class counts recomputed from the files equal the
paper's Table 1 exactly** (train+val 32,562 and test 4,659; test per class 2317 / 1226 / 770 / 163 / 112
/ 67 / 4). A sample RGB/NIR pair is 2048x1536, 8-bit, 3 channels (as `github/data/README.md` states).
Source and licence: IDD-AW (iddaw.github.io), accessed under its own terms. HANDOFF lists "check IDD-AW's
terms before uploading the labels zip" as still open.

## 6. Proposed organization of `git/` (copy only; originals untouched)

Principle: keep the original relative layout wherever scripts depend on it; add new files only for
documentation and packaging.

```
git/
  README.md  LICENSE  CITATION.cff  .gitignore  requirements.txt
  docs/            REPRODUCING, CODE_TO_MANUSCRIPT, EXPERIMENTS_AND_RESULTS, DATASET, CHECKPOINTS,
                   DISCREPANCIES, VALIDATION_REPORT, PUBLICATION_CHECKLIST            (new)
  tools/           verify_manuscript_numbers.py   (new, read-only checker, clearly labelled)
  scripts/         original research code, unchanged, same layout (scripts/scripts/*.py, backups, logs,
                   scripts/checkpoints/<non-weight records only>)
  pipeline_output/ result JSON/CSV/MD, queues, drivers, split manifests, per-run results.csv + args.yaml
                   (no weights, no prediction caches)
  tests/           original re-evaluation records
  best_model_eval/ exploratory code + metrics (no weights)
  manuscript/      figure scripts + the 3 figures the paper includes (no drafts, no reviewer letters)
  github/          the packaged release, UNRENAMED (manuscript/make_v7_figures.py reads github/results/summary.json),
                   minus `archive/` (28 files, byte-identical to scripts/scripts)
  _workspace/      (git-ignored) inventory, manifests, backup, this plan, final report
```

Excluded from `git/` (but untouched in place): `dataset/`, `.cache/`, every weight file, prediction
caches (`*.pkl`), run diagnostic images, `HANDOFF.md`, third-party PDFs, Word templates, old manuscript
drafts and reviewer correspondence, `__pycache__`, `.pytest_cache`, `.pyc`, LaTeX build files.

Weights stay where they are. `docs/CHECKPOINTS.md` lists every paper-relevant checkpoint with path, size
and SHA-256, a GitHub Release / Hugging Face / Git LFS recommendation, and how to restore a checkpoint to
its original path so the documented commands work.

## 7. Backup (verified)

* Originals are never written to. `~/Sourabh/vehicle` is an independent older copy holding all 946 weights
  with identical SHA-256.
* `backup_small_assets_2026-10-22.tar.gz` (101 MB): 1,331 files = all code, configs, results, logs,
  manuscripts, figures, PDFs. Extracted and compared: **1,331 / 1,331 SHA-256 match**.
* Dataset and `.cache` are not duplicated (source data with an external origin; derived data).
* Weights are not duplicated a third time (130 GB) because two verified copies exist. A third copy to an
  external disk is recommended before publishing; it needs a destination from you.

## 8. Defaults I will use unless you object

| Decision | Default |
|---|---|
| Base of the public repo | original pipeline primary, `github/` kept under its own name and labelled partly superseded |
| Paper source / PDF in the repo | excluded until acceptance (scripts + 3 figures included) |
| `HANDOFF.md` | excluded (internal hosts/IP/collaborators); facts re-stated in `docs/` |
| `pyproject.toml` author, README table, release checkpoints | **not edited**; listed in `DISCREPANCIES.md` and the checklist |
| Release checkpoints | not copied; checklist says to rebuild from `pipeline_output/*/runs` |
| License | MIT file copied as-is, flagged (Ultralytics is AGPL-3.0; authors must confirm) |

## 9. Correction made during the build

The first draft of this plan renamed `github/` to `packaged_release/`. Checking dependencies showed that
`manuscript/make_v7_figures.py` (paper Figs. 3 and 4) reads `ROOT/github/results/summary.json`, so the
rename would have broken a paper script. It was reverted before anything was documented: the copy keeps
`github/`. No file in the project was renamed or moved.
