# Validation report

Date: 2026-10-22. Machine: the project's workstation, **CPU only** for every run below (`CUDA_VISIBLE_DEVICES=""`; the GPU was not used).
Everything that executed project code ran in a scratch copy outside the project, with `PYTHONDONTWRITEBYTECODE=1` and `YOLO_CONFIG_DIR` redirected, except the read-only checks noted.
No package was installed or upgraded; no dependency version was changed. The following status words are used literally: **PASSED** = executed and the result is as stated; **FAILED** = executed or inspected and the check does not hold; **NOT RUN** = not executed here, with the reason.

## 1. Summary

| Area | PASSED | FAILED / flagged | NOT RUN |
|---|---|---|---|
| Static code checks | 126 / 126 project `.py` files parse; all 89 `.py` files in `git/` (incl. `tools/`) parse | missing module `fusion_yolo_dataset` (D10); 20 scripts hard-code `/home/faculty1` (D11) | linting, type checks |
| Imports | 25 modules import on CPU | `evaluate_all_stages.py` (`torchaudio` ABI mismatch, D15) | `interim_round2.py` (no `__main__` guard: importing would run it) |
| Command lines | `--help` of 5 documented scripts | - | every documented training / evaluation command (see section 4) |
| Tests | `github/tests`: 7 / 7; `tests/test_train_fcos_utils.py`: 1 / 1 | - | - |
| Data and splits | dataset recount equals Table 1; scene split rebuilt identically | - | RASMD split rebuild, 4-channel cache rebuild |
| Manuscript vs results | 247 comparisons | 3 failed (D7 x2, D14) + 5 informational | numbers that need checkpoints or data (D19) |
| Checkpoints | 946 present, 2 copies, identical SHA-256; paths used by evaluators exist; 6 loaded | - | 940 not loaded (checksum only) |
| Inference | selected model on one RGB and one NIR frame (CPU) | - | accuracy of inference |
| Originals untouched | file inventory identical (116,911 entries); re-hash of 23,734 files incl. 946 weights: 0 changed | - | - |

## 2. What was executed

### 2.1 Static
* `ast.parse` of every `.py` in the project (126, excluding `.cache`, `dataset`) and of every `.py` in `git/`: 0 syntax errors.
* Third-party imports of all project code (AST): torch, torchvision, ultralytics, transformers, thop, pycocotools, cv2, numpy, matplotlib, yaml, PIL; plus `fusion_yolo_dataset`, which has no source in the project (D10). Versions installed in the project's environment match `requirements.txt` (read with `pip list`; `ensemble_boxes` is not imported by any code).
* Credential scan (GitHub / OpenAI / AWS / Hugging Face tokens, private keys, `password=`/`api_key=` assignments) of all text files < 20 MB in the project and of `git/`: 0 hits. LAN addresses / host names in `git/`: 0.

### 2.2 Imports and command lines (scratch copy of `git/scripts`)
* `import <module>` succeeded for: `build_rasmd_split`, `build_rgbn_cache`, `build_scene_split`, `eval_stage1_dual`, `evaluate_vehicle`, `latency_benchmark`, `leakfree_eval`, `manuscript_figures`, `miou`, `pipeline_analysis`, `pipeline_rgb_nir_vehicle_detection`,
  `rasmd_eval`, `review_analysis`, `scheduler`, `single_model_eval`, `stage1_late_fusion`, `summarize_single_model`, `train_leakfree_rtdetr`, `train_single_model`, `train_stage1_dual`, and the library modules `acm_fusion`, `fusion_variants`, `dualstream_fusion`, `feature_fusion_modules`, `gpu_utils`.
* **FAILED:** `evaluate_all_stages` - `OSError: Could not load this library: .../torchaudio/lib/libtorchaudio.so` (the `torchaudio 2.6.0+cu124` / `torch 2.13.0` mismatch, D15). `stage1_late_fusion.py` imports fine because it disables torchaudio first.
* `--help` printed a usage line for `train_single_model.py`, `train_leakfree_rtdetr.py`, `train_stage1_dual.py`, `scheduler.py`, `single_model_eval.py`.

### 2.3 Unit tests (scratch copies, `pytest -p no:cacheprovider`)
* `github/tests`: **7 passed** (metrics vs pycocotools, WBF, ACM model, split manifest) in 1.2 s.
* `tests/test_train_fcos_utils.py`: **1 passed**.

### 2.4 Data and splits
* Dataset (read-only): 3,830 RGB + 3,830 NIR PNG, 7,660 label files; 1,011 / 654 / 1,062 / 628 train and 154 / 100 / 120 / 101 test images per condition; all 3,830 NIR label files byte-identical to the RGB ones; 150-image samples per band are 2048 x 1536, 8-bit, 3 channels.
* Class counts recomputed from the label files (train, test and total 37,221 boxes) **equal the paper's Table 1 in all 24 cells**.
* **Scene split rebuilt** with the unchanged `build_scene_split.py` in a scratch copy (dataset symlinked read-only): the manifest it wrote equals `pipeline_output/leakfree/split_manifest.json` exactly (2,924 / 431 / 475 images).
* RASMD split: the shipped manifest equals the paper's Section 3 (3,245 / 548 / 925; 40 rain and 38 snow test images; 105 stretches; 145 of 944 official test frames above 0.95; 2 remaining). The split was **not** rebuilt.

### 2.5 Manuscript versus result files (`tools/verify_manuscript_numbers.py`, full output in `manuscript_number_check.txt`)
Recomputed from the raw per-seed JSON (mean, sample s.d., paired difference and 95 % t-interval with t = 4.303 for three seeds) and compared at the paper's printed precision:

| Item | Cells | Result |
|---|---|---|
| Table 1 | 24 | all match |
| Table 2 (Stage 1; each cell traced to its CSV) | 30 | all match |
| Table 3 (26 rows + late fusion: mAP50, s.d., mAP50-95, delta and interval, params, GFLOPs, latency) | 127 pass, 2 fail | 2 differences (D7); latency of YOLO26-l and joint RT-DETR-L equals `github/results/summary.json`, not `pipeline_output/single_model/summary.*` (D6) |
| Table 4 (RASMD, incl. significance marks) | 18 | all match |
| Table 5 and the selection rule (recomputed; selects YOLO26-l) | 25 + 1 | all match |
| Fig. 3 counts "4/10, 6/10, 6/10, 4/10", "3 of 40 intervals", abstract range -0.012 to +0.008 | 3 | match |
| Sect. 5.2 bootstraps (1), Sect. 5.4 gamma / gate / luminance control (7), Sect. 5.6 selected model, per condition, ratios 83 % / 37 % / 64 % (7), Sect. 3 RASMD split (3) | 18 | match |
| Sect. 6 "Protocol" | 1 pass, 1 fail | RGB 0.609 at its own threshold matches; the 0.595 / 0.588 "three-seed" figures are seed 42 (D14). The old-seeding pattern holds (9/9 and 9/9, reported as informational) |
| **Total** | **247 passed, 3 failed, 5 informational** | |

### 2.6 Checkpoints (read-only)
* 946 weight files exist; SHA-256 computed for all before any change and compared with the same files in `~/Sourabh/vehicle`: **0 mismatches, 0 missing**; re-computed at the end for the working tree (section 6).
* The checkpoint files named in `evaluate_all_stages.py` and `tests/stage1_model_sizes.txt` (Stage 1-3: 24 files) all exist; Stage 1 RGB and NIR checkpoints differ in content for all six detectors; no two final IDD-AW `best.pt` are identical.
* Loaded with `torch.load` on CPU: `yolo26l_joint_seed{42,7,123}` (plain Ultralytics, 9 classes, seeds recorded as 42 / 7 / 123, trained on `joint.yaml`), `yolo26n-acm_rgbn_seed42` (needs `acm_fusion` on the path, or `rgbnir_det`), `yolo26m-cft_rgbn_seed42` (needs `fusion_variants`). A path-scrubbed scratch copy of one checkpoint still loaded (`task=detect`, `nc=9`).
* All 141 final runs (84 IDD-AW, 51 RASMD, 6 late-fusion streams) have `results.csv` ending at epoch 70.

### 2.7 Inference
`github/scripts/predict.py --weights <yolo26l_joint_seed42 best.pt> --arch yolo26l --rgb <frame> --device cpu` ran on `dataset/rgb/test/fog/image/105/00000000.png` and its NIR counterpart and detected 15 vehicles in each, writing the annotated image and the YOLO text file. This confirms that the command works; it is not an accuracy measurement.

### 2.8 Repository build
* 751 files were copied by `_workspace/build_repo.py`; each copy was hashed on both sides (`_workspace/copy_manifest.tsv`, 0 mismatches). New files: `README.md`, `.gitignore`, `requirements.txt`, `docs/*`, `tools/verify_manuscript_numbers.py`. 760 files, 70 MB.
* `.gitignore` tested in a throwaway repository (checklist section C).
* Backup: `_workspace/backup_small_assets_2026-10-22.tar.gz` (1,331 files, 101 MB) was extracted and compared with the original SHA-256: 0 mismatches.

## 3. Failed or flagged, in one list
`evaluate_all_stages.py` cannot be imported in the shipped environment (D15) - missing `fusion_yolo_dataset` (D10) - Table 3 YOLO26-s CFT latency rounding and gated-ACM interval bound (D7) - Sect. 6 protocol sentence (D14) -
the old release's checkpoints, README table, training script and run logs do not match the paper (D1-D4) - no saved script for the selection rule (D8) - YOLO26-l CPU latency has no raw log (D6) - round-2 coordinator and queue missing (D13).

## 4. Not run, and why
* **Training**, including `train_single_model.py --smoke`: needs the GPU (shared with another project, NVML driver mismatch noted by the authors), the 20-50 GB `.cache` and writes into `pipeline_output/`. The full set is days of GPU time. You asked not to launch expensive training without permission.
* **Evaluation scripts** (`single_model_eval.py`, `leakfree_eval.py`, `rasmd_eval.py`, `review_analysis.py`, `summarize_single_model.py`, `--latency`, `evaluate_all_stages.py`, `stage1_late_fusion.py`, `eval_stage1_dual.py`): they overwrite the result JSON/CSV files that the paper's numbers come from; they also need the GPU and the prediction caches. Their outputs were instead re-derived from the stored per-seed results (section 2.5).
* **`build_rgbn_cache.py`** (writes 20 GB), **`build_rasmd_split.py`** (reads the external RASMD data, writes 10 GB), **`scheduler.py`** (launches training), the shell drivers.
* **Figure scripts** `github/scripts/make_figures.py` and `manuscript/make_v7_figures.py`: they overwrite the paper's figure files; Figs. 3 and 4 also need prediction caches that are not in the repository.
* Loading the other 940 checkpoints; GPU / CPU latency; the relative feature change in Sect. 5.4 and the Stage 1 parameter ratios (D19); whether the GitHub URL printed in the paper exists; any hyperlink other than <https://iddaw.github.io/> (fetched once).
* The older `github/` package's own end-to-end claims ("released checkpoints reproduce the published mAP50 exactly"): those refer to the superseded checkpoints and were not re-run.

## 5. Side effects outside `git/` (disclosure)
1. Importing `ultralytics` with the project's Python (the very first environment check, before `YOLO_CONFIG_DIR` was redirected) caused Ultralytics to **reset `~/.config/Ultralytics/settings.json` to its defaults**
   (it printed "settings reset to default values"; mtime 2026-10-22 16:30). That file is a user-level Ultralytics setting (dataset / weights / run directories, analytics flags), not project data, and I cannot recover its previous content. The new file has `datasets_dir` pointing at the then-current folder; delete or edit it if it matters.
2. Scratch files under the session's scratch directory (copies of scripts, a rebuilt split, prediction images); they are outside the project and can be deleted.
3. Nothing else outside `git/` was created, modified or deleted (section 6).

## 6. Originals untouched
* File inventory (type, size, modification time, path) of everything outside `git/`, taken before the first change and after the last: **116,911 entries, identical**.
* SHA-256 of the 23,734 real files outside `.cache/` (code, results, logs, manuscripts, dataset and all 946 weights), computed before the first change and recomputed after the last: **0 changed, 0 new, 0 read errors** (23,734 files, of which all 946 are weights).
