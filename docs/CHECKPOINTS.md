# Model weights and checkpoints

**No weight file is stored in this repository** (`*.pt`, `*.pth`, `*.onnx` are git-ignored). The project contains 946 weight files, 129.70 GB, all of them `.pt`.
None was moved, modified or deleted while preparing this repository. Every one is listed, with role, size and SHA-256, in
[`checkpoints_manifest.tsv`](checkpoints_manifest.tsv) (hashes computed before any change).

## Preservation status (verified 2026-10-22)

* **946 of 946** files exist at their original paths in the working tree (`/home/saurabh/Sourabh/vehicle (Copy)`).
* The same 946 files exist at identical relative paths in the older, independent copy `/home/saurabh/Sourabh/vehicle`; SHA-256 of both sets was computed
  and **compared: 0 mismatches, 0 missing**. So each checkpoint exists in two physical locations with identical content.
* Every checkpoint path that the evaluation scripts hard-code (`evaluate_all_stages.py`, `stage1_late_fusion.py`) exists on disk.
* Loading was tested for: the three selected `yolo26l_joint` checkpoints (standard Ultralytics `DetectionModel`, 9 classes, seeds 42 / 7 / 123 recorded in `train_args`),
  one final ACM and one CFT checkpoint. The other checkpoints were verified by checksum only; they were not loaded.
* A third copy outside this machine does not exist yet; one is recommended before anything is published (see `PUBLICATION_CHECKLIST.md`).

## Which weights belong to the paper

| Role (column `role` in the manifest) | Files | Size | Notes |
|---|---|---|---|
| Paper Stage 2, IDD-AW: `pipeline_output/single_model/runs/<arch>_<input>_seed<seed>/weights/best.pt` | 84 | 2.55 GB | Tables 3 and 5, Figs 2-4. **The selected model is `yolo26l_joint_seed{42,7,123}`: 3 files, 53.0 MB each (0.16 GB).** |
| Paper Table 3, late-fusion streams: `pipeline_output/leakfree/runs/seed*_{rgb,nir}/weights/best.pt` | 6 | 0.40 GB | RT-DETR-L RGB and NIR streams (also the RT-DETR-L RGB row) |
| Paper Table 4, RASMD: `pipeline_output/rasmd/runs/*/weights/best.pt`, `runs_official/` | 45 + 6 | 1.19 GB | |
| Paper Table 2, Stage 1: `scripts/checkpoints/separate/` (12 single band), `stage2/` (6 input fusion), `stage3/` (4 feature fusion), `pipeline_output/stage1_dual/runs/*/weights/best.pt` (2) | 24 | 8.79 GB | file names in `scripts/scripts/evaluate_all_stages.py` |
| **Reporting set (best checkpoints behind every table)** | **165** | **12.92 GB** | 24 of these files are larger than 100 MB |
| `last.pt` of the paper runs | 143 | 4.67 GB | last epoch, not used for reporting |
| Per-epoch Stage 1 checkpoints (`*_epoch_N.pt` of Faster R-CNN and RetinaNet) | 273 | 86.47 GB | training state; regenerable by retraining; **not deleted** |
| Other Stage 1-3 development checkpoints and copies | 45 + 8 | 13.80 GB | `runs/` holds copies of Stage 1 files |
| RT-DETR-L stage-3 streams used by `stage1_late_fusion.py` as a check (reproduces 0.5911) | 2 | 0.13 GB | `scripts/checkpoints/stage3/rtdetr_stage3/` |
| Superseded: `pipeline_output/archive_fixed_dataorder_2026-10-06/` | 210 | 6.51 GB | trained before the data-loader seed fix |
| **`github_release_assets/checkpoints/` (45 files)** | 45 | 1.46 GB | **Not the paper's models.** Byte-identical to the superseded runs (`DISCREPANCIES.md` D1). Do not publish as the paper's weights. |
| Exploratory (`best_model_eval/`) | 36 | 2.66 GB | September 2026 experiments, not in the paper |
| COCO-pretrained starting weights (`yolo26*.pt`, `rtdetr-x.pt`, `rtdetr-l.pt`, `yolov5xu.pt`; 19 files incl. duplicates) | 19 | 1.09 GB | third-party (Ultralytics, AGPL-3.0); `best_model_eval/rtdetr-l.pt` is read by `train_single_model.py` and must stay at that path; do not redistribute as ours |

The rows add up to all 946 files (129.7 GB); sizes are exact in the manifest.

## GitHub limits and where to host

* `git push` rejects files over 100 MB: **352 weight files (110.5 GB) are over the limit**, 480 are over the 50 MB warning size. The largest file is 0.95 GB. Nothing is over 2 GB.
* **GitHub Release assets** accept files up to 2 GB each and are the simplest place for the reporting set. The old release plan (`github/scripts/download_checkpoints.py`, `github/checkpoints/`) already
  expects this layout (tag `v1.0`), but with the wrong files (D1).
* **Zenodo or Hugging Face Hub** are better for the full reporting set (12.9 GB, many files): they give a DOI / versioned repository to cite in the paper. Choose one and put its URL in the README.
* **Git LFS** works but the free quota on GitHub is small compared with 12.9 GB; check current pricing before choosing it.
* Minimum useful release: the three `yolo26l_joint` checkpoints (0.16 GB). Natural extension: the 84 Stage 2 `best.pt` (2.55 GB) and the RASMD / late-fusion sets (1.6 GB).
* Whatever is published, publish the SHA-256 list (`checkpoints_manifest.tsv` columns `path`, `sha256`) next to it and recompute after upload.

## Things to know before publishing a checkpoint

1. **Embedded local paths.** Ultralytics stores the training configuration in the checkpoint. For example `yolo26l_joint_seed7/weights/best.pt` contains
   `train_args.data = /home/deepak/Sourabh/vehicle/.cache/scene_split/joint.yaml` and `train_args.project = /home/deepak/Sourabh/vehicle/pipeline_output/single_model/runs`; other runs contain `/home/saurabh/...` or `/home/faculty1/...`.
   These are local user names and directory layouts. The originals were left untouched. If you do not want to publish them, create **new** files for publication.
   A scrub of the string values in `train_args` / `train_metrics` / `train_results` was tried on a scratch copy of one checkpoint: afterwards no path-like string remained and Ultralytics still loaded it (`task=detect`, `nc=9`).
   Outputs of such a step must get their own checksums; do not overwrite the originals.
2. **Licence stamp.** Ultralytics writes `license: AGPL-3.0` into each checkpoint, and the training code imports Ultralytics (AGPL-3.0). The repository's MIT licence covers the authors' own code only; decide the licence of the weights deliberately
   and say so in the README.
3. **Dataset terms.** RASMD is CC BY-NC-SA 4.0 (per the authors' notes); weights trained on it should carry compatible terms. For IDD-AW, see `DATASET.md`.
4. **ACM / CFT / gated-ACM / luminance-control checkpoints are pickled with their Python classes.** Loading needs `acm_fusion` / `fusion_variants` from `scripts/scripts/` on the import path (or `rgbnir_det` from `github/` for the ACM ones). Plain, 4-channel, joint and RT-DETR-L checkpoints load with Ultralytics alone.
5. **`best.pt` stores `epoch = -1`** (the stripped final checkpoint); the number of epochs trained is in the run's `results.csv` (70 for every paper run).

## Restoring a checkpoint

Place the file at its path from the manifest, relative to the repository root, for example
`pipeline_output/single_model/runs/yolo26l_joint_seed42/weights/best.pt`, and check it:

```bash
sha256sum pipeline_output/single_model/runs/yolo26l_joint_seed42/weights/best.pt
grep yolo26l_joint_seed42/weights/best.pt docs/checkpoints_manifest.tsv | cut -f4
```
