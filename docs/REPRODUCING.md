# Installing, running and reproducing

Read [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) first for what has and has not been executed. In short: the result files, the
splits, the checkpoints (loading and one CPU inference) and the unit tests were checked; **no model was retrained and no evaluation
script was re-run**, because training takes days of GPU time and the evaluators overwrite the result JSON files.
Commands marked *(not executed)* below are taken from the scripts' own docstrings / argument parsers and from the project's driver
scripts (`pipeline_output/single_model/*.sh`), not from a successful run in this repository.

## 1. Environment

Original environment: Linux, Python 3.11.15, NVIDIA RTX 5000 Ada (32 GB), Intel Core Ultra 7 265, torch 2.13.0+cu130, Ultralytics 8.4.95.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # versions are those of the original environment
```

If `import transformers` fails with a `torchaudio` error, uninstall `torchaudio` (see the note at the end of `requirements.txt`).
Set `YOLO_CONFIG_DIR` to a scratch folder if you do not want Ultralytics to rewrite `~/.config/Ultralytics/settings.json` on import.

## 2. Directory layout the scripts require

The research scripts locate the project root with `ROOT = Path(__file__).resolve().parents[2]`, so they must stay at
`<root>/scripts/scripts/` and `<root>` must be this repository's top level. They read and write below `<root>`:

```
<root>/dataset/                        IDD-AW with our labels (docs/DATASET.md)           input
<root>/.cache/scene_split/...          created by build_scene_split.py, build_rgbn_cache.py
<root>/.cache/rasmd, .cache/rasmd_official   created by build_rasmd_split.py (needs the RASMD data)
<root>/yolo26{n,s,m,l}.pt              COCO-pretrained starts (YOLO26); the scripts pass these file names to Ultralytics
<root>/best_model_eval/rtdetr-l.pt     COCO-pretrained RT-DETR-L start; the path is hard-coded in train_single_model.py
<root>/pipeline_output/...             runs, caches and result JSON (written)
```

Hard-coded values you must edit on a new machine (they were deliberately not changed in this repository):

| File | What |
|---|---|
| `scripts/scripts/scheduler.py` line 25 | `PY = "/home/saurabh/miniconda3/envs/env/bin/python"` |
| `pipeline_output/single_model/*.sh`, `leakfree/run_all.sh` | `cd ~/Sourabh/vehicle` and `PY=~/miniconda3/envs/env/bin/python` |
| `scripts/scripts/build_rasmd_split.py` line 31 | `SRC = ~/Sourabh/rasmd/RASMD_detection_V2/split_data` |
| `scripts/scripts/stage1_separate/*.py`, `stage2_input_fusion/*.py`, `stage3_feature_fusion/*.py`, `stage4_ensemble/*.py`, `evaluate_*.py` | defaults like `/home/faculty1/Sourabh/vehicle/...` (most can be overridden with `--output-root`, `--data-yaml`, ... where the script has such an option) |
| `scripts/data.yaml`, `scripts/data_yolo.yaml` | `path: /home/faculty1/Sourabh/vehicle/dataset` (Stage 1 data config) |
| `.cache/**/dataset.yaml` | absolute paths; rewritten by the `build_*` scripts |

## 3. Build the splits and caches

```bash
ln -s /path/to/iddaw_det dataset                     # layout in docs/DATASET.md
python scripts/scripts/build_scene_split.py          # 2,924 / 431 / 475 split as symlinks; writes pipeline_output/leakfree/split_manifest.json
python scripts/scripts/build_rgbn_cache.py           # 4-channel R,G,B,NIR PNGs (~20 GB) + .cache/scene_split/joint.yaml
cp docs/configs/stage1.yaml.template .cache/scene_split/rgbn/stage1.yaml    # then edit `path:`; only for Stage 1 feature fusion

# second dataset (needs the RASMD V2 data; see DATASET.md)  (not executed)
python scripts/scripts/build_rasmd_split.py          # leakage-free split -> .cache/rasmd
python scripts/scripts/build_rasmd_split.py --official   # RASMD's own split, control -> .cache/rasmd_official
```

`build_scene_split.py` was executed in a scratch copy: the manifest it wrote is identical to `pipeline_output/leakfree/split_manifest.json`.

## 4. Train

One run (writes to `pipeline_output/single_model/runs/<arch>_<input>_seed<seed>/`):

```bash
python scripts/scripts/train_single_model.py --arch yolo26l --input joint --seed 42        # the selected model  (not executed)
python scripts/scripts/train_single_model.py --arch yolo26s-acm --input rgbn --seed 42 --cache ram
python scripts/scripts/train_single_model.py --arch yolo26n --input rgb --seed 42 --smoke   # 1 epoch on 3% of the data, setup check
```

* `--arch`: `yolo26{n,s,m,l}`, `yolo26{n,s,m}-{acm,cft,acmia,acmlum}`, `rtdetr-l`. `-acm` is the ACM NIR branch, `-cft` the cross-modality fusion
  transformer, `-acmia` gated ACM, `-acmlum` the luminance control (paper Sect. 4.3-4.4).
* `--input`: `rgb`, `nir`, `rgbn` (4-channel; required for the `-acm/-cft/-acmia/-acmlum` architectures), `joint` (RGB and NIR frames pooled, 3 channels); with `--dataset rasmd|rasmd-official`: `rgb`, `swir`, `rgbn`, `joint`.
* Recipe (identical for every run, see `args.yaml` of each run): COCO-pretrained, 70 epochs, 640 x 640, Ultralytics default augmentation, `close_mosaic=10`,
  YOLO26 batch 16; RT-DETR-L batch 8, `lr0=5e-5`, `lrf=0.01`, 10 warm-up epochs, cosine schedule. `--seed` sets initialisation **and**, through
  `ultralytics.data.build.RANK = seed`, the data order and augmentation (Ultralytics 8.4.95 otherwise seeds its loader with a constant).
* Late-fusion RT-DETR-L streams: `python scripts/scripts/train_leakfree_rtdetr.py --modality rgb|nir --seed 42` -> `pipeline_output/leakfree/runs/seed42_rgb`.
* Stage 1 feature fusion for the two strongest families (paper Table 2): `python scripts/scripts/train_stage1_dual.py --arch yolov5xu --seed 42` and `--arch rtdetr-x --seed 0`.

Queue of runs, with a GPU-memory budget (`<arch> <input> <seed> [dataset]` per line; the queue skips finished runs):

```bash
python scripts/scripts/scheduler.py pipeline_output/single_model/queue_trueseed.txt --max-jobs 4 --budget-gb 30 --after none   # (not executed)
```

`queue_trueseed.txt` lists 114 runs (66 IDD-AW, 6 late-fusion streams, 36 RASMD, 6 RASMD official). The 29 additional "round 2" runs
(YOLO26-l RGB / joint, NIR-only YOLO26-n/s/m, RT-DETR-L joint, RASMD joint models, the two Stage 1 feature-fusion models) were launched by a
coordinator whose script and queue file are **not in the project**; the jobs are named in `pipeline_output/single_model/cluster_manifest_round2.json`
and can be started with the single-run commands above (`docs/DISCREPANCIES.md` D13). 78 of the 84 IDD-AW runs use batch 16, the 6 RT-DETR-L runs batch 8.

## 5. Evaluate

All evaluators read the finished runs under `pipeline_output/` and **overwrite their result file**; run them in a fresh checkout, not on top of the
released results, unless that is what you want. Thresholds and checkpoints are chosen on the validation scenes only; the test images are scored once
with pycocotools.

```bash
python scripts/scripts/single_model_eval.py 0               # IDD-AW Stage 2 -> pipeline_output/single_model/single_model_results.json   (+ prediction cache)
python scripts/scripts/leakfree_eval.py 0                   # late-fusion RT-DETR-L + WBF, bootstrap -> pipeline_output/leakfree/leakfree_results.json
python scripts/scripts/rasmd_eval.py 0                      # RASMD -> pipeline_output/rasmd/rasmd_results.json
python scripts/scripts/review_analysis.py                   # gamma, gate, per-condition deltas -> pipeline_output/single_model/review_analysis.json
python scripts/scripts/single_model_eval.py 0 --latency     # GPU / CPU latency; ONLY on an otherwise idle machine
python scripts/scripts/summarize_single_model.py            # -> pipeline_output/single_model/summary.{md,json}
python scripts/scripts/rasmd_eval.py --summary              # RASMD table with paired intervals
```

The order used for the paper is in `pipeline_output/single_model/after_trueseed.sh` and `eval_round2.sh`.
Stage 1 (paper Table 2): `scripts/scripts/evaluate_all_stages.py` (writes `tests/eval_results_all_stages.csv`; it fails to import in the original environment because
of the `torchaudio` mismatch), `stage1_late_fusion.py` (-> `tests/stage1_late_fusion.{json,csv}`), `eval_stage1_dual.py` (-> `tests/stage1_dual_results.{json,csv}`).
The Stage 1 trainers are `scripts/scripts/stage{1_separate,2_input_fusion,3_feature_fusion}/train_*.py`; `scripts/README.md` lists their command lines (the epoch counts
there differ from the recorded `args.yaml` for RT-DETR and YOLOv5, `DISCREPANCIES.md` D9).

## 6. Inference with a trained model

Standard Ultralytics checkpoints (`rgb`, `nir`, `rgbn`, `joint`, RT-DETR-L) load with plain Ultralytics. ACM checkpoints need `acm_fusion` importable
and CFT / gated / luminance checkpoints need `fusion_variants` (both are in `scripts/scripts/`). Verified by loading final checkpoints (see the validation report).

```bash
# the selected model on one RGB frame and on the matching NIR frame (executed on CPU; weights restored from pipeline_output/single_model/runs/yolo26l_joint_seed42/weights/best.pt)
python github/scripts/predict.py --weights yolo26l_joint_seed42.pt --arch yolo26l --rgb frame_rgb.png --out preds_rgb --device cpu
python github/scripts/predict.py --weights yolo26l_joint_seed42.pt --arch yolo26l --rgb frame_nir.png --out preds_nir --device cpu
```

A joint model is a 3-channel detector: pass the NIR frame where the RGB frame goes. 4-channel and ACM models additionally need `--nir` with the same file name.
`predict.py` writes an annotated image and a YOLO-format text file (`class cx cy w h confidence`). This is a command check, not an accuracy check.

## 7. Figures and number checks

```bash
python github/scripts/make_figures.py --results-dir github/results --out /tmp/figs     # Fig. 2 (accuracy vs compute)         (not executed)
python manuscript/make_v7_figures.py                                                   # Figs. 3 and 4; needs the prediction caches that
                                                                                       # single_model_eval.py / rasmd_eval.py write to pipeline_output/*/cache  (not executed)
python tools/verify_manuscript_numbers.py --pdf the_paper.pdf --verbose                # recompute Tables 1-5 and in-text claims; no GPU, no data
```

`make_v7_figures.py` writes into `manuscript/figures/`; point it elsewhere if you do not want the three figures overwritten. Fig. 1 is drawn in TikZ inside the paper source.

## 8. Putting released weights back

Weights are not in this repository (`docs/CHECKPOINTS.md`). To run an evaluator on a downloaded checkpoint, place it at its original relative path, for example
`pipeline_output/single_model/runs/yolo26l_joint_seed42/weights/best.pt`; `docs/checkpoints_manifest.tsv` lists every path with its SHA-256.
