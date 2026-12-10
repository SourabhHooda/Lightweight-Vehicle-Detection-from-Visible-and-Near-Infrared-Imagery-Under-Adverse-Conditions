# Lightweight Vehicle Detection from Visible and Near-Infrared Imagery Under Adverse Conditions

Code, result files and documentation for the manuscript of the same title (Sourabh, Deepak Dhillon, Abhishek Pawar;
School of Artificial Intelligence, Bennett University). The study asks which detector to use, and whether and how to use
near-infrared (NIR) imagery, for vehicle detection in fog, rain, snow and low light, on IDD-AW (RGB + NIR) and RASMD (RGB + SWIR).

## Findings reported in the paper

* A two-stage selection pipeline: Stage 1 screens six detector families (Faster R-CNN, RetinaNet, FCOS, Deformable DETR, RT-DETR, YOLOv5) on each band and with input-level, feature-level and late fusion; Stage 2 runs a leakage-free benchmark of YOLO26 (n, s, m, l) and RT-DETR-L with three seeds.
* No NIR design improves on the same detector on RGB. Paired differences in test mAP50 lie between -0.012 and +0.008 (ten NIR designs, three seeds); late fusion is worse by 0.021 (95 % CI [-0.027, -0.015]).
* Joint training of one 3-channel detector on RGB and NIR frames costs no accuracy on either band. Applying the selection rule on validation scenes picks **YOLO26-l trained jointly on RGB and NIR**: 24.8 M parameters, 86.1 GFLOPs, about 5 ms per frame on an RTX 5000 Ada, test mAP50 **0.575 +- 0.006 (RGB)** and **0.544 +- 0.004 (NIR)**.
* The same picture on RASMD's RGB and SWIR imagery (with a leakage-free split of our own).

Numbers above and in `docs/` were checked against the result files: `tools/verify_manuscript_numbers.py` recomputes Tables 1-5 and the in-text claims from the raw per-seed results (247 comparisons pass; three differences are listed in [`docs/DISCREPANCIES.md`](docs/DISCREPANCIES.md): two rounding items in Table 3 and one sentence in Sect. 6).

## What is in this repository

| Path | Contents |
|---|---|
| `scripts/scripts/` | **The research code that produced the paper**, unchanged: split builders, `train_single_model.py`, the ACM / CFT / gated-ACM / luminance-control models, the scheduler, the evaluators, Stage 1 trainers and evaluators. |
| `scripts/backup_*`, `scripts/checkpoints/`, `scripts/runs/` | Earlier versions of five scripts; training logs, `args.yaml` and `results.csv` of Stage 1-3 runs (no weights). |
| `pipeline_output/` | Result files: `single_model/` (IDD-AW Stage 2), `rasmd/`, `leakfree/` (late fusion), `stage1_dual/`, `analysis/`, `miou/`; per-run `results.csv` + `args.yaml`; queues and driver scripts; split manifests. `archive_fixed_dataorder_2026-10-06/` holds summaries of superseded runs. |
| `tests/` | Stage 1 re-evaluation records (CSV / JSON / logs). Despite the name these are results, not unit tests. |
| `github/` | An earlier, installable re-packaging of part of the Stage 2 study (`rgbnir_det`, its scripts, tests, tables, figures). **Partly out of date, read `docs/DISCREPANCIES.md` D1-D5 before using it.** Kept under its original name because `manuscript/make_v7_figures.py` reads `github/results/summary.json`. |
| `manuscript/` | Figure scripts (`make_v7_figures.py`), bibliography helper, and the three figures the paper includes. The LaTeX source and PDF are not included. |
| `best_model_eval/` | Exploratory RT-DETR feature-fusion experiments (September 2026, code and metrics). Not part of the paper. |
| `tools/verify_manuscript_numbers.py` | Recomputes the paper's tables from the raw results. Added when this repository was prepared; not used to produce any number. |
| `docs/` | Documentation (below). |

**Not included:** the datasets, the model weights (946 files, 129.7 GB, listed with checksums in [`docs/checkpoints_manifest.tsv`](docs/checkpoints_manifest.tsv)), prediction caches, and the 50 GB `.cache/` of derived images.

## Documentation

| Document | Content |
|---|---|
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | Installation, directory layout the scripts require, and the exact commands for splits, training, evaluation, inference and figures |
| [`docs/CODE_TO_MANUSCRIPT.md`](docs/CODE_TO_MANUSCRIPT.md) | Which script, queue, result file and checkpoint produced each table, figure and claim |
| [`docs/EXPERIMENTS_AND_RESULTS.md`](docs/EXPERIMENTS_AND_RESULTS.md) | Experiments, protocol, recorded settings, result files, history of reruns |
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset structure, classes, splits, sources, licences |
| [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) | Which weights belong to the paper, sizes, hosting options |
| [`docs/DISCREPANCIES.md`](docs/DISCREPANCIES.md) | Differences between manuscript, code, results and the old release; nothing was silently fixed |
| [`docs/VALIDATION_REPORT.md`](docs/VALIDATION_REPORT.md) | What was checked, what passed, failed, and was not run |
| [`docs/PUBLICATION_CHECKLIST.md`](docs/PUBLICATION_CHECKLIST.md) | Steps and decisions before the repository is made public |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # see the note on torch/CUDA in the file

# Read the results and check the paper's numbers (no GPU, no data, no weights needed)
python tools/verify_manuscript_numbers.py --pdf /path/to/the_paper.pdf     # needs `pdftotext`
cat pipeline_output/single_model/summary.md                                 # Stage 2 results table
```

To retrain or re-evaluate you need the datasets and the directory layout described in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).
**Training and evaluation were not re-run while preparing this repository** (they take days of GPU time and the evaluators overwrite
`pipeline_output/*.json`); what was run is listed in the validation report.

## Citation and licence

See [`CITATION.cff`](CITATION.cff) and [`LICENSE`](LICENSE) (MIT, copied from `github/`; the authors still need to confirm the choice, see the checklist).
The code depends on Ultralytics (AGPL-3.0) and uses COCO-pretrained Ultralytics weights; IDD-AW and RASMD are governed by their own terms (`docs/DATASET.md`).
