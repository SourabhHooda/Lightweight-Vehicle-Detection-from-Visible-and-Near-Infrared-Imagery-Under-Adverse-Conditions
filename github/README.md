# Lightweight Vehicle Detection from Visible and Near-Infrared Imagery Under Adverse Conditions

Code, annotations, trained models and results for a leakage-free study of single-model RGB and RGB+NIR (near-infrared) vehicle detectors on IDD-AW. The study covers fog, rain, snow and low light, with nine vehicle classes.

**Question.** Does adding pixel-aligned NIR imagery to a lightweight detector improve vehicle detection in adverse conditions, at any compute budget?

**Answer on IDD-AW: no.** We tested four ways to use NIR with YOLO26 at three model sizes, plus RT-DETR-L, over three seeds:
- 4-channel early fusion;
- a NIR branch fused by Asymmetric Contextual Modulation (ACM);
- one model trained on RGB and NIR frames pooled together;
- two-stream late fusion.

None beats the same model on RGB alone. The most efficient choice is RGB-only YOLO26: **YOLO26-m reaches 0.580 mAP50 at 68 GFLOPs**, within 0.014 of RT-DETR-L at 65% of its compute and 43% of its CPU latency.

![Accuracy against compute](figures/accuracy_vs_compute.png)

## Main results

Test mAP50 on the 475 held-out images (mean ± s.d. over seeds 42, 7 and 123). Every threshold and checkpoint was chosen on held-out *validation* scenes. Δ is the paired difference to the same model trained on RGB, with a 95% t-interval. Latency is batch 1, 640×640, FP32, end-to-end Ultralytics prediction, on an RTX 5000 Ada GPU and an Intel Core Ultra 7 265 CPU.

| Model | Input | mAP50 | Δ vs RGB [95% CI] | Params (M) | GFLOPs | GPU ms | CPU ms |
|---|---|---|---|---|---|---|---|
| YOLO26-n | RGB | 0.489 ± 0.006 | — | 2.4 | 5.2 | 3.7 | 15 |
| YOLO26-n | RGB+NIR, 4-channel | 0.479 ± 0.008 | −0.010 [−0.014, −0.005] | 2.4 | 5.2 | 4.0 | 15 |
| YOLO26-n | RGB+NIR, ACM | 0.487 ± 0.008 | −0.002 [−0.037, +0.033] | 2.7 | 6.2 | 4.7 | 18 |
| YOLO26-s | RGB | 0.543 ± 0.003 | — | 9.5 | 20.5 | 3.8 | 30 |
| YOLO26-s | RGB+NIR, 4-channel | 0.539 ± 0.009 | −0.004 [−0.027, +0.018] | 9.5 | 20.6 | 4.1 | 32 |
| YOLO26-s | RGB+NIR, ACM | 0.539 ± 0.006 | −0.004 [−0.012, +0.004] | 10.6 | 24.5 | 4.8 | 37 |
| YOLO26-m | RGB | **0.580 ± 0.003** | — | 20.4 | 67.9 | 4.0 | 72 |
| YOLO26-m | RGB+NIR, 4-channel | 0.567 ± 0.010 | −0.013 [−0.043, +0.018] | 20.4 | 68.0 | 4.3 | 80 |
| YOLO26-m | RGB+NIR, ACM | 0.574 ± 0.010 | −0.006 [−0.024, +0.013] | 23.1 | 82.5 | 5.1 | 102 |
| RT-DETR-L | RGB | **0.594 ± 0.008** | — | 32.0 | 103.5 | 8.5 | 167 |
| RT-DETR-L | RGB+NIR, 4-channel | 0.585 ± 0.004 | −0.009 [−0.029, +0.012] | 32.0 | 103.5 | 8.7 | 154 |
| RT-DETR-L ×2 | late fusion (WBF) | 0.573 ± 0.005 | −0.020 [−0.040, −0.001] | 64.0 | 207 | 18.2 | — |

Full tables (per condition, joint RGB+NIR training, late-fusion variants) are in [`results/tables/`](results/tables). Parameter and FLOP counts are for the inference model, with BatchNorm folded.

## Repository layout

```
rgbnir_det/          Python package: paths, data loading, ACM model, WBF, metrics, recipes
scripts/             pipeline steps (prepare_split → build_rgbn_images → train / run_queue → evaluate → summarize → make_figures), predict.py, download_checkpoints.py
configs/experiments/ run queues: all.txt (45 runs), single_model.txt, late_fusion.txt, quick.txt
splits/              the exact scene split used in the paper
results/             released results: JSON, Markdown tables, per-run training logs (run_logs/)
figures/             figures generated from results/
checkpoints/         checksums and download instructions (weights are on the Releases page)
data/                dataset instructions (images are not redistributed)
tests/               unit tests (metrics vs pycocotools, WBF, ACM model, split integrity)
archive/             original development-study scripts (reference only, not maintained)
```

## Installation

```bash
git clone https://github.com/SourabhHooda/Lightweight-Vehicle-Detection-from-Visible-and-Near-Infrared-Imagery-Under-Adverse-Conditions.git
cd Lightweight-Vehicle-Detection-from-Visible-and-Near-Infrared-Imagery-Under-Adverse-Conditions
conda env create -f environment.yml && conda activate rgbnir-det
# or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .
python -m pytest -q        # 7 tests, CPU only, under a minute
```

Tested with Python 3.11, PyTorch 2.13, Ultralytics 8.4.95, on Linux with one NVIDIA RTX 5000 Ada (32 GB). If the default PyTorch wheel doesn't match your CUDA driver, install PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)), then the requirements.

## Reproducing the paper

### 1. Tables and figures from the released results (no GPU)

```bash
python scripts/summarize.py --results-dir results
python scripts/make_figures.py --results-dir results --out figures
```

### 2. Data

Download IDD-AW and the annotations, and arrange them as described in [`data/README.md`](data/README.md). Then:

```bash
export RGBNIR_DATA=/path/to/iddaw_det      # or pass --data-root to every script
export RGBNIR_WORK=/path/to/work           # outputs; default ./work
python scripts/prepare_split.py            # scene-level train 2,924 / val 431 / test 475 (symlinks)
python scripts/build_rgbn_images.py        # 4-channel R,G,B,NIR images (~20 GB)
```

### 3. Evaluate the released checkpoints

```bash
python scripts/download_checkpoints.py --all
python scripts/evaluate.py                 # accuracy for every run (thresholds chosen on validation)
python scripts/evaluate_late_fusion.py     # two-stream reference
python scripts/evaluate.py --latency       # on an otherwise idle machine
python scripts/summarize.py && python scripts/make_figures.py
```

### 4. Retrain everything

```bash
python scripts/run_queue.py configs/experiments/quick.txt --max-jobs 2 --evaluate    # 4 small runs, ~1 h
python scripts/run_queue.py configs/experiments/all.txt --max-jobs 4 --budget-gb 30 --evaluate
```

`all.txt` holds 45 runs of 70 epochs each: about 24 hours on one 32 GB GPU with four concurrent jobs. Use `--max-jobs 1 --budget-gb 12` on a smaller GPU. The queue skips finished runs, so it can be restarted at any time. To train a single model:

```bash
python scripts/train.py --arch yolo26s --input rgb --seed 42
python scripts/train.py --arch yolo26s-acm --input rgbn --seed 42 --cache ram
python scripts/train.py --arch yolo26n --input rgbn --seed 42 --smoke   # 1-epoch setup check
```

Runs are deterministic up to GPU non-determinism in a few PyTorch kernels (for example `grid_sample` backward in RT-DETR). Expect seed-level differences of the size shown in the table.

## Inference on your own images

```bash
# RGB model
python scripts/predict.py --weights work/runs/yolo26m_rgb_seed42/weights/best.pt --arch yolo26m --rgb my_rgb/ --out preds/
# RGB+NIR model: pixel-aligned RGB and NIR frames with identical file names
python scripts/predict.py --weights work/runs/yolo26s-acm_rgbn_seed42/weights/best.pt --arch yolo26s-acm --rgb my_rgb/ --nir my_nir/ --out preds/
```

## Method summary

**Input designs**, all trained with the same recipe:
- **RGB:** 3 channels.
- **4-channel:** R, G, B, NIR in one network; the first convolution is widened.
- **ACM:** YOLO26 plus a half-width NIR branch, fused into the RGB backbone at P3, P4 and P5 by Asymmetric Contextual Modulation (Dai et al., WACV 2021, as used in DNAT-Track). Each fusion is scaled by a learnable weight initialised to 0, so training starts from the RGB model.
- **Joint:** one 3-channel model trained on RGB and NIR frames pooled together.

**Late fusion:** two independently trained RT-DETR-L detectors merged by weighted boxes fusion (`rgbnir_det/wbf.py`).

**Training** (`rgbnir_det/recipes.py`): COCO-pretrained, 70 epochs, 640×640, Ultralytics default augmentation. YOLO26 uses batch 16; RT-DETR-L uses batch 8 with 10 warm-up epochs and a cosine schedule.

**Protocol:** the checkpoint, confidence threshold and fusion settings are all chosen on 431 validation images from held-out training scenes. The 475 test images (IDD-AW's validation pairs) are scored once with pycocotools.

**Statistics:** paired t-intervals over three seeds, and image- and scene-level bootstrap intervals (2,000 resamples).

## Citation

If you use this code or the annotations, please cite the accompanying paper (reference to be added on publication) and [`CITATION.cff`](CITATION.cff). Please also cite IDD-AW (Shaik et al., WACV 2024), Ultralytics YOLO26 (Jocher et al., arXiv:2606.03748) and ACM (Dai et al., WACV 2021).

## License

Code: MIT (see [`LICENSE`](LICENSE)). The IDD-AW imagery is governed by its own terms and is not included. The annotations are released for research use, subject to IDD-AW's terms.
