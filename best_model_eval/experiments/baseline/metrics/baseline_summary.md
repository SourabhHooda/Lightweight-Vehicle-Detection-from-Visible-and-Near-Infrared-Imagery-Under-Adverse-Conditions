# Experiment 0 / Baseline — `train_feature_fusion_rtdetr.py`

Source script (unmodified): `/home/faculty1/Sourabh/vehicle/best_model_eval/train_feature_fusion_rtdetr.py`
Run artifacts source: `/home/faculty1/Sourabh/vehicle/scripts/checkpoints/stage3/rtdetr_stage3/` (trained 2026-08-13)

## What this script actually does (verified by reading `main()`, not the docstring/class definitions)

The file's docstring and the classes defined at the top (`CrossModalTokenAttention`,
`DualStreamRTDETR`, `FusionRTDETRDataset`, `DualStreamRTDETRTrainer`) describe a genuine
feature-level / mid-fusion architecture (two HybridEncoders feeding a cross-modal attention
module into a shared decoder). **None of these classes are instantiated or called anywhere in
`main()`.** They are dead code.

What `main()` actually executes is:
1. Train a full RT-DETR-l (`rtdetr-l.pt` pretrained) on the RGB stream alone, end to end, via
   plain `ultralytics.RTDETR.train()`.
2. Train a second, completely independent RT-DETR-l on the NIR stream alone, same way.
3. At evaluation time only, run both trained models' `.predict()` on the val set and combine
   their boxes post-hoc with Weighted Box Fusion (`weights=[1.0 rgb, 1.5 ir]`, `iou_thr=0.5`,
   `conf=0.25` pre-filter).

This is **late/decision fusion**, not feature/mid-fusion. No joint training, no gradient ever
flows between the two streams, no cross-modal attention is ever applied.

## Architecture
- Base detector: RT-DETR-L (Ultralytics 8.4.93), COCO-pretrained (`rtdetr-l.pt`), full fine-tune (no frozen layers, `freeze=null`).
- Two independent single-modality instances (RGB, NIR), same architecture, no weight sharing after init.
- Fusion: post-hoc Weighted Box Fusion over the two streams' predictions (not a trained fusion module).

## Dataset
- RGB: `.cache/rtdetr_yolo/dataset.yaml` — 3355 train / 475 val images.
- NIR: `.cache/rtdetr_yolo_nir/dataset.yaml` — 3355 train / 475 val images.
- 9 classes: autorickshaw, bicycle, bus, car, caravan, motorcycle, trailer, truck, vehicle_fallback.
- **Leakage check (2026-08-19, this session): 0 train/val path overlap, 0 duplicate images in val (md5), RGB↔NIR pairing fully matched both splits (3355/3355 train, 475/475 val), 0 out-of-range class IDs.** Dataset is clean — no leakage found.

## Train/val split
Fixed pre-built cache split (not re-split by this script), same split reused by every other stage in this project.

## Hyperparameters (identical for both streams, per `args.yaml`)
| Param | Value |
|---|---|
| Image size | 640 |
| Batch size | 8 |
| Epochs | 70 (run to completion, all 70/70) |
| Optimizer | requested `auto` → Ultralytics resolved to **AdamW(lr=0.000769, momentum=0.9)** (the script's own `--lr 5e-5` argparse default is silently ignored — `optimizer=auto` overrides it) |
| LR schedule | Cosine (`cos_lr=True`), `lrf=0.01` |
| Warmup | 10 epochs (`warmup_epochs=10`) |
| Weight decay | 0.0005 (Ultralytics default; script never sets it explicitly) |
| Augmentation | Ultralytics defaults, never overridden: mosaic=1.0, hsv_h/s/v=0.015/0.7/0.4, fliplr=0.5, translate=0.1, scale=0.5, close_mosaic=10 (last 10 epochs mosaic-free). No custom weather-aware augmentation. |
| Frozen layers | None (`freeze=null`, full fine-tune) |
| Loss | Ultralytics native RT-DETR loss (Hungarian matcher; box=7.5, cls=0.5, dfl=1.5 gains) |
| Early stopping | **Not disabled** — `patience=100` (Ultralytics default). Script never passes `patience=0`, unlike every other training script in this project (established convention is `patience=0`, fixed-epoch benchmarking). Did not matter this run since 70 < 100, but it's a live deviation from project convention. |
| Eval conf/IoU (WBF stage) | `conf=0.25` pre-filter per stream, WBF `iou_thr=0.5`, stream weights `[1.0 rgb, 1.5 ir]` |
| Eval conf/IoU (per-stream training-time val) | Ultralytics internal defaults (`conf` sweep, NMS `iou=0.7`) |
| Workers | 4 (hardcoded in the `.train()` call, not a CLI flag) |

## Evaluation metric — two different, disagreeing implementations exist for this exact model

1. **This script's own output** (`final_results.csv`, via `feature_fusion_modules.evaluate_detections`):
   a self-written, 11-point Pascal-VOC-style interpolated AP, IoU-swept 0.50→0.95 step 0.05,
   P/R/F1 computed at a fixed conf=0.5 threshold on the WBF-fused boxes.
   → **P=0.6553, R=0.5267, F1=0.5840, mAP50=0.4492, mAP50-95=0.3513**

2. **Ultralytics' own native validation** of each single-modality stream (COCO-style continuous
   AP integration, run automatically during/after training on that stream alone):
   - RGB stream, best checkpoint (epoch 43): **P=0.600, R=0.596, mAP50=0.6149, mAP50-95=0.4665**
   - RGB stream, final checkpoint (epoch 70): P=0.491, R=0.638, mAP50=0.6034, mAP50-95=0.4621
   - NIR stream, best checkpoint (epoch 40): **P=0.722, R=0.532, mAP50=0.5690, mAP50-95=0.4186**
   - NIR stream, final checkpoint (epoch 70): P=0.597, R=0.519, mAP50=0.5489, mAP50-95=0.4043

Per prior work in this project (`evaluate_all_stages.py`, a separately validated/bug-fixed
apples-to-apples evaluator covering all 35 models across all 4 stages), this exact model was
previously scored at **wbf_fused mAP50=0.591, rgb_stream_alone mAP50=0.588** — both close to the
user's stated "~0.59" baseline, and neither matches this script's own `final_results.csv` number
(0.449). The script's own WBF-fusion evaluation is, on its own numbers, **worse than the RGB
stream alone** — i.e. late fusion is actively hurting here, not helping, under its own metric.

**This discrepancy is flagged to the user; see the accompanying message for the pending decision
on which metric governs experiment accept/reject going forward.**

## Checkpointing
Ultralytics-native `best.pt` (highest fitness = weighted mAP50-95/mAP50) + `last.pt` per stream,
saved automatically every epoch (`save_period=-1` = only best/last kept, no periodic snapshots).

## GPU
Single GPU, `device=0`, AMP enabled. Total logged VRAM capacity 33.8GB. No explicit peak-memory
logging in this script (unlike some sibling scripts in this project); batch=8/imgsz=640 for
RT-DETR-L is well inside this GPU's headroom based on this project's established VRAM ceilings
for similar architectures.

## Training time
RGB stream: 6236.47s (1.73h) for 70 epochs. NIR stream: 6182.40s (1.72h) for 70 epochs. Streams
run **sequentially** (not parallel) in this script → ~3.46h total wall-clock for the full baseline run.
