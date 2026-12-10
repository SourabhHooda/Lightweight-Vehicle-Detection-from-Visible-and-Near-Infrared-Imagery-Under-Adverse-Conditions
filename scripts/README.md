# RGB + NIR Vehicle Detection Pipeline

Multi-modal vehicle detection research on the adverse-condition dataset.
Goal: find the best RGB+NIR fusion architecture for a unified detection pipeline,
suitable for journal-level contribution.

---

## Dataset

```
dataset/
├── rgb/
│   ├── train/{fog,lowlight,rain,snow}/image/{scene}/*.png
│   └── test/ {fog,lowlight,rain,snow}/image/{scene}/*.png
├── nir/
│   ├── train/{fog,lowlight,rain,snow}/image/{scene}/*.png
│   └── test/ {fog,lowlight,rain,snow}/image/{scene}/*.png
```

Labels (YOLO format, shared with RGB):
```
dataset/rgb/{train,test}/{condition}/labels/{scene}/*.txt
```

**Split:** 3,355 train images · 475 test images · 4 conditions · 9 vehicle classes

| ID | Class |
|----|-------|
| 0 | autorickshaw |
| 1 | bicycle |
| 2 | bus |
| 3 | car |
| 4 | caravan |
| 5 | motorcycle |
| 6 | trailer |
| 7 | truck |
| 8 | vehicle_fallback |

---

## Prerequisites

```bash
pip install torch torchvision transformers ultralytics pycocotools opencv-python
```

GPU: NVIDIA RTX 5000 Ada (32 GB) — all batch sizes below target this card.
Lower VRAM: halve the batch sizes.

---

## Pipeline Overview

```
Stage 1  →  Train all 6 models on RGB alone and NIR alone  (12 runs)
            ↓
         Evaluate → pick top 2-3 architectures by mAP@.5
            ↓
Stage 2  →  Input fusion: 4-channel (RGB+NIR) early fusion for top models
            ↓
Stage 3  →  Feature fusion: dual-stream backbone, fused at FPN neck
            ↓
Stage 4  →  Ensemble / late fusion across modalities for final numbers
```

All checkpoints land in `scripts/checkpoints/`.
All run logs land in `scripts/runs/`.

---

## Stage 1 — Single-Modality Baselines

Train each model on RGB, then on NIR.  Run them sequentially on one GPU
(each training takes 2-8 hours depending on the model).

### Working directory

```bash
cd /home/faculty1/Sourabh/vehicle/scripts
```

### Faster R-CNN  (100 epochs, batch 4, lr 5e-3)

```bash
# RGB
nohup python3 scripts/stage1_separate/train_faster_rcnn.py \
  --modality rgb --epochs 100 --batch-size 4 --device 0 --workers 8 \
  --output-root checkpoints/separate --name faster_rcnn_rgb \
  > runs/logs/faster_rcnn_rgb.log 2>&1 &

# NIR  (start after RGB finishes)
nohup python3 scripts/stage1_separate/train_faster_rcnn.py \
  --modality nir --epochs 100 --batch-size 4 --device 0 --workers 8 \
  --output-root checkpoints/separate --name faster_rcnn_nir \
  > runs/logs/faster_rcnn_nir.log 2>&1 &
```

Checkpoint saved to: `checkpoints/separate/faster_rcnn_best.pt`
(rename after each run: `mv checkpoints/separate/faster_rcnn_best.pt checkpoints/separate/faster_rcnn_{rgb,nir}_best.pt`)

### FCOS  (100 epochs, batch 16, lr 2e-3)

```bash
nohup python3 scripts/stage1_separate/train_fcos.py \
  --modality rgb --epochs 100 --batch-size 16 --device 0 --workers 8 \
  --output-root checkpoints/separate \
  > runs/logs/fcos_rgb.log 2>&1 &
```

### RetinaNet  (100 epochs, batch 16)

```bash
nohup python3 scripts/stage1_separate/train_retinanet.py \
  --modality rgb --epochs 100 --batch-size 16 --device 0 --workers 8 \
  --output-root checkpoints/separate \
  > runs/logs/retinanet_rgb.log 2>&1 &
```

### RT-DETR  (150 epochs, batch 8, lr 5e-5)

```bash
nohup python3 scripts/stage1_separate/train_rtdetr.py \
  --modality rgb --epochs 150 --batch-size 8 --device 0 --workers 8 \
  --output-root checkpoints/separate \
  > runs/logs/rtdetr_rgb.log 2>&1 &
```

### YOLOv5xu  (150 epochs, batch 16)

```bash
nohup python3 scripts/stage1_separate/train_yolov5xu.py \
  --modality rgb --epochs 150 --batch-size 16 --device 0 --workers 8 \
  --output-root checkpoints/separate \
  > runs/logs/yolov5xu_rgb.log 2>&1 &
```

### Deformable DETR  (100 epochs, batch 8, lr 5e-6)

```bash
nohup python3 scripts/stage1_separate/train_def_detr.py \
  --modality rgb --epochs 100 --batch-size 8 --device 0 --workers 8 \
  --output-root checkpoints/separate \
  > runs/logs/def_detr_rgb.log 2>&1 &
```

> **Note:** Def-DETR is slow and memory-heavy. Keep lr at 5e-6 — higher values
> cause NaN divergence on IR modality.

### Monitor progress

```bash
# Live mAP from any log
grep -E 'mAP50|Epoch|Best' runs/logs/faster_rcnn_rgb.log | tail -20
```

---

## Stage 1 — Evaluate All Checkpoints

Once all 12 checkpoints exist in `checkpoints/separate/`, run the unified evaluator:

```bash
python3 scripts/evaluate_vehicle.py \
  --device 0 --workers 8 --conf 0.001

# To evaluate only specific models during training
python3 scripts/evaluate_vehicle.py --device 0 --models faster_rcnn fcos
```

Output:
- ASCII table: per-model × per-condition mAP@.5 and mAP@.5:.95
- `results/eval_results.csv`
- `results/eval_results.json`

**Decision gate:** pick the top 2-3 models by overall mAP@.5.
These go forward to Stage 2. Typically expect RT-DETR and Faster R-CNN to lead.

---

## Stage 2 — Input Fusion (Early Fusion)

4-channel (RGB+NIR concatenated) input to a single-stream network.
Run only the top models from Stage 1.

```bash
# Example: Faster R-CNN input fusion
nohup python3 scripts/stage2_input_fusion/train_faster_rcnn_rgb_ir.py \
  --epochs 100 --batch-size 16 --device 0 --workers 8 \
  --output-root checkpoints/input_fusion \
  > runs/logs/faster_rcnn_fusion.log 2>&1 &

# RT-DETR input fusion
nohup python3 scripts/stage2_input_fusion/train_rtdetr_rgb_ir.py \
  --epochs 150 --batch-size 8 --device 0 --workers 8 \
  --output-root checkpoints/input_fusion \
  > runs/logs/rtdetr_fusion.log 2>&1 &
```

Available scripts:
```
stage2_input_fusion/train_faster_rcnn_rgb_ir.py
stage2_input_fusion/train_fcos_rgb_ir.py
stage2_input_fusion/train_retinanet_rgb_ir.py
stage2_input_fusion/train_rtdetr_rgb_ir.py
stage2_input_fusion/train_yolov5xu_rgb_ir.py
stage2_input_fusion/train_def_detr_rgb_ir.py
```

Evaluate the same way:
```bash
python3 scripts/evaluate_vehicle.py --device 0 \
  --ckpt-dir checkpoints/input_fusion --models faster_rcnn rtdetr
```

---

## Stage 3 — Feature Fusion (Mid-level Fusion)

Dual-stream backbone: RGB and NIR processed separately through shared or
independent backbones, fused at the FPN neck before the detection head.
This is the architecture most likely to be the journal contribution.

```bash
# Torchvision models (Faster R-CNN, FCOS, RetinaNet)
nohup python3 scripts/stage3_feature_fusion/train_feature_fusion_torchvision.py \
  --model faster_rcnn --epochs 50 --batch 8 --device 0 \
  --rgb-ckpt checkpoints/separate/faster_rcnn_rgb_best.pt \
  --nir-ckpt checkpoints/separate/faster_rcnn_nir_best.pt \
  --output-root checkpoints/feature_fusion \
  > runs/logs/ff_faster_rcnn.log 2>&1 &

# RT-DETR feature fusion
nohup python3 scripts/stage3_feature_fusion/train_feature_fusion_rtdetr.py \
  --epochs 50 --batch 8 --device 0 \
  --rgb-ckpt checkpoints/separate/rtdetr_rgb_best.pt \
  --nir-ckpt checkpoints/separate/rtdetr_nir_best.pt \
  --output-root checkpoints/feature_fusion \
  > runs/logs/ff_rtdetr.log 2>&1 &

# Def-DETR feature fusion
nohup python3 scripts/stage3_feature_fusion/train_feature_fusion_defdetr.py \
  --epochs 50 --batch 8 --device 0 \
  --rgb-ckpt checkpoints/separate/def_detr_rgb_best.pt \
  --nir-ckpt checkpoints/separate/def_detr_nir_best.pt \
  --output-root checkpoints/feature_fusion \
  > runs/logs/ff_def_detr.log 2>&1 &
```

Feature fusion uses the Stage 1 single-modality checkpoints as backbone
initialization — do Stage 1 and Stage 2 first.

---

## Stage 4 — Late Fusion / Ensemble

Combines RGB-stream and NIR-stream predictions at the box level using
Weighted Box Fusion (WBF). No retraining required — uses Stage 1 checkpoints.

```bash
python3 scripts/stage4_ensemble/ensemble_late_fusion.py \
  --arch faster_rcnn --conf 0.25 --iou-thr 0.5 --device 0 \
  --save-dir results/ensemble_faster_rcnn

python3 scripts/stage4_ensemble/test_ensemble_fusion.py
```

---

## Results Structure

After all stages:

```
scripts/
├── checkpoints/
│   ├── separate/          # Stage 1: 12 single-modality checkpoints
│   ├── input_fusion/      # Stage 2: 4-channel early fusion
│   ├── feature_fusion/    # Stage 3: dual-stream mid fusion
│   └── ensemble/          # Stage 4: WBF ensemble outputs
└── results/
    ├── eval_results.csv   # Stage 1 per-model × per-condition table
    └── eval_results.json
```

---

## Comparison Table (fill after Stage 1 evaluation)

| Model | Modality | Overall | FOG | LOWLIGHT | RAIN | SNOW |
|-------|----------|---------|-----|----------|------|------|
| Faster R-CNN | RGB | — | — | — | — | — |
| Faster R-CNN | NIR | — | — | — | — | — |
| FCOS | RGB | — | — | — | — | — |
| FCOS | NIR | — | — | — | — | — |
| RetinaNet | RGB | — | — | — | — | — |
| RetinaNet | NIR | — | — | — | — | — |
| RT-DETR | RGB | — | — | — | — | — |
| RT-DETR | NIR | — | — | — | — | — |
| YOLOv5xu | RGB | — | — | — | — | — |
| YOLOv5xu | NIR | — | — | — | — | — |
| Def-DETR | RGB | — | — | — | — | — |
| Def-DETR | NIR | — | — | — | — | — |

---

## Key Notes

- **Training order:** Run Stage 1 fully before Stage 3 — feature fusion
  initializes from Stage 1 checkpoints.
- **NIR modality:** NIR images are 16-bit PNG (uint16). All scripts handle
  the normalization (÷65535) automatically. Do not pre-convert.
- **Def-DETR LR:** Never raise above `5e-6` for NIR modality — NaN divergence
  is confirmed above this value.
- **Checkpoint naming:** Each script saves `{model}_best.pt` to `--output-root`.
  When running RGB and NIR back-to-back, rename the checkpoint between runs:
  `mv checkpoints/separate/faster_rcnn_best.pt checkpoints/separate/faster_rcnn_rgb_best.pt`
- **evaluate_vehicle.py** expects files named exactly `{model}_{rgb,nir}_best.pt`
  in `checkpoints/separate/`.
