# Where each result in the paper comes from

Table and figure numbers follow the Springer (LNCS) version of the paper. The IEEE version has the same content, with Roman table numbers.

| Paper item | Released file | Command that regenerates it |
|---|---|---|
| Table 1: instances per class | `splits/scene_split_manifest.json` (`class_counts`) | `python scripts/prepare_split.py` |
| Fig. 1: ACM model | `rgbnir_det/acm_fusion.py` | drawn in LaTeX |
| Table 2: main results | `results/tables/main_results.md`, `results/single_model_results.json`, `results/late_fusion_results.json` | `python scripts/evaluate.py`, `evaluate_late_fusion.py`, `evaluate.py --latency`, `summarize.py` |
| Fig. 2: accuracy vs. compute | `figures/accuracy_vs_compute*.pdf` | `python scripts/make_figures.py` |
| Table 3: per-condition results | `results/tables/per_condition.md`, `per_condition_delta.md` | `python scripts/summarize.py` |
| Learned ACM weights γ (Section 5.3) | checkpoints `yolo26{n,s,m}-acm_rgbn_seed*.pt` | see the snippet below |
| Late fusion and the earlier protocol (Section 5.4) | `results/late_fusion_results.json`, `results/development_split/analysis_results.json` | `python scripts/evaluate_late_fusion.py` (the development-split analysis used the archived scripts) |
| Training curves of every run | `results/run_logs/<run>/results.csv` | written by `python scripts/train.py` |

Reading the learned ACM fusion weights:

```python
import torch, rgbnir_det  # rgbnir_det registers the ACM model class
ckpt = torch.load("work/runs/yolo26s-acm_rgbn_seed42/weights/best.pt", map_location="cpu", weights_only=False)
model = (ckpt.get("ema") or ckpt["model"]).float()
print([round(float(block.gamma), 3) for block in model.acm])   # one value each for P3, P4, P5
```

All numbers in the paper were reproduced from these scripts on released checkpoints. For example, seed 42 gives:

| Run | mAP50 |
|---|---|
| YOLO26-n RGB | 0.4887 |
| YOLO26-n ACM | 0.4867 |
| RT-DETR-L RGB | 0.5859 |
| RT-DETR-L NIR | 0.5477 |
| Late fusion | 0.5744 |

These match the released results exactly.
