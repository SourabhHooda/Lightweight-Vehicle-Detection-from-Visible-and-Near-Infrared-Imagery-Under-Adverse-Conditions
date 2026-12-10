# Checkpoints

Trained weights are not stored in git. They are attached to the repository's GitHub Release `v1.0`: 45 files, about 1.46 GB in total. Each file is named `<arch>_<input>_seed<seed>.pt`, is the checkpoint selected on the validation scenes (Ultralytics `best.pt`), and is listed with its SHA-256 checksum in [`SHA256SUMS`](SHA256SUMS).

```bash
python scripts/download_checkpoints.py --runs yolo26m_rgb_seed42   # one run
python scripts/download_checkpoints.py --all                       # every run
```

Each checkpoint lands in `work/runs/<run>/weights/best.pt`, next to its training log from `results/run_logs/<run>/`. Then `python scripts/evaluate.py` scores it without retraining.

The COCO-pretrained starting weights (`yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `rtdetr-l.pt`) are downloaded automatically by Ultralytics on first use.

The ACM checkpoints need the `rgbnir_det` package on the Python path (it registers the model class). The scripts in `scripts/` handle this.

## Runs

| Run | Size (MB) |
|---|---|
| `yolo26n_rgb_seed7` | 5 |
| `yolo26n_rgb_seed42` | 5 |
| `yolo26n_rgb_seed123` | 5 |
| `yolo26n_rgbn_seed7` | 5 |
| `yolo26n_rgbn_seed42` | 5 |
| `yolo26n_rgbn_seed123` | 5 |
| `yolo26n_joint_seed7` | 5 |
| `yolo26n_joint_seed42` | 5 |
| `yolo26n_joint_seed123` | 5 |
| `yolo26n-acm_rgbn_seed7` | 6 |
| `yolo26n-acm_rgbn_seed42` | 6 |
| `yolo26n-acm_rgbn_seed123` | 6 |
| `yolo26s_rgb_seed7` | 20 |
| `yolo26s_rgb_seed42` | 20 |
| `yolo26s_rgb_seed123` | 20 |
| `yolo26s_rgbn_seed7` | 20 |
| `yolo26s_rgbn_seed42` | 20 |
| `yolo26s_rgbn_seed123` | 20 |
| `yolo26s_joint_seed7` | 20 |
| `yolo26s_joint_seed42` | 20 |
| `yolo26s_joint_seed123` | 20 |
| `yolo26s-acm_rgbn_seed7` | 23 |
| `yolo26s-acm_rgbn_seed42` | 23 |
| `yolo26s-acm_rgbn_seed123` | 23 |
| `yolo26m_rgb_seed7` | 44 |
| `yolo26m_rgb_seed42` | 44 |
| `yolo26m_rgb_seed123` | 44 |
| `yolo26m_rgbn_seed7` | 44 |
| `yolo26m_rgbn_seed42` | 44 |
| `yolo26m_rgbn_seed123` | 44 |
| `yolo26m_joint_seed7` | 44 |
| `yolo26m_joint_seed42` | 44 |
| `yolo26m_joint_seed123` | 44 |
| `yolo26m-acm_rgbn_seed7` | 50 |
| `yolo26m-acm_rgbn_seed42` | 50 |
| `yolo26m-acm_rgbn_seed123` | 50 |
| `rtdetr-l_rgb_seed7` | 66 |
| `rtdetr-l_rgb_seed42` | 66 |
| `rtdetr-l_rgb_seed123` | 66 |
| `rtdetr-l_nir_seed7` | 66 |
| `rtdetr-l_nir_seed42` | 66 |
| `rtdetr-l_nir_seed123` | 66 |
| `rtdetr-l_rgbn_seed7` | 66 |
| `rtdetr-l_rgbn_seed42` | 66 |
| `rtdetr-l_rgbn_seed123` | 66 |
