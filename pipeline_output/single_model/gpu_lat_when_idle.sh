#!/bin/bash
# Measure GPU latency of YOLO26-l (plus YOLO26-m and RT-DETR-L as same-session references) once the GPU is idle.
cd ~/Sourabh/vehicle
OUT=tests/gpu_latency_round2.txt
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 120; done
sleep 120
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || exec "$0"
~/miniconda3/envs/env/bin/python - > $OUT 2>&1 <<'PY'
import os, sys, torch, datetime
sys.path.insert(0, "scripts/scripts")
import single_model_eval as E
im = E.read_input(E.pa.load_samples()[0], "test", "rgb")
print("measured", datetime.datetime.now(), torch.cuda.get_device_name(0))
for tag, arch in (("yolo26m_rgb_seed42", "yolo26m"), ("yolo26l_rgb_seed42", "yolo26l"), ("yolo26l_joint_seed42", "yolo26l"), ("rtdetr-l_joint_seed42", "rtdetr-l")):
    m = E.load_model(E.RUNS / tag / "weights" / "best.pt", arch)
    g = E.time_predict(m, im, "0", 50, 300)
    print(tag, "GPU ms %.2f sd %.2f" % g, flush=True)
    del m; torch.cuda.empty_cache()
print("GPU LATENCY DONE")
PY
