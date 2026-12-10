#!/usr/bin/env bash
# Train RGB and NIR streams in parallel for each seed, seeds sequentially.
set -u
cd /home/saurabh/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
for seed in 42 7 123; do
  for mod in rgb nir; do
    if [ -f pipeline_output/leakfree/runs/seed${seed}_${mod}/weights/last.pt ] && \
       grep -q "^ *70," pipeline_output/leakfree/runs/seed${seed}_${mod}/results.csv 2>/dev/null; then
      echo "skip seed$seed $mod (done)"; continue; fi
    $PY scripts/scripts/train_leakfree_rtdetr.py --modality $mod --seed $seed \
      > pipeline_output/leakfree/logs/seed${seed}_${mod}.log 2>&1 &
  done
  wait
  echo "$(date '+%F %T') seed $seed finished"
done
echo "ALL DONE"
