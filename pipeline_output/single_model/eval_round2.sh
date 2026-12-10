#!/bin/bash
# Evaluation of the round-2 runs (selection checks + Stage 1 feature fusion), started by the cluster coordinator.
cd ~/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
L=pipeline_output/single_model/logs/after_round2.log
echo "$(date "+%F %T") round 2: all runs here; evaluating" >> $L
$PY scripts/scripts/single_model_eval.py cuda:0 >> $L 2>&1 || $PY scripts/scripts/single_model_eval.py 0 >> $L 2>&1
$PY scripts/scripts/rasmd_eval.py 0 >> $L 2>&1
$PY scripts/scripts/eval_stage1_dual.py cuda:0 >> $L 2>&1
echo "$(date "+%F %T") latency of new model types (GPU may be shared: check before use)" >> $L
$PY scripts/scripts/single_model_eval.py 0 --latency >> $L 2>&1
$PY scripts/scripts/summarize_single_model.py >> $L 2>&1
$PY scripts/scripts/rasmd_eval.py --summary >> $L 2>&1
echo "$(date "+%F %T") ROUND2 ALL DONE" >> $L
