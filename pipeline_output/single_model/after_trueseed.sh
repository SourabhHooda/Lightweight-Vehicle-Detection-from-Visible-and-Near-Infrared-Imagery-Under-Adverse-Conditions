#!/bin/bash
cd ~/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
L=pipeline_output/single_model/logs/after_trueseed.log
$PY scripts/scripts/scheduler.py pipeline_output/single_model/queue_trueseed.txt --after none > pipeline_output/single_model/logs/scheduler_trueseed.log 2>&1
echo "$(date '+%F %T') training done; evaluating" >> $L
$PY scripts/scripts/single_model_eval.py 0 >> $L 2>&1
$PY scripts/scripts/leakfree_eval.py 0 >> $L 2>&1
$PY scripts/scripts/rasmd_eval.py 0 >> $L 2>&1
$PY scripts/scripts/review_analysis.py >> $L 2>&1
echo "$(date '+%F %T') latency (idle GPU)" >> $L
$PY scripts/scripts/single_model_eval.py 0 --latency >> $L 2>&1
$PY scripts/scripts/summarize_single_model.py >> $L 2>&1
$PY scripts/scripts/rasmd_eval.py --summary >> $L 2>&1
echo "$(date '+%F %T') TRUESEED ALL DONE" >> $L
