#!/bin/bash
# Chained after the review queue: latency of the new IDD-AW models on the idle GPU, IDD-AW summaries, then the RASMD queue.
cd ~/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
L=pipeline_output/single_model/logs/after_review.log
until grep -q "ALL DONE" pipeline_output/single_model/logs/scheduler_review.log; do sleep 300; done
echo "$(date '+%F %T') review queue done; latency" >> $L
$PY scripts/scripts/single_model_eval.py 0 --latency >> $L 2>&1
$PY scripts/scripts/summarize_single_model.py >> $L 2>&1
$PY scripts/scripts/review_analysis.py >> $L 2>&1
echo "$(date '+%F %T') starting RASMD queue" >> $L
$PY scripts/scripts/scheduler.py pipeline_output/single_model/queue_rasmd.txt --after rasmd > pipeline_output/single_model/logs/scheduler_rasmd.log 2>&1
echo "$(date '+%F %T') RASMD ALL DONE" >> $L
