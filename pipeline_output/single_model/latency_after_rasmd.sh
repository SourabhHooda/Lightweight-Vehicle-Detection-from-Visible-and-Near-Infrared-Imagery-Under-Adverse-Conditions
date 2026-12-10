#!/bin/bash
# Latency of the review models needs an idle GPU: run it after the RASMD queue.
cd ~/Sourabh/vehicle
until grep -q "RASMD ALL DONE" pipeline_output/single_model/logs/after_review.log; do sleep 300; done
~/miniconda3/envs/env/bin/python scripts/scripts/single_model_eval.py 0 --latency > pipeline_output/single_model/logs/latency_review.log 2>&1
~/miniconda3/envs/env/bin/python scripts/scripts/summarize_single_model.py >> pipeline_output/single_model/logs/latency_review.log 2>&1
echo "$(date +%F\ %T) LATENCY DONE" >> pipeline_output/single_model/logs/latency_review.log
