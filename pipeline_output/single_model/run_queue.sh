#!/usr/bin/env bash
# Run single-model candidates two at a time. Each line of the queue file: "<arch> <input> <seed>".
set -u
cd /home/saurabh/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
Q=${1:-pipeline_output/single_model/queue_seed42.txt}
run() {
  local name="$1_$2_seed$3"
  if [ -f pipeline_output/single_model/runs/$name/weights/best.pt ] && grep -q "^ *70," pipeline_output/single_model/runs/$name/results.csv 2>/dev/null; then
    echo "skip $name"; return; fi
  $PY scripts/scripts/train_single_model.py --arch $1 --input $2 --seed $3 > pipeline_output/single_model/logs/$name.log 2>&1
  echo "$(date '+%F %T') done $name (exit $?)"
}
mapfile -t JOBS < <(grep -v '^#' "$Q" | grep -v '^\s*$')
for ((i=0; i<${#JOBS[@]}; i+=2)); do
  run ${JOBS[i]} &
  [ $((i+1)) -lt ${#JOBS[@]} ] && run ${JOBS[i+1]} &
  wait
done
echo "QUEUE DONE $Q"
