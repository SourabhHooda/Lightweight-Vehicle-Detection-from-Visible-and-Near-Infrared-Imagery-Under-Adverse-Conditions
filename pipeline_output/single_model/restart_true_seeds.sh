#!/bin/bash
# Rerun every Ultralytics-trained model with true seeds (written 2026-10-06).
#
# Why: Ultralytics 8.4.95 seeds the training data loader with a constant
# (data/build.py: 6148914691236517205 + RANK), so --seed never changed data order or
# augmentation; it only changed the initial values of newly created weights. On RASMD
# (all five classes are COCO classes) YOLO26-s/-m RGB and SWIR trained bit-identically
# for every seed. The fix sets ultralytics.data.build.RANK = seed in the training scripts.
#
# Steps: stop the running queue -> archive old runs, caches and results (nothing deleted)
# -> patch the training scripts and the scheduler -> GPU smoke test of the fix ->
# launch the 114-run queue (IDD-AW core 39, late-fusion streams 6, RASMD 42, review 27),
# then all evaluations and latency (pipeline_output/single_model/after_trueseed.sh).
#
#   bash ~/Sourabh/vehicle/pipeline_output/single_model/restart_true_seeds.sh
set -euo pipefail
cd ~/Sourabh/vehicle
PY=~/miniconda3/envs/env/bin/python
A=pipeline_output/archive_fixed_dataorder_2026-10-06

echo "1/6 stopping the current queue and its training jobs"
pkill -f "^/bin/bash pipeline_output/single_model/(run_after_review|latency_after_rasmd)\.sh" || true
pkill -f "scripts/scripts/scheduler\.py" || true
sleep 2
pkill -f "scripts/scripts/(train_single_model|train_leakfree_rtdetr|rasmd_eval|single_model_eval)\.py" || true
sleep 30
pkill -9 -f "scripts/scripts/(train_single_model|train_leakfree_rtdetr)\.py" || true
sleep 5

echo "2/6 archiving old runs, prediction caches and results to $A"
mkdir -p $A/single_model $A/leakfree $A/rasmd $A/analysis_cache
for f in runs cache single_model_results.json summary.json summary.md review_analysis.json; do
  [ -e pipeline_output/single_model/$f ] && mv pipeline_output/single_model/$f $A/single_model/; done
for f in runs leakfree_results.json; do [ -e pipeline_output/leakfree/$f ] && mv pipeline_output/leakfree/$f $A/leakfree/; done
for f in runs runs_official cache rasmd_results.json; do [ -e pipeline_output/rasmd/$f ] && mv pipeline_output/rasmd/$f $A/rasmd/; done
mv pipeline_output/analysis/cache/lf_seed* $A/analysis_cache/ 2>/dev/null || true
mkdir -p pipeline_output/leakfree/logs

echo "3/6 patching the training scripts and the scheduler"
cp -p scripts/scripts/train_single_model.py scripts/scripts/train_leakfree_rtdetr.py scripts/scripts/scheduler.py scripts/backup_2026-10-05/ 2>/dev/null || true
$PY - <<'PY'
from pathlib import Path
P = Path("scripts/scripts")
SEED = '''    # Ultralytics seeds the data loader with a constant + RANK, so --seed alone does not change
    # data order or augmentation; make both follow the seed (single-GPU training, RANK unused otherwise)
    import ultralytics.data.build as _build
    _build.RANK = args.seed
'''
for f, anchor in [("train_single_model.py", "    runs, data = DATASETS[args.dataset]\n"),
                  ("train_leakfree_rtdetr.py", "    model = RTDETR(str(PRETRAINED))\n")]:
    t = (P / f).read_text()
    if "_build.RANK = args.seed" not in t:
        assert t.count(anchor) == 1, f
        (P / f).write_text(t.replace(anchor, SEED + anchor, 1))
t = (P / "scheduler.py").read_text()
if '"leakfree"' not in t:
    reps = [
        ('GPU_GB = {"yolo26n": 4, "yolo26s": 6, "yolo26m": 11, "rtdetr-l": 9}',
         'GPU_GB = {"yolo26n": 4, "yolo26s": 6, "yolo26m": 11, "rtdetr-l": 9, "rtdetr-lf": 9}'),
        ('"rasmd-official": ROOT / "pipeline_output" / "rasmd" / "runs_official"}',
         '"rasmd-official": ROOT / "pipeline_output" / "rasmd" / "runs_official",\n'
         '                "leakfree": ROOT / "pipeline_output" / "leakfree" / "runs"}  # late-fusion RT-DETR-L streams'),
        ('def name(job):\n    return f"{job[0]}_{job[1]}_seed{job[2]}"',
         'def name(job):\n    if dataset(job) == "leakfree":  # queue line: rtdetr-lf <rgb|nir> <seed> leakfree\n'
         '        return f"seed{job[2]}_{job[1]}"\n    return f"{job[0]}_{job[1]}_seed{job[2]}"'),
        ('            jobs.add(m.groups() + ((ds,) if ds != "iddaw" else ()))',
         '            jobs.add(m.groups() + ((ds,) if ds != "iddaw" else ()))\n'
         '        m = re.search(r"train_leakfree_rtdetr\\.py --modality (\\S+) --seed (\\d+)", line)\n'
         '        if m:\n            jobs.add(("rtdetr-lf", m.group(1), m.group(2), "leakfree"))'),
        ('            cmd = [PY, TRAIN, "--arch", job[0], "--input", job[1], "--seed", job[2], "--cache", "ram", "--workers", "4"]\n'
         '            if dataset(job) != "iddaw":\n                cmd += ["--dataset", dataset(job)]',
         '            cmd = [PY, TRAIN, "--arch", job[0], "--input", job[1], "--seed", job[2], "--cache", "ram", "--workers", "4"]\n'
         '            if dataset(job) == "leakfree":\n'
         '                cmd = [PY, "scripts/scripts/train_leakfree_rtdetr.py", "--modality", job[1], "--seed", job[2]]\n'
         '            elif dataset(job) != "iddaw":\n                cmd += ["--dataset", dataset(job)]'),
        ('"rasmd": [[PY, "scripts/scripts/rasmd_eval.py", "0"]]}',
         '"rasmd": [[PY, "scripts/scripts/rasmd_eval.py", "0"]],\n'
         '         "none": []}'),
        ('    ap.add_argument("--after", choices=list(AFTER), default="iddaw"',
         '    ap.add_argument("--after", choices=list(AFTER), default="iddaw"'),
    ]
    for a, b in reps:
        assert t.count(a) == 1, a[:60]
        t = t.replace(a, b, 1)
    (P / "scheduler.py").write_text(t)
print("patched")
PY
grep -n "_build.RANK = args.seed" scripts/scripts/train_single_model.py scripts/scripts/train_leakfree_rtdetr.py

echo "4/6 GPU smoke test: two seeds must now differ"
for s in 42 7; do
  $PY scripts/scripts/train_single_model.py --arch yolo26s --input rgb --dataset rasmd --seed $s --smoke --workers 2 > /tmp/trueseed_smoke_$s.log 2>&1
done
a=$(sed -n 2p pipeline_output/rasmd/runs/yolo26s_rgb_seed42_smoke/results.csv | cut -d, -f3-5)
b=$(sed -n 2p pipeline_output/rasmd/runs/yolo26s_rgb_seed7_smoke/results.csv | cut -d, -f3-5)
echo "  seed 42: $a"; echo "  seed 7 : $b"
rm -rf pipeline_output/rasmd/runs/*_smoke
[ "$a" != "$b" ] || { echo "SEEDS STILL IDENTICAL - not launching"; exit 1; }

echo "5/6 writing the 114-run queue"
Q=pipeline_output/single_model/queue_trueseed.txt; : > $Q
for seed in 42 7 123; do
  for s in m s n; do for j in "yolo26$s rgb" "yolo26$s rgbn" "yolo26$s-acm rgbn" "yolo26$s joint"; do echo "$j $seed" >> $Q; done; done
  echo "rtdetr-l rgbn $seed" >> $Q
  echo "rtdetr-lf rgb $seed leakfree" >> $Q; echo "rtdetr-lf nir $seed leakfree" >> $Q
  for s in m s n; do for j in "yolo26$s rgb" "yolo26$s swir" "yolo26$s rgbn" "yolo26$s-acm rgbn"; do echo "$j $seed rasmd" >> $Q; done; done
  echo "yolo26s rgb $seed rasmd-official" >> $Q; echo "yolo26s swir $seed rasmd-official" >> $Q
  for s in m s n; do for v in cft acmia acmlum; do echo "yolo26$s-$v rgbn $seed" >> $Q; done; done
done
wc -l $Q

echo "6/6 launching (training, then every evaluation and latency on the idle GPU)"
cat > pipeline_output/single_model/after_trueseed.sh <<'SH'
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
SH
chmod +x pipeline_output/single_model/after_trueseed.sh
setsid nohup pipeline_output/single_model/after_trueseed.sh > /dev/null 2>&1 < /dev/null &
sleep 90
tail -5 pipeline_output/single_model/logs/scheduler_trueseed.log
echo "Started. Progress: tail -f ~/Sourabh/vehicle/pipeline_output/single_model/logs/scheduler_trueseed.log"
