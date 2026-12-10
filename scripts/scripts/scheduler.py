#!/usr/bin/env python3
"""
Keep the GPU full: run single-model trainings concurrently until the queue is done.

A job is launched when fewer than --max-jobs are running and its estimated GPU
memory fits the budget; jobs already running (e.g. started by an earlier
runner) are detected from the process table and counted. A job is finished
when its results.csv reaches epoch 70 and best.pt exists; a failed job is
retried once. When the queue is empty, the evaluation commands run in order.

  python scheduler.py pipeline_output/single_model/queue_all.txt
"""

import argparse
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "pipeline_output" / "single_model" / "runs"
DATASET_RUNS = {"iddaw": RUNS, "rasmd": ROOT / "pipeline_output" / "rasmd" / "runs",
                "rasmd-official": ROOT / "pipeline_output" / "rasmd" / "runs_official",
                "leakfree": ROOT / "pipeline_output" / "leakfree" / "runs"}  # late-fusion RT-DETR-L streams
LOGS = ROOT / "pipeline_output" / "single_model" / "logs"
PY = "/home/saurabh/miniconda3/envs/env/bin/python"
TRAIN = "scripts/scripts/train_single_model.py"
GPU_GB = {"yolo26n": 4, "yolo26s": 6, "yolo26m": 11, "yolo26l": 13, "rtdetr-l": 9, "rtdetr-lf": 9}  # per job, with headroom
AFTER = {"iddaw": [[PY, "scripts/scripts/single_model_eval.py", "0"]],  # latency is run separately, on an idle machine
         "rasmd": [[PY, "scripts/scripts/rasmd_eval.py", "0"]],
         "none": []}


def log(msg):
    print(f"{datetime.now():%F %T} {msg}", flush=True)


def dataset(job):
    return job[3] if len(job) > 3 else "iddaw"


def name(job):
    if dataset(job) == "leakfree":  # queue line: rtdetr-lf <rgb|nir> <seed> leakfree
        return f"seed{job[2]}_{job[1]}"
    return f"{job[0]}_{job[1]}_seed{job[2]}"


def gpu_gb(arch):
    base, _, fusion = arch.partition("-") if arch.startswith("yolo26") else (arch, "", "")
    return GPU_GB[base] + (1 if fusion else 0)


def finished(job):
    d = DATASET_RUNS[dataset(job)] / name(job)
    csv = d / "results.csv"
    if not (d / "weights" / "best.pt").exists() or not csv.exists():
        return False
    return csv.read_text().strip().splitlines()[-1].lstrip().startswith("70,")


def running():
    """Names of training jobs currently alive (dataloader workers share the cmdline)."""
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    jobs = set()
    for line in out.splitlines():
        m = re.search(r"train_single_model\.py --arch (\S+) --input (\S+) --seed (\d+)", line)
        if m and "--smoke" not in line:
            ds = re.search(r"--dataset (\S+)", line)
            ds = ds.group(1) if ds else "iddaw"
            jobs.add(m.groups() + ((ds,) if ds != "iddaw" else ()))
        m = re.search(r"train_leakfree_rtdetr\.py --modality (\S+) --seed (\d+)", line)
        if m:
            jobs.add(("rtdetr-lf", m.group(1), m.group(2), "leakfree"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--budget-gb", type=float, default=30)
    ap.add_argument("--after", choices=list(AFTER), default="iddaw", help="evaluation to run when the queue is done")
    args = ap.parse_args()
    queue = [tuple(l.split()) for l in Path(args.queue).read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    attempts = {}
    LOGS.mkdir(parents=True, exist_ok=True)
    log(f"queue of {len(queue)} jobs, max {args.max_jobs} concurrent, {args.budget_gb} GB budget")
    while True:
        live = running()
        pending = [j for j in queue if not finished(j) and j not in live and attempts.get(j, 0) < 2]
        if not live and not pending:
            break
        used = sum(gpu_gb(j[0]) for j in live)
        for job in pending:
            if len(live) >= args.max_jobs:
                break
            if used + gpu_gb(job[0]) > args.budget_gb:
                continue
            attempts[job] = attempts.get(job, 0) + 1
            cmd = [PY, TRAIN, "--arch", job[0], "--input", job[1], "--seed", job[2], "--cache", "ram", "--workers", "4"]
            if dataset(job) == "leakfree":
                cmd = [PY, "scripts/scripts/train_leakfree_rtdetr.py", "--modality", job[1], "--seed", job[2]]
            elif dataset(job) != "iddaw":
                cmd += ["--dataset", dataset(job)]
            with open(LOGS / f"{name(job)}{'' if dataset(job) == 'iddaw' else '_' + dataset(job)}.log", "a") as fh:
                subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            live.add(job)
            used += gpu_gb(job[0])
            log(f"launched {name(job)} [{dataset(job)}] (attempt {attempts[job]}); running {len(live)}, ~{used:.0f} GB")
        time.sleep(60)
    failed = [name(j) for j in queue if not finished(j)]
    log(f"training queue done; failed: {failed or 'none'}")
    for cmd in AFTER[args.after]:
        log("running " + " ".join(cmd[1:]))
        subprocess.run(cmd, cwd=ROOT)
    log("ALL DONE")


if __name__ == "__main__":
    main()
