#!/usr/bin/env python3
"""Run a queue of trainings concurrently on one GPU, then (optionally) evaluate.

Each non-comment line of the queue file is "<arch> <input> <seed>" (see configs/experiments/).
Jobs start while fewer than --max-jobs are running and their estimated GPU memory fits
--budget-gb; finished runs are skipped, so the queue can be restarted at any time; a failed
run is retried once. Examples:

  python scripts/run_queue.py configs/experiments/all.txt --max-jobs 4 --budget-gb 30 --evaluate
  python scripts/run_queue.py configs/experiments/single_model.txt --max-jobs 1   # small GPU
"""

import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rgbnir_det import paths  # noqa: E402
from rgbnir_det.recipes import run_name  # noqa: E402

GPU_GB = {"yolo26n": 4, "yolo26s": 6, "yolo26m": 11, "rtdetr-l": 9}  # per job incl. headroom


def log(msg):
    print(f"{datetime.now():%F %T} {msg}", flush=True)


def gpu_gb(arch):
    return GPU_GB[arch.replace("-acm", "")] + (1 if arch.endswith("-acm") else 0)


def finished(job):
    d = paths.runs_dir() / run_name(*job)
    csv, args = d / "results.csv", d / "args.yaml"
    if not ((d / "weights" / "best.pt").exists() and csv.exists() and args.exists()):
        return False
    epochs = next((int(l.split(":")[1]) for l in args.read_text().splitlines() if l.startswith("epochs:")), 0)
    return len(csv.read_text().strip().splitlines()) - 1 >= epochs


def running():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return {m.groups() for m in re.finditer(r"train\.py .*?--arch (\S+) --input (\S+) --seed (\d+)", out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("queue")
    ap.add_argument("--max-jobs", type=int, default=2)
    ap.add_argument("--budget-gb", type=float, default=22)
    ap.add_argument("--cache", default="ram", choices=["ram", "none"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--evaluate", action="store_true", help="run evaluation and latency when the queue is done")
    args = ap.parse_args()
    paths.configure_from_args(args)
    queue = [tuple(l.split()) for l in Path(args.queue).read_text().splitlines() if l.strip() and not l.startswith("#")]
    log_dir = paths.work_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    common = ["--data-root", str(paths.data_root()), "--work-dir", str(paths.work_dir())]
    attempts = {}
    log(f"{len(queue)} jobs, up to {args.max_jobs} concurrent, {args.budget_gb} GB budget")
    while True:
        live = running()
        pending = [j for j in queue if not finished(j) and j not in live and attempts.get(j, 0) < 2]
        if not live and not pending:
            break
        used = sum(gpu_gb(a) for a, _, _ in live)
        for job in pending:
            if len(live) >= args.max_jobs:
                break
            if used + gpu_gb(job[0]) > args.budget_gb and live:
                continue
            attempts[job] = attempts.get(job, 0) + 1
            cmd = [sys.executable, str(REPO / "scripts" / "train.py"), "--arch", job[0], "--input", job[1], "--seed", job[2],
                   "--workers", str(args.workers)] + common + ([] if args.cache == "none" else ["--cache", args.cache])
            with open(log_dir / f"{run_name(*job)}.log", "a") as fh:
                subprocess.Popen(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            live.add(job)
            used += gpu_gb(job[0])
            log(f"started {run_name(*job)} (attempt {attempts[job]})")
        time.sleep(30)
    failed = [run_name(*j) for j in queue if not finished(j)]
    log(f"queue done; failed: {failed or 'none'}")
    if args.evaluate:
        for cmd in (["evaluate.py"], ["evaluate_late_fusion.py"], ["evaluate.py", "--latency"], ["summarize.py"]):
            log("running " + " ".join(cmd))
            subprocess.run([sys.executable, str(REPO / "scripts" / cmd[0]), *cmd[1:], *common], cwd=REPO)
    log("done")


if __name__ == "__main__":
    main()
