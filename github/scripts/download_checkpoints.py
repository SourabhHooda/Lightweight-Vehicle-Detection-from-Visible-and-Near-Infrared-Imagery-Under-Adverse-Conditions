#!/usr/bin/env python3
"""Download released checkpoints into <work>/runs so evaluate.py can use them directly.

Each checkpoint goes to <work>/runs/<run>/weights/best.pt, and the run's training log
(results/run_logs/<run>/results.csv and args.yaml) is copied next to it. Checksums are
verified against checkpoints/SHA256SUMS when it lists the file.

  python scripts/download_checkpoints.py --runs yolo26m_rgb_seed42 yolo26s-acm_rgbn_seed42
  python scripts/download_checkpoints.py --all            # all 45 runs (~1.4 GB)
  python scripts/download_checkpoints.py --labels         # the nine-class annotations (see data/README.md)
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402
from rgbnir_det.release import LABELS_ASSET, asset_url  # noqa: E402

LOGS = paths.REPO / "results" / "run_logs"
SUMS = paths.REPO / "checkpoints" / "SHA256SUMS"


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = asset_url(name)
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh)
    sums = dict(reversed(l.split()) for l in SUMS.read_text().splitlines() if l.strip()) if SUMS.exists() else {}
    if name in sums and sha256(dest) != sums[name]:
        dest.unlink()
        sys.exit(f"checksum mismatch for {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--runs", nargs="*", default=[], help="run names, e.g. yolo26m_rgb_seed42")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--labels", action="store_true", help="download the annotation archive into the data root")
    args = ap.parse_args()
    paths.configure_from_args(args)
    runs = sorted(d.name for d in LOGS.iterdir()) if args.all else args.runs
    for run in runs:
        if not (LOGS / run).exists():
            sys.exit(f"unknown run {run}; available: {', '.join(sorted(d.name for d in LOGS.iterdir()))}")
        d = paths.runs_dir() / run
        fetch(f"{run}.pt", d / "weights" / "best.pt")
        for f in ("results.csv", "args.yaml"):
            shutil.copy2(LOGS / run / f, d / f)
    if args.labels:
        dest = paths.data_root() / LABELS_ASSET
        fetch(LABELS_ASSET, dest)
        shutil.unpack_archive(dest, paths.data_root())
        print(f"labels unpacked into {paths.data_root()}")
    if not runs and not args.labels:
        ap.print_help()


if __name__ == "__main__":
    main()
