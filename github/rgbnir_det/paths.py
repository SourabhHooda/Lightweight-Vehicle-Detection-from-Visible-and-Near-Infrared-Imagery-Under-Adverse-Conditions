"""Filesystem locations. Nothing is hard-coded to a machine.

Two roots, each settable by environment variable or by the --data-root /
--work-dir options that every script accepts:

  RGBNIR_DATA  dataset root (default: <repo>/data/iddaw_det), laid out as in data/README.md
  RGBNIR_WORK  everything the pipeline writes (default: <repo>/work)

Derived locations under the work directory:
  split/     scene-level train / val / test symlinks and Ultralytics dataset files
  runs/      one directory per training run (Ultralytics output)
  cache/     cached raw predictions used by the evaluation scripts
  results/   evaluation outputs (JSON, Markdown tables)
  figures/   generated figures
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_state = {
    "data": Path(os.environ.get("RGBNIR_DATA", REPO / "data" / "iddaw_det")),
    "work": Path(os.environ.get("RGBNIR_WORK", REPO / "work")),
}


def configure(data_root=None, work_dir=None):
    if data_root:
        _state["data"] = Path(data_root).expanduser().resolve()
    if work_dir:
        _state["work"] = Path(work_dir).expanduser().resolve()


def add_args(parser):
    parser.add_argument("--data-root", default=None, help="dataset root (default: $RGBNIR_DATA or <repo>/data/iddaw_det)")
    parser.add_argument("--work-dir", default=None, help="output root (default: $RGBNIR_WORK or <repo>/work)")


def configure_from_args(args):
    configure(getattr(args, "data_root", None), getattr(args, "work_dir", None))


def data_root():
    return _state["data"]


def work_dir():
    return _state["work"]


def split_dir():
    return work_dir() / "split"


def runs_dir():
    return work_dir() / "runs"


def cache_dir():
    return work_dir() / "cache"


def results_dir():
    return work_dir() / "results"


def figures_dir():
    return work_dir() / "figures"
