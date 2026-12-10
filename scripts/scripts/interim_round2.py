#!/usr/bin/env python3
"""Interim CPU scoring of finished round-2 runs on this machine (separate files; final numbers come from eval_round2.sh)."""
import re, sys
from pathlib import Path
import torch
torch.set_num_threads(8)
sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[2]
NEW = re.compile(r"^(yolo26[nsm]_nir|rtdetr-l_joint|yolo26l_(rgb|joint))_seed\d+$")

import single_model_eval as E
E.OUT = ROOT / "tests" / "interim_round2_iddaw.json"
E.CACHE = ROOT / "pipeline_output" / "single_model" / "cache_interim"
_runs = E.runs
E.runs = lambda: [r for r in _runs() if NEW.match(r[0])]
E.main("cpu")

import rasmd_eval as R
R.OUT = ROOT / "tests" / "interim_round2_rasmd.json"
R.CACHE = ROOT / "pipeline_output" / "rasmd" / "cache_interim"
R.SETS = {"ours": R.SETS["ours"]}
_rr = R.runs
R.runs = lambda d: [r for r in _rr(d) if r[2] == "joint"]
R.main("cpu")

import eval_stage1_dual as D
D.OUT = ROOT / "tests" / "interim_round2_stage1dual"
D.main("cpu")
print("INTERIM DONE")
