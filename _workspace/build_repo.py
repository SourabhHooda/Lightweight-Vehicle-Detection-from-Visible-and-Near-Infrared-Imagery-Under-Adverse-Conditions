#!/usr/bin/env python3
"""Build the GitHub-ready working copy in git/ by COPYING selected files.

Never moves, edits or deletes anything outside git/. Every destination is checked to lie
inside git/. Every copied file is hashed on both sides. Writes git/_workspace/copy_manifest.tsv.

Run from anywhere:  python3 git/_workspace/build_repo.py
"""
import fnmatch
import hashlib
import os
import shutil
from pathlib import Path

SRC = Path("/home/saurabh/Sourabh/vehicle (Copy)")
DST = SRC / "git"
MANIFEST = DST / "_workspace" / "copy_manifest.tsv"

MAX_LOG = 1_000_000  # run stdout logs above this are progress-bar noise; results.csv holds the per-epoch record
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git"}
SKIP_EXT = {".pyc", ".pt", ".pth", ".onnx", ".ckpt", ".safetensors", ".pkl"}

copied = []  # (src_rel, dst_rel, sha256)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def put(src_rel, dst_rel=None):
    src = SRC / src_rel
    dst = DST / (dst_rel or src_rel)
    assert str(dst.resolve()).startswith(str(DST.resolve()) + os.sep), dst  # never write outside git/
    if not src.is_file() or src.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    a, b = sha(src), sha(dst)
    assert a == b, f"copy mismatch {src_rel}"
    copied.append((src_rel, str(dst.relative_to(DST)), a))


def walk(rel_dir, exts=None, names=None, max_size=None, depth=None, dst_prefix=None, skip_names=()):
    """Copy files below rel_dir that match exts (lowercase, with dot) or names (fnmatch)."""
    base = SRC / rel_dir
    if not base.is_dir():
        return
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        r = Path(root).relative_to(SRC)
        if depth is not None and len(r.parts) - len(Path(rel_dir).parts) >= depth:
            dirs[:] = []
        for f in sorted(files):
            p = Path(root) / f
            ext = p.suffix.lower()
            if ext in SKIP_EXT or f in skip_names:
                continue
            if exts is not None and ext not in exts and not (names and any(fnmatch.fnmatch(f, n) for n in names)):
                continue
            if names is not None and exts is None and not any(fnmatch.fnmatch(f, n) for n in names):
                continue
            if max_size is not None and p.stat().st_size > max_size:
                continue
            rel = str((r / f))
            put(rel, (str(Path(dst_prefix) / Path(rel).relative_to(rel_dir)) if dst_prefix else None))


# ---- 1. original research code, same relative layout (scripts locate the project root by parents[2])
for f in ("scripts/README.md", "scripts/data.yaml", "scripts/data_yolo.yaml"):
    put(f)
walk("scripts/scripts", exts={".py"})
walk("scripts/backup_2026-10-05", exts={".py"})
walk("scripts/backup_2026-10-09", exts={".py"})
walk("scripts/runs")                                   # Stage 1 training logs (11, small)
walk("scripts/checkpoints", exts={".csv", ".yaml", ".json", ".log"})  # records only; no weights, no diagnostic images

# ---- 2. results and run records (no weights, no prediction caches, no diagnostic images)
for area in ("analysis", "leakfree", "miou", "rasmd", "single_model", "stage1_dual"):
    base = f"pipeline_output/{area}"
    walk(base, exts={".json", ".csv", ".md", ".txt", ".sh", ".yaml", ".log"}, depth=0, max_size=MAX_LOG)  # files directly in the folder
walk("pipeline_output/miou", exts={".csv", ".txt", ".log", ".json"})
for sub in ("single_model/logs", "leakfree/logs"):
    walk(f"pipeline_output/{sub}", exts={".log", ".txt"}, max_size=MAX_LOG)
for runs in ("single_model/runs", "rasmd/runs", "rasmd/runs_official", "leakfree/runs", "stage1_dual/runs"):
    walk(f"pipeline_output/{runs}", names=["results.csv", "args.yaml"])
walk("pipeline_output/archive_fixed_dataorder_2026-10-06", exts={".json", ".md"})  # superseded runs: summaries only

# ---- 3. re-evaluation records (folder is called tests/ in the project)
walk("tests")

# ---- 4. exploratory experiments (code + metrics; no weights)
walk("best_model_eval", exts={".py", ".csv", ".md", ".yaml", ".json"})
walk("best_model_eval", exts={".log"}, max_size=5_000_000)

# ---- 5. paper figure scripts and the three figures the submitted paper includes
for f in ("manuscript/bibgen.py", "manuscript/make_v7_figures.py", "manuscript/to_springer.py",
          "manuscript/figures/accuracy_vs_compute.pdf", "manuscript/figures/fig_cond_delta.pdf",
          "manuscript/figures/fig_qualitative.pdf"):
    put(f)

# ---- 6. the packaged release, as it is, under its ORIGINAL name: manuscript/make_v7_figures.py reads ROOT/"github"/"results"/"summary.json".
#         (archive/ is byte-identical to scripts/scripts and is left out)
for root, dirs, files in os.walk(SRC / "github"):
    dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (Path(root) == SRC / "github" and d == "archive"))
    for f in sorted(files):
        p = Path(root) / f
        if p.suffix.lower() in SKIP_EXT:
            continue
        rel = str(p.relative_to(SRC))
        put(rel)

# ---- 7. existing top-level metadata, unchanged
put("github/LICENSE", "LICENSE")
put("github/CITATION.cff", "CITATION.cff")

MANIFEST.parent.mkdir(parents=True, exist_ok=True)
with open(MANIFEST, "w") as f:
    f.write("source\tdestination\tsha256\n")
    for s, d, h in copied:
        f.write(f"{s}\t{d}\t{h}\n")
tot = sum((DST / d).stat().st_size for _, d, _ in copied)
print(f"copied {len(copied)} files, {tot / 1e6:.1f} MB; manifest: {MANIFEST}")
