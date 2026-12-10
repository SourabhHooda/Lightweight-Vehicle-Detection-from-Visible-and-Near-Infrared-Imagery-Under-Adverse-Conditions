#!/usr/bin/env python3
"""Step 1: build the scene-level train / val / test split used in the paper.

Reads splits/scene_split_manifest.json (the exact scenes used in the paper) and
creates symlinks under <work>/split/{rgb,nir}/{train,val,test}/{images,labels}/...
plus Ultralytics dataset files:

  <work>/split/rgb/dataset.yaml     RGB frames
  <work>/split/nir/dataset.yaml     NIR frames
  <work>/split/rgbn/dataset.yaml    4-channel R,G,B,NIR images (built by build_rgbn_images.py)
  <work>/split/joint.yaml           RGB and NIR frames pooled (one 3-channel model for both)

  train/val = scenes of the annotated IDD-AW training pairs (validation = 26 held-out scenes)
  test      = the 475 annotated IDD-AW validation pairs, used once for the final evaluation

Use --regenerate to draw a new scene split with the paper's procedure instead of the manifest.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnir_det import paths  # noqa: E402
from rgbnir_det.constants import CONDITIONS, NAMES  # noqa: E402

MANIFEST = paths.REPO / "splits" / "scene_split_manifest.json"
SOURCE = {"train": "train", "val": "train", "test": "test"}  # dataset folder each split is drawn from


def scene_dir(mod, src, cond, scene):
    return paths.data_root() / mod / src / cond / "image" / scene


def label_dir(src, cond, scene):
    return paths.data_root() / "rgb" / src / cond / "labels" / scene


def scenes_in(src, cond):
    d = paths.data_root() / "rgb" / src / cond / "image"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def regenerate(val_fraction=0.12, seed=0):
    """The paper's procedure: hold out whole training scenes per condition (random order, seed 0)
    until ~12% of that condition's images are held out, never exceeding 15%, and never moving a
    scene with the single trailer or more than two caravans out of training."""
    rng = random.Random(seed)
    manifest = {"seed": seed, "val_fraction": val_fraction, "conditions": {}}
    for cond in CONDITIONS:
        scenes = scenes_in("train", cond)
        n = {s: len(list(scene_dir("rgb", "train", cond, s).glob("*.png"))) for s in scenes}
        total, acc, val = sum(n.values()), 0, []
        order = scenes[:]
        rng.shuffle(order)
        for s in order:
            if acc >= val_fraction * total:
                break
            cc = Counter(int(float(l.split()[0])) for f in label_dir("train", cond, s).glob("*.txt")
                         for l in f.read_text().splitlines() if l.strip())
            if cc[6] > 0 or cc[4] > 2 or acc + n[s] > 0.15 * total:
                continue
            val.append(s)
            acc += n[s]
        manifest["conditions"][cond] = {"train": {"scenes": [s for s in scenes if s not in val]},
                                        "val": {"scenes": sorted(val)}, "test": {"scenes": scenes_in("test", cond)}}
    return manifest


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    dst.symlink_to(src.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths.add_args(ap)
    ap.add_argument("--regenerate", action="store_true", help="draw a new split instead of using the manifest")
    args = ap.parse_args()
    paths.configure_from_args(args)
    if not (paths.data_root() / "rgb").exists():
        sys.exit(f"dataset not found at {paths.data_root()} (see data/README.md, or pass --data-root)")
    manifest = regenerate() if args.regenerate else json.loads(MANIFEST.read_text())
    out = paths.split_dir()
    counts = Counter()
    missing = 0
    for cond, splits in manifest["conditions"].items():
        for split, info in splits.items():
            src = SOURCE[split]
            for scene in info["scenes"]:
                for img in sorted(scene_dir("rgb", src, cond, scene).glob("*.png")):
                    nir = scene_dir("nir", src, cond, scene) / img.name
                    lbl = label_dir(src, cond, scene) / (img.stem + ".txt")
                    if not nir.exists():
                        missing += 1
                        continue
                    rel = Path(cond) / scene / img.name
                    link(img, out / "rgb" / split / "images" / rel)
                    link(nir, out / "nir" / split / "images" / rel)
                    if lbl.exists():  # an image without a label file is a background image
                        for mod in ("rgb", "nir", "rgbn"):
                            link(lbl, out / mod / split / "labels" / rel.with_suffix(".txt"))
                    counts[split] += 1
    names = "".join(f"  - {n}\n" for n in NAMES)
    for mod, extra in (("rgb", ""), ("nir", ""), ("rgbn", "channels: 4\n")):
        (out / mod).mkdir(parents=True, exist_ok=True)
        (out / mod / "dataset.yaml").write_text(
            f"path: {out / mod}\ntrain: train/images\nval: val/images\ntest: test/images\n{extra}nc: 9\nnames:\n{names}")
    (out / "joint.yaml").write_text(
        f"path: {out}\ntrain: [rgb/train/images, nir/train/images]\nval: [rgb/val/images, nir/val/images]\nnc: 9\nnames:\n{names}")
    if args.regenerate:
        (out / "scene_split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"split written to {out}: {dict(counts)} images ({missing} skipped for a missing NIR frame)")
    expected = manifest.get("n_images")
    if expected and not args.regenerate and dict(counts) != expected:
        print(f"WARNING: expected {expected} images from the manifest; check the dataset layout (data/README.md)")


if __name__ == "__main__":
    main()
