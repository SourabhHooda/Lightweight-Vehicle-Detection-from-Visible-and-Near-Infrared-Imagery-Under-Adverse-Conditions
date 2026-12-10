#!/usr/bin/env python3
"""
Build a leakage-free, scene-level train / val / test split for the RT-DETR pipeline.

  train : IDD-AW training scenes minus the held-out scenes below
  val   : whole training scenes held out per condition (~12% of each condition's
          training images) -- used for checkpoint selection and WBF tuning
  test  : the 475-image IDD-AW validation split (dataset/*/test), touched once

Scenes never cross splits. Images are symlinked into Ultralytics layout under
.cache/scene_split/{rgb,nir}/{train,val,test}/{images,labels}/<cond>/<scene>/,
and a manifest is written to pipeline_output/leakfree/split_manifest.json.
"""

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"
OUT = ROOT / ".cache" / "scene_split"
MANIFEST = ROOT / "pipeline_output" / "leakfree" / "split_manifest.json"
CONDITIONS = ["fog", "lowlight", "rain", "snow"]
NAMES = ["autorickshaw", "bicycle", "bus", "car", "caravan",
         "motorcycle", "trailer", "truck", "vehicle_fallback"]
VAL_FRACTION = 0.12
SEED = 0


def scene_images(split, cond, scene):
    return sorted((DATA / "rgb" / split / cond / "image" / scene).glob("*.png"))


def class_counts(split, cond, scenes):
    c = Counter()
    for s in scenes:
        for lbl in (DATA / "rgb" / split / cond / "labels" / s).glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c[int(float(line.split()[0]))] += 1
    return c


def choose_val_scenes(cond, rng):
    scenes = sorted(p.name for p in (DATA / "rgb" / "train" / cond / "image").iterdir() if p.is_dir())
    n_img = {s: len(scene_images("train", cond, s)) for s in scenes}
    total = sum(n_img.values())
    order = scenes[:]
    rng.shuffle(order)
    val, acc = [], 0
    for s in order:
        if acc >= VAL_FRACTION * total:
            break
        # never move the only trailer / few caravan instances out of training
        cc = class_counts("train", cond, [s])
        if cc[6] > 0 or cc[4] > 2 or acc + n_img[s] > 0.15 * total:
            continue
        val.append(s)
        acc += n_img[s]
    return sorted(val), [s for s in scenes if s not in val]


def link_split(split_name, src_split, cond, scenes):
    for mod in ("rgb", "nir"):
        for s in scenes:
            img_dir = OUT / mod / split_name / "images" / cond / s
            lbl_dir = OUT / mod / split_name / "labels" / cond / s
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for img in sorted((DATA / mod / src_split / cond / "image" / s).glob("*.png")):
                dst = img_dir / img.name
                if not dst.exists():
                    dst.symlink_to(img)
                lbl = DATA / "rgb" / src_split / cond / "labels" / s / (img.stem + ".txt")
                ldst = lbl_dir / lbl.name
                if lbl.exists() and not ldst.exists():
                    ldst.symlink_to(lbl)


def main():
    rng = random.Random(SEED)
    manifest = {"seed": SEED, "val_fraction": VAL_FRACTION, "conditions": {}}
    totals = {k: Counter() for k in ("train", "val", "test")}
    n_images = Counter()
    for cond in CONDITIONS:
        val, train = choose_val_scenes(cond, rng)
        test = sorted(p.name for p in (DATA / "rgb" / "test" / cond / "image").iterdir() if p.is_dir())
        assert not (set(val) & set(train)) and not (set(test) & set(train + val))
        link_split("train", "train", cond, train)
        link_split("val", "train", cond, val)
        link_split("test", "test", cond, test)
        info = {}
        for name, src, sc in (("train", "train", train), ("val", "train", val), ("test", "test", test)):
            n = sum(len(scene_images(src, cond, s)) for s in sc)
            n_images[name] += n
            totals[name].update(class_counts(src, cond, sc))
            info[name] = {"scenes": sc, "n_images": n}
        manifest["conditions"][cond] = info
        print(f"{cond:9s} " + "  ".join(f"{k}={v['n_images']} imgs/{len(v['scenes'])} scenes" for k, v in info.items()))
    manifest["n_images"] = dict(n_images)
    manifest["class_counts"] = {k: {NAMES[c]: v[c] for c in range(9)} for k, v in totals.items()}
    for mod in ("rgb", "nir"):
        (OUT / mod / "dataset.yaml").write_text(
            f"path: {OUT / mod}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 9\nnames:\n"
            + "".join(f"  - {n}\n" for n in NAMES))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print("images:", dict(n_images))
    for k, v in manifest["class_counts"].items():
        print(f"{k:5s}", v)


if __name__ == "__main__":
    main()
