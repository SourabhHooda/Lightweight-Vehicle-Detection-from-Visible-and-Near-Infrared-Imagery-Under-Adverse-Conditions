#!/usr/bin/env python3
"""
Leakage-free split of RASMD detection V2 (RGB + SWIR, 4,718 aligned pairs).

The official V2 test set is every 5th frame of the same drives as the training set,
so each test frame has near-identical training neighbours. Here:
  1. frames are cut into continuous stretches (frame-number gap > 20, image-size
     change, or consecutive normalised correlation < 0.2 at 64x40);
  2. stretches that share a near-duplicate frame (correlation > 0.95) are merged
     into one group;
  3. every stretch gets a weather label from inspection of its frames
     (rain: stretches 89-96, snow: 97-104, clear: the rest);
  4. whole groups go to train / val / test, aiming at 68 / 12 / 20 % of the frames
     within each condition (seeded greedy assignment).
Only the five vehicle classes are kept (person dropped), as in the IDD-AW study.

Writes .cache/rasmd/{rgb,swir,rgbs}/{train,val,test}/{images,labels} (rgb/swir as
symlinks, rgbs as 4-channel R,G,B,SWIR PNG), dataset.yaml for each, and
pipeline_output/rasmd/split_manifest.json.
"""

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path.home() / "Sourabh" / "rasmd" / "RASMD_detection_V2" / "split_data"
OUT = ROOT / ".cache" / "rasmd"
MAN = ROOT / "pipeline_output" / "rasmd" / "split_manifest.json"
CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
RAIN, SNOW = range(89, 97), range(97, 105)
TARGET = {"train": 0.68, "val": 0.12, "test": 0.20}
SEED = 0


def frames():
    out = {}
    for sp in ("train", "test"):
        j = json.loads((SRC / sp / "RGB_annotations_coco.json").read_text())
        cats = {c["id"]: c["name"] for c in j["categories"]}
        anns = {}
        for a in j["annotations"]:
            anns.setdefault(a["image_id"], []).append((cats[a["category_id"]], a["bbox"]))
        for im in j["images"]:
            k = int(im["file_name"].split("_")[1].split(".")[0])
            out[k] = dict(official=sp, rgb=SRC / sp / "RGB" / im["file_name"],
                          swir=SRC / sp / "SWIR" / im["file_name"].replace("rgb", "swir"),
                          w=im["width"], h=im["height"], boxes=anns.get(im["id"], []))
    return out


def feat(p):
    from PIL import Image  # PIL's default resize: the features the weather labels were inspected with
    a = np.asarray(Image.open(p).convert("L").resize((64, 40)), dtype=np.float32)
    return ((a - a.mean()) / (a.std() + 1e-6)).ravel()


def main():
    fr = frames()
    ids = sorted(fr)
    F = np.stack([feat(fr[k]["rgb"]) for k in ids])
    cons = (F[:-1] * F[1:]).mean(1)
    cuts = [0] + [i + 1 for i in range(len(ids) - 1)
                  if ids[i + 1] - ids[i] > 20 or (fr[ids[i]]["w"], fr[ids[i]]["h"]) != (fr[ids[i + 1]]["w"], fr[ids[i + 1]]["h"])
                  or cons[i] < 0.2] + [len(ids)]
    stretch = np.zeros(len(ids), int)
    for s in range(len(cuts) - 1):
        stretch[cuts[s]:cuts[s + 1]] = s
    ns = stretch.max() + 1
    assert ns == 105, f"expected the 105 stretches inspected for weather, got {ns}"
    cond = ["rain" if s in RAIN else "snow" if s in SNOW else "clear" for s in range(ns)]

    # merge stretches that share a near-duplicate frame (union-find)
    parent = list(range(ns))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    C = (F @ F.T) / F.shape[1]
    ii, jj = np.where(np.triu(C > 0.95, 1))
    for a, b in zip(ii, jj):
        sa, sb = stretch[a], stretch[b]
        if sa != sb and cond[sa] == cond[sb]:
            parent[find(sa)] = find(sb)
    groups = {}
    for s in range(ns):
        groups.setdefault(find(s), []).append(s)
    gsize = {g: int(sum((stretch == s).sum() for s in m)) for g, m in groups.items()}

    # seeded greedy assignment per condition: largest groups first, to the split furthest below target
    rng = random.Random(SEED)
    split_of = {}
    for c in ("clear", "rain", "snow"):
        gs = [g for g in groups if cond[groups[g][0]] == c]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -gsize[g])
        total = sum(gsize[g] for g in gs)
        have = {k: 0 for k in TARGET}
        for g in gs:
            k = max(TARGET, key=lambda k: TARGET[k] * total - have[k])
            split_of[g] = k
            have[k] += gsize[g]
    fsplit = {ids[i]: split_of[find(stretch[i])] for i in range(len(ids))}

    # leakage check: nearest training frame of every test frame
    tr = np.array([fsplit[k] == "train" for k in ids])
    te = np.array([fsplit[k] == "test" for k in ids])
    near_new = C[te][:, tr].max(1)
    otr = np.array([fr[k]["official"] == "train" for k in ids])
    near_off = C[~otr][:, otr].max(1)

    for mod in ("rgb", "swir", "rgbs"):
        for sp in TARGET:
            (OUT / mod / sp / "images").mkdir(parents=True, exist_ok=True)
            (OUT / mod / sp / "labels").mkdir(parents=True, exist_ok=True)
        (OUT / mod / "dataset.yaml").write_text(
            f"path: {OUT / mod}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            + (f"channels: 4\n" if mod == "rgbs" else "")
            + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    counts = {sp: {c: 0 for c in CLASSES} for sp in TARGET}
    for i, k in enumerate(ids):
        f, sp = fr[k], fsplit[k]
        lines = []
        for name, (x, y, w, h) in f["boxes"]:
            if name in CLASSES:
                lines.append(f"{CLASSES.index(name)} {(x + w / 2) / f['w']:.6f} {(y + h / 2) / f['h']:.6f} {w / f['w']:.6f} {h / f['h']:.6f}")
                counts[sp][name] += 1
        stem = f"{cond[stretch[i]]}_{k:06d}"
        for mod in ("rgb", "swir", "rgbs"):
            (OUT / mod / sp / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        for mod in ("rgb", "swir"):
            dst = OUT / mod / sp / "images" / f"{stem}.jpg"
            if not dst.exists():
                os.symlink(f[mod], dst)
        dst = OUT / "rgbs" / sp / "images" / f"{stem}.png"
        if not dst.exists():
            bgr = cv2.imread(str(f["rgb"]), cv2.IMREAD_COLOR)
            sw = cv2.imread(str(f["swir"]), cv2.IMREAD_GRAYSCALE)
            assert bgr.shape[:2] == sw.shape[:2], k
            cv2.imwrite(str(dst), np.dstack([bgr[..., 2], bgr[..., 1], bgr[..., 0], sw]))  # R, G, B, SWIR

    summary = {sp: {c: int(sum(1 for i, k in enumerate(ids) if fsplit[k] == sp and cond[stretch[i]] == c))
                    for c in ("clear", "rain", "snow")} for sp in TARGET}
    MAN.parent.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps({
        "source": str(SRC), "classes": CLASSES, "seed": SEED, "target": TARGET,
        "n_stretches": int(ns), "n_groups": len(groups),
        "images": summary, "instances": counts,
        "leakage_check": {
            "official_split_test_to_train_max_corr_pct50_90": np.percentile(near_off, [50, 90]).round(3).tolist(),
            "official_split_test_frames_corr_gt_0.95": int((near_off > 0.95).sum()), "official_test_n": int((~otr).sum()),
            "new_split_test_to_train_max_corr_pct50_90": np.percentile(near_new, [50, 90]).round(3).tolist(),
            "new_split_test_frames_corr_gt_0.95": int((near_new > 0.95).sum()), "new_test_n": int(te.sum())},
        "frames": {str(k): {"split": fsplit[k], "stretch": int(stretch[i]), "condition": cond[stretch[i]],
                            "group": int(find(stretch[i])), "official": fr[k]["official"]} for i, k in enumerate(ids)},
    }, indent=1))
    m = json.loads(MAN.read_text())
    print(json.dumps({k: m[k] for k in ("n_stretches", "n_groups", "images", "instances", "leakage_check")}, indent=1))




def official():
    """RASMD's own V2 split (test = every 5th frame of the training drives), vehicle classes only.
    It has no validation set, so the test set doubles as val, as in the original protocol.
    Used only to show how the leaky split changes the comparison.

      python build_rasmd_split.py --official"""
    out = ROOT / ".cache" / "rasmd_official"
    fr = frames()
    for mod in ("rgb", "swir"):
        for sp in ("train", "test"):
            (out / mod / sp / "images").mkdir(parents=True, exist_ok=True)
            (out / mod / sp / "labels").mkdir(parents=True, exist_ok=True)
        (out / mod / "dataset.yaml").write_text(
            f"path: {out / mod}\ntrain: train/images\nval: test/images\ntest: test/images\n"
            + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    for k, f in fr.items():
        lines = [f"{CLASSES.index(n)} {(x + w / 2) / f['w']:.6f} {(y + h / 2) / f['h']:.6f} {w / f['w']:.6f} {h / f['h']:.6f}"
                 for n, (x, y, w, h) in f["boxes"] if n in CLASSES]
        for mod in ("rgb", "swir"):
            d = out / mod / f["official"]
            (d / "labels" / f"{k:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            if not (d / "images" / f"{k:06d}.jpg").exists():
                os.symlink(f[mod], d / "images" / f"{k:06d}.jpg")
    print({sp: len(list((out / "rgb" / sp / "images").iterdir())) for sp in ("train", "test")})


if __name__ == "__main__":
    import sys
    official() if "--official" in sys.argv else main()
