# Datasets

The repository contains **no images**. Both datasets are used under their owners' terms and stay outside
the repository (`/dataset/` and `/.cache/` are git-ignored). Every number on this page was recomputed from
the project's files on 2026-10-22 unless marked otherwise.

## 1. IDD-AW with our vehicle boxes (main dataset)

**Source.** IDD-AW (Shaik et al., WACV 2024; paper reference [8]) is an extension of the Indian Driving
Dataset. Project page: <https://iddaw.github.io/> (checked 2026-10-22; it links to the download page
<https://idd.insaan.iiit.ac.in/dataset/download/>). IDD-AW is released with segmentation labels only; the
vehicle bounding boxes are ours.

**Licence / terms.** The IDD-AW project page states no licence for the data (its Creative Commons notice covers the
web page template only). The existing note in `github/data/README.md` says access needs registration and
acceptance of IDD-AW's terms; that could not be confirmed from the public page. **Open item:** read the terms
on the download page before redistributing the boxes (see `PUBLICATION_CHECKLIST.md`).

**What we added.** Nine-class axis-aligned boxes on 3,355 IDD-AW training pairs and all 475 IDD-AW validation
pairs. Boxes are drawn on the RGB frame and are used unchanged on the pixel-aligned NIR frame. IDD-AW's own
test split (1,095 pairs) has no public labels and is not used. The annotation protocol (tool, annotators,
guidelines, quality control) is **not documented anywhere in the project**; the paper does not describe it either.
The 75 of 3,430 training images that were not annotated are not explained in the project files.

**Layout expected by the scripts** (`dataset/` at the repository root, a symlink is fine):

```
dataset/
├── rgb/{train,test}/{fog,lowlight,rain,snow}/image/<scene>/<frame>.png
├── rgb/{train,test}/{fog,lowlight,rain,snow}/labels/<scene>/<frame>.txt
├── nir/{train,test}/{fog,lowlight,rain,snow}/image/<scene>/<frame>.png      same names as RGB
└── nir/{train,test}/{fog,lowlight,rain,snow}/labels/<scene>/<frame>.txt     byte-identical copies of the RGB labels
```

`test` is IDD-AW's official **validation** split (used as the paper's test set, scored once).

| | fog | low light | rain | snow | total |
|---|---|---|---|---|---|
| train (annotated pairs) | 1,011 | 654 | 1,062 | 628 | **3,355** |
| test (IDD-AW validation) | 154 | 100 | 120 | 101 | **475** |

Scenes per condition (train / test): fog 42/5, low light 52/7, rain 32/4, snow 17/2.

**Files.** 3,830 RGB PNGs, 3,830 NIR PNGs, 3,830 RGB labels, 3,830 NIR labels (7,660 `.png`, 7,660 `.txt`, 19.6 GB). Checked on a random sample
of 150 images per band: every frame is 2048 x 1536, 8-bit, 3 channels; in the NIR frames the three channels
are identical (30 of 30 inspected). Every one of the 3,830 label files has an identical twin in `nir/`.
(`scripts/README.md` says NIR is 16-bit; the stored frames are 8-bit, see `DISCREPANCIES.md` D12.)

**Label format.** YOLO text, one line per box: `class cx cy w h`, normalised to [0, 1]. Files have no final newline. No label
file is empty; no malformed line.

| id | class | boxes (all 3,830 files) | | id | class | boxes |
|---|---|---|---|---|---|---|
| 0 | autorickshaw | 1,206 | | 5 | motorcycle | 6,619 |
| 1 | bicycle | 151 | | 6 | trailer | 1 |
| 2 | bus | 586 | | 7 | truck | 1,487 |
| 3 | car | 8,359 | | 8 | vehicle_fallback | 18,786 |
| 4 | caravan | 26 | | | **total** | **37,221** |

`vehicle_fallback` marks a vehicle that fits no other class (it follows IDD's vehicle categories).
Bicycle, caravan and trailer have fewer than five test instances and are not interpreted in the paper.

## 2. The scene-disjoint split used in the paper (Table 1)

`scripts/scripts/build_scene_split.py` holds out whole training scenes per condition (about 12 %) as validation, keeps the rest for
training, and uses the 475 IDD-AW validation pairs as test. Seed 0.

| | train | val | test |
|---|---|---|---|
| images | 2,924 | 431 | 475 |
| scenes (fog / low light / rain / snow) | 30 / 45 / 28 / 14 | 12 / 7 / 4 / 3 | 5 / 7 / 4 / 2 |

**Verified:** running the unchanged `build_scene_split.py` on the dataset, in a scratch copy, produced a manifest
**identical** to the shipped `pipeline_output/leakfree/split_manifest.json`, and its per-class counts equal the paper's Table 1
(for example test: 2,317 / 1,226 / 770 / 163 / 112 / 67 / 4). The manifest is also in `github/splits/scene_split_manifest.json`.

The split is written as symlinks under `.cache/scene_split/{rgb,nir}/{train,val,test}/{images,labels}/<condition>/<scene>/`.
Two derived inputs are built from it by `scripts/scripts/build_rgbn_cache.py` (about 20 GB):

* `.cache/scene_split/rgbn/` - 4-channel PNGs stored as **R, G, B, NIR** (Ultralytics only flips BGR to RGB for 3-channel inputs);
* `.cache/scene_split/joint.yaml` - RGB and NIR frames pooled as one 3-channel training set ("joint" models).

Ultralytics dataset files (`dataset.yaml`) are written with absolute paths by the scripts; regenerate them on your machine.
Stage 1 additionally needs `.cache/scene_split/rgbn/stage1.yaml`, which was written by hand in the original project: use `docs/configs/stage1.yaml.template`.

## 3. RASMD (second dataset, RGB + short-wave infrared)

**Source.** RASMD, Jin et al., *Information Fusion* 128, 103872 (2026), doi 10.1016/j.inffus.2025.103872 (paper reference [9]).
According to the authors' working notes (not part of this repository) it is distributed at
<https://huggingface.co/datasets/STL-Yonsei/RASMD> as a **gated** dataset under **CC BY-NC-SA 4.0**. We did not re-check that page.
Only "detection V2" is used: 4,718 registered RGB-SWIR pairs with one shared label set (3,774 official train / 944 official test).

**Why a new split.** The official test set is every fifth frame of the training drives; 145 of its 944 frames have a training
frame with normalised correlation above 0.95. `scripts/scripts/build_rasmd_split.py` cuts the frames into 105 continuous
stretches, merges stretches that share a near-duplicate (98 groups), labels weather per stretch by inspection
(rain: stretches 89-96, snow: 97-104), and assigns whole groups to train / val / test. Five vehicle classes are kept (person dropped).

| | clear | rain | snow | total |
|---|---|---|---|---|
| train | 2,879 | 235 | 131 | 3,245 |
| val | 508 | 14 | 26 | 548 |
| test | 847 | 40 | 38 | 925 |

Verified against `pipeline_output/rasmd/split_manifest.json` (and the paper's Section 3): 2 of the 925 test frames remain above 0.95.
Test instances: car 6,075, truck 667, bus 324, motorcycle 70, bicycle 21.
`build_rasmd_split.py` reads the data from `~/Sourabh/rasmd/RASMD_detection_V2/split_data` (hard-coded; edit `SRC`) and writes `.cache/rasmd/`.
`--official` builds RASMD's own split as a control (`.cache/rasmd_official`). **Not re-run** during repository preparation (the
RASMD data is outside the project, and the rebuild writes about 10 GB); only the shipped manifest was checked.
Because of CC BY-NC-SA 4.0, splits and models derived from RASMD should be released under compatible terms
(see `PUBLICATION_CHECKLIST.md`).

## 4. What is and is not in this repository

| Item | In the repository | Where it is |
|---|---|---|
| IDD-AW images | no | download from IDD-AW |
| Our IDD-AW boxes (3,830 files) | no | `github_release_assets/iddaw_vehicle_labels_v1.zip` in the project (1.4 MB, RGB labels only; not re-created here); publish only after the terms check |
| Scene split manifest | yes | `pipeline_output/leakfree/split_manifest.json`, `github/splits/scene_split_manifest.json` |
| RASMD split manifest | yes | `pipeline_output/rasmd/split_manifest.json` |
| Derived caches (`.cache/`, 50.6 GB, 19,150 broken old symlinks) | no | regenerate with the `build_*` scripts |
