# Data

This repository does not redistribute images. You need two things:

1. **IDD-AW images.** RGB and NIR frames from the official site, https://iddaw.github.io/. Access requires registration and acceptance of IDD-AW's terms.
2. **Our vehicle annotations.** Nine-class bounding boxes for 3,355 IDD-AW training pairs and all 475 IDD-AW validation pairs. They are distributed as `iddaw_vehicle_labels_v1.zip` on the repository's Releases page:

   ```bash
   python scripts/download_checkpoints.py --labels     # unpacks into data/iddaw_det/
   ```

## Expected layout

Arrange the IDD-AW frames and the annotations like this, by copying or symlinking. Scene folders and frame names must match across `rgb/.../image`, `nir/.../image` and `rgb/.../labels`.

```
data/iddaw_det/                      # or any path given with --data-root / $RGBNIR_DATA
├── rgb/
│   ├── train/<condition>/image/<scene>/<frame>.png     IDD-AW training RGB frames
│   ├── train/<condition>/labels/<scene>/<frame>.txt    annotations (from the release zip)
│   ├── test/<condition>/image/<scene>/<frame>.png      IDD-AW *validation* RGB frames
│   └── test/<condition>/labels/<scene>/<frame>.txt
└── nir/
    ├── train/<condition>/image/<scene>/<frame>.png     NIR frames, same names as RGB
    └── test/<condition>/image/<scene>/<frame>.png
```

- `<condition>` is one of `fog`, `lowlight`, `rain`, `snow`.
- The folder named `test` holds IDD-AW's official **validation** pairs (154 fog, 100 low-light, 120 rain, 101 snow). IDD-AW's own test labels are not public, and those images were not annotated.
- NIR frames are stored as 8-bit PNGs whose three channels carry the same intensity.

## Annotation format

YOLO format, one `.txt` per frame, one line per vehicle: `class cx cy w h`. Coordinates are normalised to [0, 1] with respect to the 2048×1536 frame. The boxes were drawn on the RGB frame and apply unchanged to the pixel-aligned NIR frame.

| id | class | id | class | id | class |
|---|---|---|---|---|---|
| 0 | autorickshaw | 3 | car | 6 | trailer |
| 1 | bicycle | 4 | caravan | 7 | truck |
| 2 | bus | 5 | motorcycle | 8 | vehicle_fallback |

`vehicle_fallback` follows IDD's label hierarchy: a vehicle that fits none of the other classes.

## Splits

`scripts/prepare_split.py` builds the split used in the paper from `splits/scene_split_manifest.json`:

| Split | Images | Source |
|---|---|---|
| train | 2,924 | IDD-AW training scenes |
| val | 431 | 26 held-out IDD-AW training scenes (12 fog, 7 low-light, 4 rain, 3 snow) |
| test | 475 | IDD-AW validation pairs, used once for final scores |

No scene is shared between splits.
