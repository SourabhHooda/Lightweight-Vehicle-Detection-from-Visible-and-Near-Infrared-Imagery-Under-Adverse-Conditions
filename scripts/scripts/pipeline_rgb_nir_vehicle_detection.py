#!/usr/bin/env python3
"""
RGB+NIR Vehicle Detection Pipeline (paper/production inference pipeline)
==========================================================================
Single entry point for running the project's best-performing cross-modal
detector on a paired RGB/NIR image (or a directory of pairs): two independent
RT-DETR streams (one trained on RGB, one on NIR) whose detections are merged
at inference time via Weighted Box Fusion (Solovyev et al., 2021).

This is the exact recipe validated in the unified benchmark
(tests/eval_results_all_stages.csv, stage3/rtdetr/wbf_fused row):
  mAP50=0.591, mAP50-95=0.452 on the 475-image held-out test set — the best
  result across all 4 experiment stages (35 models evaluated).

Checkpoints (already trained, not touched by this script):
  scripts/checkpoints/stage3/rtdetr_stage3/rtdetr_rgb_stream/weights/best.pt
  scripts/checkpoints/stage3/rtdetr_stage3/rtdetr_ir_stream/weights/best.pt

Fusion recipe (matches stage3_feature_fusion/train_feature_fusion_rtdetr.py
and evaluate_all_stages.py's evaluate_stage3_rtdetr exactly):
  per-stream confidence pre-filter = 0.25, WBF weights = [1.0 rgb, 1.5 ir],
  WBF IoU threshold = 0.5.

NOTE on terminology for the paper: this is late/decision-level fusion (two
independent single-modality detectors + WBF), not a single fused backbone —
despite living under this project's "stage3 feature-fusion" experiment
folder. Say so explicitly in the methodology section.

Usage:
  # Single image pair, saves annotated image + JSON detections
  python pipeline_rgb_nir_vehicle_detection.py \\
      --rgb path/to/rgb.png --nir path/to/nir.png --out pipeline_output/

  # Batch mode: recursively pairs every image under --rgb-dir with the file
  # at the same relative path under --nir-dir (mirrors this project's
  # dataset/rgb/<split>/... <-> dataset/nir/<split>/... layout)
  python pipeline_rgb_nir_vehicle_detection.py \\
      --rgb-dir dataset/rgb/test --nir-dir dataset/nir/test --out pipeline_output/
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
import sys
sys.path.insert(0, str(HERE))
from feature_fusion_modules import weighted_box_fusion  # noqa: E402

# ── Defaults — the validated stage3 RT-DETR WBF recipe ─────────────────────
CKPT_ROOT = HERE.parent / "checkpoints"  # /home/faculty1/Sourabh/vehicle/scripts/checkpoints
RGB_CKPT_DEFAULT = CKPT_ROOT / "stage3/rtdetr_stage3/rtdetr_rgb_stream/weights/best.pt"
IR_CKPT_DEFAULT  = CKPT_ROOT / "stage3/rtdetr_stage3/rtdetr_ir_stream/weights/best.pt"

CONF_DEFAULT     = 0.25
IOU_THR_DEFAULT  = 0.5
WEIGHTS_DEFAULT  = (1.0, 1.5)   # (rgb, ir)

VEHICLE_NAMES = {
    0: "autorickshaw", 1: "bicycle",      2: "bus",   3: "car",
    4: "caravan",      5: "motorcycle",   6: "trailer", 7: "truck",
    8: "vehicle_fallback",
}
BOX_COLOR = (60, 200, 60)


def load_models(rgb_ckpt: Path, ir_ckpt: Path, device):
    from ultralytics import RTDETR
    for p in (rgb_ckpt, ir_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {p}")
    rgb_model = RTDETR(str(rgb_ckpt))
    ir_model  = RTDETR(str(ir_ckpt))
    rgb_model.to(device)
    ir_model.to(device)
    return rgb_model, ir_model


def _extract(result, H, W):
    """Ultralytics Results -> normalized [0,1] xyxy boxes/scores/labels."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)
    xyxy   = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    labels = result.boxes.cls.cpu().numpy().astype(np.int64)
    return xyxy / np.array([W, H, W, H]), scores, labels


def detect_pair(rgb_model, ir_model, rgb_bgr, nir_bgr, device,
                 conf=CONF_DEFAULT, iou_thr=IOU_THR_DEFAULT, weights=WEIGHTS_DEFAULT):
    """Run both streams on one RGB/NIR pair and fuse via WBF.
    Returns fused (boxes[N,4] xyxy in original-pixel space, scores[N], labels[N]),
    plus the raw per-stream detections (same pixel space) for inspection/figures.
    """
    H, W = rgb_bgr.shape[:2]

    rgb_res = rgb_model.predict(rgb_bgr, conf=conf, verbose=False, device=device)[0]
    ir_res  = ir_model.predict(nir_bgr,  conf=conf, verbose=False, device=device)[0]

    rb, rs, rl = _extract(rgb_res, H, W)
    ib, is_, il = _extract(ir_res, H, W)

    fb, fs, fl = weighted_box_fusion([rb, ib], [rs, is_], [rl, il],
                                      weights=list(weights), iou_thr=iou_thr)

    scale = np.array([W, H, W, H])
    return ((fb * scale if len(fb) else fb), fs, fl), \
           ((rb * scale if len(rb) else rb), rs, rl), \
           ((ib * scale if len(ib) else ib), is_, il)


def draw_detections(img_bgr, boxes, scores, labels, color=BOX_COLOR):
    vis = img_bgr.copy()
    for (x1, y1, x2, y2), score, lbl in zip(boxes, scores, labels):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        name = VEHICLE_NAMES.get(int(lbl), str(int(lbl)))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"{name} {score:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis


def detections_to_json(boxes, scores, labels):
    return [
        {"class": VEHICLE_NAMES.get(int(lbl), str(int(lbl))),
         "class_id": int(lbl), "score": float(score),
         "box_xyxy": [float(v) for v in box]}
        for box, score, lbl in zip(boxes, scores, labels)
    ]


def find_pairs(rgb_dir: Path, nir_dir: Path):
    pairs = []
    for rgb_path in sorted(rgb_dir.rglob("*.png")):
        rel = rgb_path.relative_to(rgb_dir)
        nir_path = nir_dir / rel
        if nir_path.exists():
            pairs.append((rgb_path, nir_path, rel))
        else:
            print(f"  SKIP {rel}: no matching NIR image at {nir_path}")
    return pairs


def process_one(rgb_model, ir_model, rgb_path, nir_path, out_dir, device,
                 conf, iou_thr, weights, save_vis, tag):
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    nir_bgr = cv2.imread(str(nir_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None or nir_bgr is None:
        print(f"  ERROR reading {rgb_path} / {nir_path} — skipped")
        return None

    (fb, fs, fl), (rb, rs, rl), (ib, is_, il) = detect_pair(
        rgb_model, ir_model, rgb_bgr, nir_bgr, device, conf, iou_thr, weights)

    result = {
        "rgb_image": str(rgb_path), "nir_image": str(nir_path),
        "num_detections": int(len(fb)),
        "detections": detections_to_json(fb, fs, fl),
        "rgb_stream_num_detections": int(len(rb)),
        "ir_stream_num_detections": int(len(ib)),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2))

    if save_vis:
        vis = draw_detections(rgb_bgr, fb, fs, fl)
        cv2.imwrite(str(out_dir / f"{tag}_fused.jpg"), vis)

    return result


def run_compare(rgb_test_root: Path, nir_test_root: Path, rgb_model, ir_model, device,
                 conf, iou_thr, weights, out_dir: Path):
    """Walk every weather-condition subfolder under rgb_test_root (auto-discovered,
    not hardcoded) / nir_test_root, run RGB-only and NIR-only detection on every
    image, score both against ground-truth labels (same convention as this
    project's evaluate_vehicle.py: labels live under
    <rgb_test_root>/<condition>/labels/..., mirroring .../image/...), and report
    the recognition difference (mAP50 / mAP50-95) overall and per condition.
    Raw box-count deltas alone are not used as the headline number here since a
    model that just fires more boxes isn't necessarily "recognizing better" —
    only more of them being correct (i.e. matching GT) means that."""
    from evaluate_vehicle import coco_evaluate, IMG_SIZE, VEHICLE_NC

    conditions = sorted(d.name for d in rgb_test_root.iterdir()
                         if d.is_dir() and (d / "image").is_dir())
    print(f"Found {len(conditions)} condition(s) under {rgb_test_root}: {conditions}")

    per_cond = {}
    all_rgb_p, all_rgb_g, all_ir_p, all_ir_g, all_wbf_p, all_wbf_g = [], [], [], [], [], []
    id_offset = 0
    t0 = time.time()

    for cond in conditions:
        img_base = rgb_test_root / cond / "image"
        lbl_base = rgb_test_root / cond / "labels"
        nir_base = nir_test_root / cond / "image"

        rgb_paths = sorted(img_base.rglob("*.png"))
        rgb_p, ir_p, wbf_p, gts = [], [], [], []
        n_skipped = 0

        for local_id, rgb_path in enumerate(rgb_paths):
            rel = rgb_path.relative_to(img_base)
            nir_path = nir_base / rel
            lbl_path = (lbl_base / rel).with_suffix(".txt")
            if not nir_path.exists():
                n_skipped += 1
                continue

            rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            nir_bgr = cv2.imread(str(nir_path), cv2.IMREAD_COLOR)
            if rgb_bgr is None or nir_bgr is None:
                n_skipped += 1
                continue

            (fb, fs, fl), (rb, rs, rl), (ib, is_, il) = detect_pair(
                rgb_model, ir_model, rgb_bgr, nir_bgr, device, conf, iou_thr, weights)

            # Rescale from original-pixel space to the fixed IMG_SIZE space GT is defined in.
            H, W = rgb_bgr.shape[:2]
            to_imgsize = lambda b: (b / np.array([W, H, W, H]) * IMG_SIZE) if len(b) else b

            boxes, labels = [], []
            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls, cx, cy, w, h = map(float, parts[:5])
                    x1 = (cx - w / 2) * IMG_SIZE; y1 = (cy - h / 2) * IMG_SIZE
                    x2 = (cx + w / 2) * IMG_SIZE; y2 = (cy + h / 2) * IMG_SIZE
                    boxes.append([x1, y1, x2, y2]); labels.append(int(cls))
            gt_boxes  = np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.asarray(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)

            img_id = local_id + id_offset
            rgb_p.append({"img_id": img_id, "boxes": to_imgsize(rb), "scores": rs, "labels": rl})
            ir_p.append( {"img_id": img_id, "boxes": to_imgsize(ib), "scores": is_, "labels": il})
            wbf_p.append({"img_id": img_id, "boxes": to_imgsize(fb), "scores": fs, "labels": fl})
            gts.append({"img_id": img_id, "boxes": gt_boxes, "labels": gt_labels})

        id_offset += len(rgb_paths)
        m_rgb = coco_evaluate(rgb_p, gts, VEHICLE_NC) if gts else {"map50": 0.0, "map50_95": 0.0}
        m_ir  = coco_evaluate(ir_p,  gts, VEHICLE_NC) if gts else {"map50": 0.0, "map50_95": 0.0}
        m_wbf = coco_evaluate(wbf_p, gts, VEHICLE_NC) if gts else {"map50": 0.0, "map50_95": 0.0}
        per_cond[cond] = {"rgb": m_rgb, "ir": m_ir, "wbf": m_wbf, "n_images": len(gts)}
        all_rgb_p.extend(rgb_p); all_rgb_g.extend(gts)
        all_ir_p.extend(ir_p);   all_ir_g.extend(gts)
        all_wbf_p.extend(wbf_p); all_wbf_g.extend(gts)
        print(f"  {cond:9s} ({len(gts)} images, {n_skipped} skipped): "
              f"rgb mAP50={m_rgb['map50']:.4f}  ir mAP50={m_ir['map50']:.4f}  "
              f"wbf mAP50={m_wbf['map50']:.4f}")

    overall_rgb = coco_evaluate(all_rgb_p, all_rgb_g, VEHICLE_NC) if all_rgb_g else {"map50": 0.0, "map50_95": 0.0}
    overall_ir  = coco_evaluate(all_ir_p,  all_ir_g,  VEHICLE_NC) if all_ir_g  else {"map50": 0.0, "map50_95": 0.0}
    overall_wbf = coco_evaluate(all_wbf_p, all_wbf_g, VEHICLE_NC) if all_wbf_g else {"map50": 0.0, "map50_95": 0.0}

    rows = []
    for cond in conditions + ["OVERALL"]:
        m = per_cond[cond] if cond != "OVERALL" else \
            {"rgb": overall_rgb, "ir": overall_ir, "wbf": overall_wbf,
             "n_images": sum(v["n_images"] for v in per_cond.values())}
        rows.append({
            "condition": cond, "n_images": m["n_images"],
            "rgb_map50": m["rgb"]["map50"], "rgb_map50_95": m["rgb"]["map50_95"],
            "ir_map50": m["ir"]["map50"], "ir_map50_95": m["ir"]["map50_95"],
            "diff_map50": m["rgb"]["map50"] - m["ir"]["map50"],
            "diff_map50_95": m["rgb"]["map50_95"] - m["ir"]["map50_95"],
            "wbf_fused_map50": m["wbf"]["map50"], "wbf_fused_map50_95": m["wbf"]["map50_95"],
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "rgb_vs_nir_compare.csv"
    with open(csv_path, "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")

    print(f"\n  {'Condition':10s} {'#Img':>5s}  {'RGB mAP50':>10s} {'IR mAP50':>10s} {'Diff':>8s}  "
          f"{'RGB m50-95':>11s} {'IR m50-95':>10s} {'Diff':>8s}   {'WBF-fused':>10s}")
    for r in rows:
        print(f"  {r['condition']:10s} {r['n_images']:5d}  "
              f"{r['rgb_map50']:10.4f} {r['ir_map50']:10.4f} {r['diff_map50']:+8.4f}  "
              f"{r['rgb_map50_95']:11.4f} {r['ir_map50_95']:10.4f} {r['diff_map50_95']:+8.4f}   "
              f"{r['wbf_fused_map50']:10.4f}")
    print(f"\n  Positive Diff = RGB recognizes better than NIR at that condition/metric.")
    print(f"  CSV -> {csv_path}")
    print(f"  Done in {time.time()-t0:.0f}s")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb", type=Path, help="single RGB image path")
    ap.add_argument("--nir", type=Path, help="single NIR image path (paired with --rgb)")
    ap.add_argument("--rgb-dir", type=Path, help="directory of RGB images (batch mode)")
    ap.add_argument("--nir-dir", type=Path, help="directory of NIR images, paired by relative path")
    ap.add_argument("--compare", action="store_true",
                     help="GT-scored RGB-vs-NIR recognition comparison mode: --rgb-dir/--nir-dir "
                          "must point at a test ROOT containing condition subfolders "
                          "(e.g. dataset/rgb/test), auto-discovers every condition and image "
                          "under it, and reports mAP50/mAP50-95 difference per condition + overall")
    ap.add_argument("--out", type=Path,
                     default=Path("/home/faculty1/Sourabh/vehicle/pipeline_output"),
                     help="output directory for JSON detections + annotated images")
    ap.add_argument("--rgb-ckpt", type=Path, default=RGB_CKPT_DEFAULT)
    ap.add_argument("--ir-ckpt", type=Path, default=IR_CKPT_DEFAULT)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=CONF_DEFAULT,
                     help="per-stream confidence pre-filter before WBF")
    ap.add_argument("--iou-thr", type=float, default=IOU_THR_DEFAULT, help="WBF IoU threshold")
    ap.add_argument("--weights", type=float, nargs=2, default=list(WEIGHTS_DEFAULT),
                     metavar=("RGB_W", "IR_W"), help="WBF per-stream weights")
    ap.add_argument("--no-vis", action="store_true", help="skip saving annotated images")
    args = ap.parse_args()

    if not ((args.rgb and args.nir) or (args.rgb_dir and args.nir_dir)):
        ap.error("provide either --rgb/--nir (single pair) or --rgb-dir/--nir-dir (batch)")

    import torch
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"RGB stream checkpoint: {args.rgb_ckpt}")
    print(f"IR  stream checkpoint: {args.ir_ckpt}")
    print(f"WBF recipe: conf={args.conf} iou_thr={args.iou_thr} weights(rgb,ir)={tuple(args.weights)}")

    rgb_model, ir_model = load_models(args.rgb_ckpt, args.ir_ckpt, device)
    save_vis = not args.no_vis
    t0 = time.time()

    if args.compare:
        if not (args.rgb_dir and args.nir_dir):
            ap.error("--compare requires --rgb-dir/--nir-dir pointing at test roots")
        run_compare(args.rgb_dir, args.nir_dir, rgb_model, ir_model, device,
                    args.conf, args.iou_thr, args.weights, args.out)

    elif args.rgb and args.nir:
        tag = args.rgb.stem
        result = process_one(rgb_model, ir_model, args.rgb, args.nir, args.out, device,
                              args.conf, args.iou_thr, args.weights, save_vis, tag)
        print(f"\n{result['num_detections']} fused detections "
              f"(rgb-only={result['rgb_stream_num_detections']}, "
              f"ir-only={result['ir_stream_num_detections']})")
        for det in result["detections"]:
            print(f"  {det['class']:16s} score={det['score']:.3f}  box={det['box_xyxy']}")
        print(f"\nJSON -> {args.out / (tag + '.json')}")
        if save_vis:
            print(f"Image -> {args.out / (tag + '_fused.jpg')}")

    else:
        pairs = find_pairs(args.rgb_dir, args.nir_dir)
        print(f"\nFound {len(pairs)} RGB/NIR pairs under {args.rgb_dir}")
        summary_rows = []
        for i, (rgb_path, nir_path, rel) in enumerate(pairs, 1):
            tag = str(rel.with_suffix("")).replace("/", "_")
            result = process_one(rgb_model, ir_model, rgb_path, nir_path, args.out, device,
                                  args.conf, args.iou_thr, args.weights, save_vis, tag)
            if result is None:
                continue
            summary_rows.append((str(rel), result["num_detections"],
                                  result["rgb_stream_num_detections"],
                                  result["ir_stream_num_detections"]))
            if i % 25 == 0 or i == len(pairs):
                print(f"  [{i}/{len(pairs)}] {rel} -> {result['num_detections']} detections")

        summary_path = args.out / "summary.csv"
        args.out.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            f.write("image,fused_detections,rgb_stream_detections,ir_stream_detections\n")
            for row in summary_rows:
                f.write(",".join(map(str, row)) + "\n")
        print(f"\nSummary CSV -> {summary_path}")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
