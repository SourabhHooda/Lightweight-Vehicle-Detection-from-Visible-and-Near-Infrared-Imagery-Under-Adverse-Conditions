"""Weighted Boxes Fusion of two detectors' outputs (the implementation used in all experiments).

Boxes are pooled, sorted by confidence, and assigned to the first same-label cluster
whose leading (highest-scoring) box overlaps them with IoU >= iou_thr. Each cluster
yields a confidence- and weight-averaged box; its score is normalised by the weights
of the contributing boxes (not by the total ensemble weight, unless ensemble_weight
is given), so a box predicted by only one detector is not down-weighted.
"""

from typing import List, Optional, Tuple

import numpy as np


def _bbox_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter + 1e-9
    return inter / union


def weighted_box_fusion(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    labels_list: List[np.ndarray],
    weights: Optional[List[float]] = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    ensemble_weight: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Weighted Box Fusion (Solovyev et al., 2021).

    Args:
        boxes_list     : list of (N_i, 4) arrays [x1,y1,x2,y2], normalized [0,1]
        scores_list    : list of (N_i,) confidence arrays
        labels_list    : list of (N_i,) integer label arrays
        weights        : per-model weights (default: uniform)
        iou_thr        : IoU threshold for merging boxes
        skip_box_thr   : minimum confidence to include a box
        ensemble_weight: total weight of ALL models in the ensemble (sum of weights).
                         When given, uses the correct Solovyev formula
                         score = sum(w_i*s_i) / ensemble_weight, which suppresses
                         single-model FPs proportional to their weight fraction.
                         When None (default), divides by contributing weight only
                         (backward-compatible behavior for 2-model feature fusion).

    Returns:
        fused_boxes  : (M, 4)
        fused_scores : (M,)
        fused_labels : (M,)
    """
    if weights is None:
        weights = [1.0] * len(boxes_list)
    weights = np.array(weights, dtype=np.float32)

    # Collect all boxes with their model index
    all_boxes, all_scores, all_labels, all_weights = [], [], [], []
    for model_idx, (boxes, scores, labels) in enumerate(zip(boxes_list, scores_list, labels_list)):
        keep = scores >= skip_box_thr
        all_boxes.append(boxes[keep])
        all_scores.append(scores[keep])
        all_labels.append(labels[keep])
        all_weights.append(np.full(keep.sum(), weights[model_idx]))

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    all_boxes = np.concatenate(all_boxes)
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    all_weights = np.concatenate(all_weights)

    # Sort descending by score
    order = np.argsort(-all_scores)
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]
    all_labels = all_labels[order]
    all_weights = all_weights[order]

    clusters: List[List[int]] = []  # list of index groups
    cluster_labels: List[int] = []

    for i in range(len(all_boxes)):
        matched = False
        for ci, cluster in enumerate(clusters):
            if all_labels[i] != cluster_labels[ci]:
                continue
            # Compare against cluster representative (first element)
            iou = _bbox_iou(all_boxes[i], all_boxes[cluster[0]])
            if iou >= iou_thr:
                cluster.append(i)
                matched = True
                break
        if not matched:
            clusters.append([i])
            cluster_labels.append(int(all_labels[i]))

    fused_boxes, fused_scores, fused_labels = [], [], []
    for cluster, lbl in zip(clusters, cluster_labels):
        idx = np.array(cluster)
        w = all_weights[idx]
        s = all_scores[idx]
        b = all_boxes[idx]
        ws = w * s
        total = ws.sum()
        if total < 1e-9:
            continue
        fused_box = (b * ws[:, None]).sum(0) / total
        if ensemble_weight is not None and ensemble_weight > 0:
            # Solovyev formula: C' = sum(w_i * s_i) / total_ensemble_weight
            # Suppresses single-model predictions proportional to weight fraction.
            fused_score = float(total / ensemble_weight)
        else:
            weight_total = float(w.sum())
            fused_score = float(total / weight_total) if weight_total > 0 else 0.0
        fused_boxes.append(fused_box)
        fused_scores.append(fused_score)
        fused_labels.append(lbl)

    if not fused_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)

    return (
        np.stack(fused_boxes).astype(np.float32),
        np.array(fused_scores, dtype=np.float32),
        np.array(fused_labels, dtype=np.int64),
    )


