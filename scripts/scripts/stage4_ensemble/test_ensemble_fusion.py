import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).parent.parent))
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_fusion_modules import weighted_box_fusion


def test_weighted_box_fusion_preserves_weighted_score_scale():
    boxes_list = [
        np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
    ]
    scores_list = [
        np.array([0.8], dtype=np.float32),
        np.array([0.8], dtype=np.float32),
    ]
    labels_list = [
        np.array([1], dtype=np.int64),
        np.array([1], dtype=np.int64),
    ]

    fused_boxes, fused_scores, fused_labels = weighted_box_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=[0.5, 1.0],
        iou_thr=0.5,
        skip_box_thr=0.0,
    )

    assert fused_boxes.shape[0] == 1
    assert fused_scores.shape[0] == 1
    assert fused_labels.shape[0] == 1
    assert np.isclose(fused_scores[0], 0.8, atol=1e-6)
