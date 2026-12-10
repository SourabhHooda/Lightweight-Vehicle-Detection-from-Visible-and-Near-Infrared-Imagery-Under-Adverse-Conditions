import numpy as np

from rgbnir_det import metrics
from rgbnir_det.wbf import weighted_box_fusion


def synthetic(n_images=60, seed=0):
    rng = np.random.default_rng(seed)
    samples, preds = [], []
    for i in range(n_images):
        k = rng.integers(1, 6)
        xy = rng.uniform(0, 0.7, (k, 2))
        wh = rng.uniform(0.05, 0.3, (k, 2))
        boxes = np.hstack([xy, xy + wh]).astype(np.float32)
        labels = rng.integers(0, 4, k)
        samples.append({"boxes": boxes, "labels": labels, "scene": f"s{i % 7}", "cond": "fog"})
        jitter = boxes + rng.normal(0, 0.02, boxes.shape)
        keep = rng.random(k) > 0.2
        extra = rng.uniform(0, 0.7, (2, 4))
        extra[:, 2:] = extra[:, :2] + 0.1
        pb = np.vstack([jitter[keep], extra])
        pl = np.concatenate([labels[keep], rng.integers(0, 4, 2)])
        ps = rng.uniform(0.05, 1, len(pb))
        preds.append((pb, ps, pl))
    return samples, preds


def test_fast_ap50_matches_pycocotools():
    samples, preds = synthetic()
    coco = metrics.coco_eval(preds, samples)["map50"]
    fast = metrics.fast_ap50(metrics.precompute(preds, samples), range(len(samples)))
    assert abs(coco - fast) < 1e-3


def test_perfect_predictions():
    samples, _ = synthetic(20)
    preds = [(s["boxes"], np.ones(len(s["labels"])), s["labels"]) for s in samples]
    assert metrics.coco_eval(preds, samples)["map50"] > 0.99
    assert metrics.prf1(preds, samples)["recall"] == 1.0
    assert metrics.coverage(preds, samples) > 0.99


def test_wbf_merges_overlapping_boxes():
    b, s, l = weighted_box_fusion([np.array([[0, 0, .5, .5]]), np.array([[0.02, 0, .5, .52]])],
                                  [np.array([.9]), np.array([.6])], [np.array([3]), np.array([3])],
                                  weights=[1.5, 1.0], iou_thr=0.5)
    assert len(b) == 1 and int(l[0]) == 3 and 0.6 < float(s[0]) < 0.9


def test_wbf_keeps_different_classes_apart():
    b, _, _ = weighted_box_fusion([np.array([[0, 0, .5, .5]]), np.array([[0, 0, .5, .5]])],
                                  [np.array([.9]), np.array([.8])], [np.array([1]), np.array([2])], iou_thr=0.5)
    assert len(b) == 2
