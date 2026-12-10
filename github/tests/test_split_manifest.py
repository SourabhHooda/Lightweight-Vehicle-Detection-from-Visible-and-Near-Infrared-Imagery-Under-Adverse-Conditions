import json

from rgbnir_det import paths
from rgbnir_det.constants import CONDITIONS


def test_scene_split_is_disjoint():
    m = json.loads((paths.REPO / "splits" / "scene_split_manifest.json").read_text())
    assert set(m["conditions"]) == set(CONDITIONS)
    for cond, splits in m["conditions"].items():
        tr, va, te = (set(splits[k]["scenes"]) for k in ("train", "val", "test"))
        assert not (tr & va), cond
        assert not ((tr | va) & te), cond
    assert m["n_images"] == {"train": 2924, "val": 431, "test": 475}
