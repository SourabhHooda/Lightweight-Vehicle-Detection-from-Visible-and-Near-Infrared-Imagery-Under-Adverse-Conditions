import importlib.util
import sys
from pathlib import Path

import torch


def load_train_fcos_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "scripts" / "stage1_separate" / "train_fcos.py"
    sys.path.insert(0, str(module_path.parent))
    spec = importlib.util.spec_from_file_location("train_fcos", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_has_non_finite_tensors_detects_nan_and_inf():
    train_fcos = load_train_fcos_module()

    assert train_fcos.has_non_finite_tensors(torch.tensor([1.0, 2.0])) is False
    assert train_fcos.has_non_finite_tensors(torch.tensor([1.0, float("nan")])) is True
    assert train_fcos.has_non_finite_tensors(torch.tensor([1.0, float("inf")])) is True
