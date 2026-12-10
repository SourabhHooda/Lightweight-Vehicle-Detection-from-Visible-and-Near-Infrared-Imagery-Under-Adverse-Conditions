import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from rgbnir_det.acm_fusion import ACMDetectionModel


def test_acm_starts_as_the_rgb_model():
    """With gamma = 0 (its initial value) the ACM model must reproduce the RGB-only model."""
    torch.manual_seed(0)
    cfg = YOLO("yolo26n.yaml").model.yaml
    rgb = DetectionModel(cfg, nc=9, verbose=False).eval()
    acm = ACMDetectionModel(cfg, nc=9, verbose=False).eval()
    acm.load_state_dict(rgb.state_dict(), strict=False)
    x = torch.rand(1, 4, 256, 256)
    with torch.no_grad():
        a, b = rgb(x[:, :3]), acm(x)
    a = a[0] if isinstance(a, (list, tuple)) else a
    b = b[0] if isinstance(b, (list, tuple)) else b
    assert torch.allclose(a, b, atol=1e-5)


def test_acm_uses_nir_once_gamma_is_nonzero():
    cfg = YOLO("yolo26n.yaml").model.yaml
    acm = ACMDetectionModel(cfg, nc=9, verbose=False).eval()
    for block in acm.acm:
        block.gamma.data.fill_(0.2)
    x = torch.rand(1, 4, 256, 256)
    y = x.clone()
    y[:, 3] = 0
    with torch.no_grad():
        a, b = acm(x), acm(y)
    a = a[0] if isinstance(a, (list, tuple)) else a
    b = b[0] if isinstance(b, (list, tuple)) else b
    assert (a - b).abs().max() > 0  # the NIR channel reaches the detections (tiny at random init)
