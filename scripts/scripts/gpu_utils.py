"""
Shared GPU monitoring helpers — zero extra dependencies beyond PyTorch.

Usage:
    import gpu_utils
    device = ...
    gpu_utils.setup_gpu(device)          # call once after device is chosen
    gpu_utils.vram_report(model, device, label="epoch 1")  # call each epoch
"""

import subprocess
import torch


def _gpu_util(device: torch.device) -> int:
    """Return GPU utilization % (0-100), or -1 on failure."""
    idx = device.index if (device.index is not None) else 0
    try:
        return int(torch.cuda.utilization(idx))
    except Exception:
        pass
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", f"--id={idx}",
             "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            timeout=5,
        ).decode().strip().split("\n")[0]
        return int(raw)
    except Exception:
        return -1


def vram_report(model=None, device: torch.device = None, label: str = "") -> None:
    """
    Print VRAM allocated / reserved / total, GPU utilization, and model parameter counts.
    All values remain in GPU VRAM — no CPU offloading is expected or checked for here.
    """
    if device is None or device.type != "cuda":
        return
    allocated = torch.cuda.memory_allocated(device) / 1e9
    reserved  = torch.cuda.memory_reserved(device)  / 1e9
    total     = torch.cuda.get_device_properties(device).total_memory / 1e9
    util      = _gpu_util(device)

    param_str = ""
    if model is not None:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_str = f" | Params: {total_p:,} total / {train_p:,} trainable"

    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}VRAM: {allocated:.2f} GB alloc / {reserved:.2f} GB reserved"
        f" / {total:.1f} GB total | GPU util: {util}%{param_str}"
    )


def setup_gpu(device: torch.device) -> None:
    """
    Enable cuDNN auto-tuner and print GPU identity + memory capacity.
    Call once after the device is resolved, before model construction.
    """
    if device.type != "cuda":
        print(f"Device: {device} (CPU — GPU optimisations inactive)")
        return
    torch.backends.cudnn.benchmark = True          # fastest conv algorithm per shape
    torch.backends.cudnn.deterministic = False     # allow non-deterministic for speed
    props = torch.cuda.get_device_properties(device)
    print(
        f"GPU : {props.name}\n"
        f"VRAM: {props.total_memory / 1e9:.1f} GB\n"
        f"cuDNN benchmark : ON\n"
        f"AMP (FP16)      : ON"
    )
