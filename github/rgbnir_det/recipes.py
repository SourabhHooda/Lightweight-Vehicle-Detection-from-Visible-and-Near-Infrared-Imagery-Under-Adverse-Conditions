"""Training recipes (identical to the runs reported in the paper).

Every run: COCO-pretrained weights, 70 epochs, 640x640 input, Ultralytics default
augmentation (mosaic 1.0 switched off for the last 10 epochs, HSV jitter, translation
0.1, scale 0.5, horizontal flip 0.5), automatic mixed precision, deterministic
algorithms, fixed seed, and checkpoint selection by Ultralytics fitness
(0.9 mAP50-95 + 0.1 mAP50) on the held-out validation scenes.
"""

from .constants import EPOCHS, IMGSZ

# Architectures and their COCO-pretrained starting weights (auto-downloaded by Ultralytics).
WEIGHTS = {
    "yolo26n": "yolo26n.pt", "yolo26s": "yolo26s.pt", "yolo26m": "yolo26m.pt",
    "yolo26n-acm": "yolo26n.pt", "yolo26s-acm": "yolo26s.pt", "yolo26m-acm": "yolo26m.pt",
    "rtdetr-l": "rtdetr-l.pt",
}
INPUTS = ("rgb", "nir", "rgbn", "joint")

COMMON = dict(epochs=EPOCHS, imgsz=IMGSZ, close_mosaic=10, patience=100, amp=True, deterministic=True)

# YOLO26: Ultralytics defaults (optimizer=auto resolves to AdamW at this epoch budget).
YOLO = dict(batch=16, optimizer="auto")

# RT-DETR-L: the recipe of the original late-fusion streams. optimizer=auto overrides
# lr0; Ultralytics resolves it to AdamW(lr=7.69e-4, momentum=0.9).
RTDETR = dict(batch=8, optimizer="auto", lr0=5e-5, lrf=0.01, warmup_epochs=10, cos_lr=True)


def recipe(arch):
    return COMMON | (RTDETR if arch.startswith("rtdetr") else YOLO)


def run_name(arch, inp, seed):
    return f"{arch}_{inp}_seed{seed}"
