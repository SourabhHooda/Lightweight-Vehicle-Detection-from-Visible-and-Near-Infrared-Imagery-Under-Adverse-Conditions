from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.autobackend import AutoBackend
from fusion_yolo_dataset import FusionYOLODataset


# -------- VALIDATOR (FORCE 4CH) --------
class FusionValidator(DetectionValidator):

    def build_dataset(self, img_path, mode="val", batch=None):
        return FusionYOLODataset(
            img_path=img_path,
            data=self.data,
            task="detect",
            augment=False,
        )


# -------- TRAINER --------
class FusionTrainer(DetectionTrainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data["channels"] = 4
        self.args.workers = int(getattr(self.args, "workers", 0) or 0)

    # -------- TRAIN DATASET --------
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = FusionYOLODataset(
            img_path=img_path,
            data=self.data,
            task="detect",
            augment=(mode == "train"),
        )
        dataset.mosaic = False
        dataset.mixup = False
        dataset.copy_paste = False
        dataset.buffer = [0] * len(dataset)
        return dataset

    # -------- VALIDATOR --------
    def get_validator(self):
        return FusionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=self.args,
            _callbacks=self.callbacks,
        )

    # -------- REMOVE MOSAIC ETC --------
    def get_dataloader(self, dataset, batch_size=16, rank=0, mode="train"):
        loader = super().get_dataloader(dataset, batch_size, rank, mode)
        ds = getattr(loader, "dataset", None)
        if ds is not None:
            transforms = getattr(ds, "transforms", None)
            if transforms is not None and hasattr(transforms, "transforms"):
                BLOCKED = {"Mosaic", "MixUp", "CopyPaste"}
                transforms.transforms = [
                    t for t in transforms.transforms
                    if t.__class__.__name__ not in BLOCKED
                ]
        return loader

    # -------- FINAL EVAL FIX --------
    def final_eval(self):
        self.data["channels"] = 4
        if self.validator is not None and hasattr(self.validator, "data"):
            self.validator.data["channels"] = 4

        # AutoBackend reloads best.pt and calls warmup(imgsz=(1,3,640,640))
        # regardless of channels in data dict. Patch it at class level to no-op.
        _orig_warmup = AutoBackend.warmup
        AutoBackend.warmup = lambda self, imgsz=None: None

        try:
            super().final_eval()
        finally:
            # Always restore so other code using AutoBackend isn't affected
            AutoBackend.warmup = _orig_warmup
