"""Model/trainer wrappers that wire `dlyolo.loss.WIoUDetectionLoss` into a
normal Ultralytics training run.

Ultralytics' `DetectionTrainer.get_model()` hardcodes `DetectionModel(...)`
rather than reading a model class from `Model.task_map` - so subclassing
`DetectionModel` alone is not enough to make `.train()` pick up a different
criterion. The pattern below (subclass `DetectionModel`, subclass
`DetectionTrainer` to build that subclass, subclass `YOLO` to route to that
trainer via `task_map`) is the mechanism Ultralytics itself uses for
specialized models (e.g. `YOLOWorld`) and its docs recommend for this exact
kind of customization - it does not touch the installed ultralytics package.
"""

from __future__ import annotations

from ultralytics.models import yolo
from ultralytics.models.yolo.model import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from .loss import WIoUDetectionLoss
from .registry import register

__all__ = ["DLYOLODetectionModel", "DLYOLODetectionTrainer", "DLYOLO"]


class DLYOLODetectionModel(DetectionModel):
    """`DetectionModel` whose training criterion is WIoU-v3 instead of CIoU.

    Only takes effect for runs started through `DLYOLODetectionTrainer` /
    `DLYOLO` (see module docstring). Loading a converted checkpoint through
    plain `ultralytics.YOLO(...)` still trains with stock CIoU+DFL loss.
    """

    def init_criterion(self):
        return WIoUDetectionLoss(self)


class DLYOLODetectionTrainer(yolo.detect.DetectionTrainer):
    """`DetectionTrainer` that builds a `DLYOLODetectionModel` instead of the stock one."""

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        model = DLYOLODetectionModel(
            cfg, nc=self.data["nc"], ch=self.data.get("channels", 3), verbose=verbose and RANK == -1
        )
        if weights:
            model.load(weights)
        return model


class DLYOLO(YOLO):
    """Drop-in replacement for `ultralytics.YOLO` that trains DL-YOLO detection
    models with the paper's WIoU-v3 loss.

    >>> import dlyolo
    >>> model = dlyolo.DLYOLO("dlyolo11s_converted.pt")
    >>> model.train(data="coco8.yaml", epochs=100)
    """

    def __init__(self, model="dlyolo11n.yaml", task: str | None = None, verbose: bool = False):
        register()
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self):
        base = super().task_map
        base["detect"] = {
            "model": DLYOLODetectionModel,
            "trainer": DLYOLODetectionTrainer,
            "validator": yolo.detect.DetectionValidator,
            "predictor": yolo.detect.DetectionPredictor,
        }
        return base
