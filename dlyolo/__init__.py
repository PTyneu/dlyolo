"""DL-YOLO: Ultralytics-compatible implementation of

    "DL-YOLO: A Multi-Scale Feature Fusion Detection Algorithm for
    Low-Light Environments" (CMC, 2026)

Importing this package registers DL-YOLO's custom modules (MSFConv,
C3k2DWR, ...) with Ultralytics' model parser (`dlyolo.registry.register`),
so `dlyolo/cfg/dlyolo11.yaml` and any checkpoint built from it can be
loaded with plain `ultralytics.YOLO(...)`.

Typical usage - convert a pretrained YOLO checkpoint's weights into a
DL-YOLO checkpoint and continue training it as usual::

    import dlyolo
    dlyolo.convert("yolo11s.pt", "dlyolo11s.pt")

    from ultralytics import YOLO
    model = YOLO("dlyolo11s.pt")       # dlyolo must stay imported in this process
    model.train(data="coco8.yaml", epochs=100)

To train with the paper's WIoU-v3 loss instead of Ultralytics' default
CIoU, use `dlyolo.DLYOLO` in place of `ultralytics.YOLO`::

    model = dlyolo.DLYOLO("dlyolo11s.pt")
    model.train(data="coco8.yaml", epochs=100)
"""

from .convert import convert
from .model import DLYOLO, DLYOLODetectionModel, DLYOLODetectionTrainer
from .modules import C3k2DWR, C3kDWR, BottleneckDWR, DWR, MSFConv, PConv
from .registry import register

register()

__all__ = [
    "convert",
    "register",
    "DLYOLO",
    "DLYOLODetectionModel",
    "DLYOLODetectionTrainer",
    "MSFConv",
    "C3k2DWR",
    "C3kDWR",
    "BottleneckDWR",
    "DWR",
    "PConv",
]
