"""MOCS on the YOLO26 family of the Ultralytics package: boxes, keypoints and masks."""

from .install import install, installed, uninstall
from .trainer import MOCSPoseTrainer, MOCSSegmentationTrainer, MOCSTrainer, trainer_for

__all__ = [
    "MOCSPoseTrainer", "MOCSSegmentationTrainer", "MOCSTrainer", "install", "installed", "trainer_for", "uninstall",
]  # fmt: skip
