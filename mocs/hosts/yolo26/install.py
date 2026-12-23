"""Switch a released YOLO26 model to MOCS training and back.

Installation changes classes in place and adds the second output layers when MOCS-2 asks for them; the released
weights stay where they are. Without a second hypothesis the trained weights fit the released model exactly, and
:func:`uninstall` returns a stock model that loads without this package.
"""

from __future__ import annotations

from ultralytics.nn.tasks import DetectionModel, PoseModel, SegmentationModel
from ultralytics.utils.loss import PoseLoss26, SegmentLoss26, v8DetectionLoss

from ...config import MOCSConfig
from .criterion import MOCSDetectionLoss, MOCSEndToEndLoss, MOCSPoseLoss, MOCSSegmentLoss
from .head import HEADS, MOCSDetect, MOCSHead, MOCSPose26, MOCSSegment26


class MOCSModel:
    """Mixin that builds the MOCS criterion for a YOLO26 model."""

    mocs_config: MOCSConfig

    def init_criterion(self):
        released, trained = LOSSES[type(self.model[-1])]
        return MOCSEndToEndLoss(self, released, trained, self.mocs_config)


class MOCSDetectionModel(MOCSModel, DetectionModel):
    """YOLO26 detector trained with MOCS."""


class MOCSSegmentationModel(MOCSModel, SegmentationModel):
    """YOLO26 instance segmenter trained with MOCS."""


class MOCSPoseModel(MOCSModel, PoseModel):
    """YOLO26 pose estimator trained with MOCS."""


MODELS = {DetectionModel: MOCSDetectionModel, SegmentationModel: MOCSSegmentationModel, PoseModel: MOCSPoseModel}
LOSSES = {
    MOCSDetect: (v8DetectionLoss, MOCSDetectionLoss),
    MOCSSegment26: (SegmentLoss26, MOCSSegmentLoss),
    MOCSPose26: (PoseLoss26, MOCSPoseLoss),
}
"""Head class to the released loss of its one-to-many branch and the MOCS loss of its one-to-one branch."""


def installed(model) -> bool:
    """Whether the model carries the MOCS head."""
    return isinstance(model.model[-1], MOCSHead)


def install(model, config: MOCSConfig):
    """Attach MOCS to a YOLO26 model in place and return it."""
    head = model.model[-1]
    if not installed(model):
        if type(head) not in HEADS or type(model) not in MODELS:
            raise TypeError(f"MOCS trains YOLO26 box, pose and mask models, not {type(model).__name__}/{type(head).__name__}")
        if getattr(head, "one2one_cv2", None) is None:
            raise TypeError("the model has no one-to-one head; build it with end2end=True")
        head.__class__ = HEADS[type(head)]
        model.__class__ = MODELS[type(model)]
    head.mocs_setup(config.gamma, config.has_second)
    model.mocs_config = config
    model.criterion = None
    return model


def uninstall(model):
    """Return the model to its released classes; only possible without a second hypothesis."""
    if not installed(model):
        return model
    head = model.model[-1]
    if head.mocs_has_second:
        raise ValueError("a second hypothesis is part of the deployed head and cannot be removed without losing it")
    head.__class__ = next(released for released, ours in HEADS.items() if type(head) is ours)
    model.__class__ = next(released for released, ours in MODELS.items() if type(model) is ours)
    for owner, name in ((head, "mocs_gamma"), (model, "mocs_config")):
        owner.__dict__.pop(name, None)
    head.__dict__.pop("_mocs_neck", None)
    model.criterion = None
    return model
