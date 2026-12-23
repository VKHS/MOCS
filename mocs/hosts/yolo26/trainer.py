"""Ultralytics trainers that fine-tune a released YOLO26 checkpoint with MOCS.

The recipe is read from ``overrides['mocs']`` (a :class:`~mocs.config.MOCSConfig`, a dictionary or a YAML path) or,
in the worker processes of a distributed run, from the file named by the environment variable ``MOCS_CONFIG``.
"""

from __future__ import annotations

import csv
import os
from copy import deepcopy
from pathlib import Path

import torch
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import RANK
from ultralytics.utils.torch_utils import unwrap_model

from ...config import MOCSConfig
from .install import install

ENVIRONMENT = "MOCS_CONFIG"


def resolve_config(value) -> MOCSConfig:
    """Accept a configuration object, a dictionary, a YAML path, or fall back to the environment and the defaults."""
    if value is None:
        path = os.environ.get(ENVIRONMENT)
        return MOCSConfig.load(path) if path else MOCSConfig()
    if isinstance(value, MOCSConfig):
        return value
    if isinstance(value, dict):
        return MOCSConfig.from_dict(value)
    return MOCSConfig.load(value)


class MOCSTrainerMixin:
    """Adds the recipe to a released trainer: model set-up, second-head weights, bookkeeping of the targets."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None) -> None:
        overrides = dict(overrides or {})
        overrides.setdefault("nms", False)  # validate and select checkpoints on the end-to-end path
        self.mocs = resolve_config(overrides.pop("mocs", None))
        super().__init__(cfg, overrides, _callbacks)
        if RANK in {-1, 0}:
            path = Path(self.save_dir) / "mocs.yaml"
            self.mocs.save(path)
            os.environ[ENVIRONMENT] = str(path)
        self.add_callback("on_train_epoch_end", _log_targets)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Released model with released weights, then MOCS; second layers saved in ``weights`` are restored."""
        model = install(super().get_model(cfg, weights, verbose), self.mocs)
        if weights is not None:
            source = weights["model"] if isinstance(weights, dict) else weights
            saved = {k: v for k, v in source.float().state_dict().items() if ".mocs_" in k}
            own = model.state_dict()
            model.load_state_dict({k: v for k, v in saved.items() if k in own and own[k].shape == v.shape}, strict=False)
        return model


def _log_targets(trainer) -> None:
    """Append one row per epoch with the counts of the target construction to ``mocs_targets.csv``."""
    criterion = getattr(unwrap_model(trainer.model), "criterion", None)
    if RANK not in {-1, 0} or criterion is None or not hasattr(criterion, "stats"):
        return
    row = {"epoch": trainer.epoch + 1, **{k: criterion.stats[k] for k in sorted(criterion.stats)}}
    criterion.stats.clear()
    path = Path(trainer.save_dir) / "mocs_targets.csv"
    previous = []
    if path.exists():
        with path.open(newline="") as handle:
            previous = list(csv.DictReader(handle))
    columns = ["epoch", *sorted({k for r in [*previous, row] for k in r} - {"epoch"})]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, restval=0)
        writer.writeheader()
        writer.writerows([*previous, row])


class MOCSTrainer(MOCSTrainerMixin, DetectionTrainer):
    """Boxes."""


class MOCSSegmentationTrainer(MOCSTrainerMixin, SegmentationTrainer):
    """Instance masks."""


class MOCSPoseTrainer(MOCSTrainerMixin, PoseTrainer):
    """Keypoints."""


def trainer_for(task: str):
    """Trainer class of a task name (``detect``, ``segment`` or ``pose``)."""
    return {"detect": MOCSTrainer, "segment": MOCSSegmentationTrainer, "pose": MOCSPoseTrainer}[task]


def export_released(weights: str | Path, output: str | Path) -> Path:
    """Write a checkpoint that the released package loads without MOCS (one hypothesis per anchor only)."""
    from .install import uninstall

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    for key in ("ema", "model"):
        if checkpoint.get(key) is not None:
            checkpoint[key] = uninstall(deepcopy(checkpoint[key]))
    torch.save(checkpoint, output)
    return Path(output)
