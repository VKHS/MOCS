"""The end-to-end heads of YOLO26 with scaled-gradient coupling and, for MOCS-2, a second hypothesis per anchor.

The released head reads detached neck features in its one-to-one branch. The mixin replaces the detach by a gradient
scaled with ``gamma``. For MOCS-2 it adds a copy of the last convolution of every output (box, class, and the
keypoint or mask branch): the second hypothesis shares all features with the first and costs one 1x1 convolution per
output and level. At inference the released top-K selection runs over the ``2N`` hypotheses; nothing else changes.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from ultralytics.nn.modules.head import Detect, Pose26, Segment26

from ...losses import scale_gradient

SECOND = "second_"
"""Prefix of the second hypothesis's entries in the prediction dictionary."""


class MOCSHead:
    """Mixin over a released YOLO26 head; every attribute it adds is prefixed with ``mocs_``."""

    mocs_gamma: float = 0.1

    # -- set-up ---------------------------------------------------------------------------------------------------
    def mocs_setup(self, gamma: float, second: bool) -> None:
        """Set the coupling and, if asked, create the second output layers as copies of the first ones."""
        self.mocs_gamma = gamma
        if second and not self.mocs_has_second:
            for name, layers in self.mocs_output_layers().items():
                setattr(self, f"mocs_{name}", nn.ModuleList(copy.deepcopy(layer) for layer in layers))

    def mocs_output_layers(self) -> dict[str, list[nn.Module]]:
        """Last convolution of every one-to-one output, per level."""
        return {
            "box": [branch[-1] for branch in self.one2one_cv2],
            "cls": [branch[-1] for branch in self.one2one_cv3],
        }

    @property
    def mocs_has_second(self) -> bool:
        return getattr(self, "mocs_box", None) is not None

    # -- forward --------------------------------------------------------------------------------------------------
    def forward(self, x: list[Tensor]):
        self.__dict__["_mocs_neck"] = x if self.training else None
        try:
            return super().forward(x)
        finally:
            self.__dict__["_mocs_neck"] = None

    def forward_head(self, x: list[Tensor], **branches: nn.Module) -> dict[str, Tensor]:
        """Predictions of one branch; the one-to-one branch gets the coupling and the second hypothesis."""
        box_head = branches.get("box_head")
        if box_head is None or box_head is not self.one2one_cv2:
            return super().forward_head(x, **branches)
        neck = self.__dict__.get("_mocs_neck")
        if neck is not None:
            x = [scale_gradient(level, self.mocs_gamma) for level in neck]
        if not self.mocs_has_second:
            return super().forward_head(x, **branches)
        first, second = self._mocs_pair(x, **branches)
        return {**first, "feats": x, **{SECOND + key: value for key, value in second.items()}}

    def _mocs_outputs(self, x: list[Tensor], branch: nn.ModuleList, second: nn.ModuleList) -> tuple[Tensor, Tensor]:
        """Both hypotheses of one output, computed on the shared features before its last convolution."""
        first_levels, second_levels = [], []
        for feature, layers, twin in zip(x, branch, second):
            shared = layers[:-1](feature)
            first_levels.append(layers[-1](shared).flatten(2))
            second_levels.append(twin(shared).flatten(2))
        return torch.cat(first_levels, 2), torch.cat(second_levels, 2)

    def _mocs_pair(self, x: list[Tensor], box_head, cls_head) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        boxes, boxes2 = self._mocs_outputs(x, box_head, self.mocs_box)
        scores, scores2 = self._mocs_outputs(x, cls_head, self.mocs_cls)
        return {"boxes": boxes, "scores": scores}, {"boxes": boxes2, "scores": scores2}

    # -- inference ------------------------------------------------------------------------------------------------
    def _inference(self, x: dict[str, Tensor]) -> Tensor:
        """Decode the hypotheses of one branch; the second ones are appended along the anchor axis."""
        decoded = super()._inference(x)
        if SECOND + "scores" not in x:
            return decoded
        return torch.cat([decoded, super()._inference(second_view(x))], dim=2)

    def fuse(self) -> None:
        """Keep one branch for inference; the second hypothesis stays only with the one-to-one branch."""
        end2end = self.end2end
        super().fuse()
        if not end2end:
            for name in [n for n in self._modules if n.startswith("mocs_")]:
                setattr(self, name, None)


def second_view(predictions: dict[str, Tensor]) -> dict[str, Tensor]:
    """The prediction dictionary as seen by the second hypotheses: same features and prototypes, their own outputs."""
    replaced = {key[len(SECOND) :]: value for key, value in predictions.items() if key.startswith(SECOND)}
    shared = {key: value for key, value in predictions.items() if not key.startswith(SECOND)}
    return {**shared, **replaced}


class MOCSDetect(MOCSHead, Detect):
    """Box head."""


class MOCSSegment26(MOCSHead, Segment26):
    """Mask head: the second hypothesis has its own box, logit and prototype coefficients."""

    def mocs_output_layers(self) -> dict[str, list[nn.Module]]:
        return {**super().mocs_output_layers(), "mask": [branch[-1] for branch in self.one2one_cv4]}

    def _mocs_pair(self, x, box_head, cls_head, mask_head):
        first, second = super()._mocs_pair(x, box_head, cls_head)
        first["mask_coefficient"], second["mask_coefficient"] = self._mocs_outputs(x, mask_head, self.mocs_mask)
        return first, second


class MOCSPose26(MOCSHead, Pose26):
    """Keypoint head: the second hypothesis has its own box, logit and keypoint set (with its scales in training)."""

    def mocs_output_layers(self) -> dict[str, list[nn.Module]]:
        return {
            **super().mocs_output_layers(),
            "kpts": list(self.one2one_cv4_kpts),
            "sigma": list(self.one2one_cv4_sigma),
        }

    def _mocs_pair(self, x, box_head, cls_head, pose_head, kpts_head, kpts_sigma_head):
        first, second = super()._mocs_pair(x, box_head, cls_head)
        shared = [branch(level) for branch, level in zip(pose_head, x)]
        gather = lambda layers: torch.cat([layer(f).flatten(2) for layer, f in zip(layers, shared)], 2)  # noqa: E731
        first["kpts"], second["kpts"] = gather(kpts_head), gather(self.mocs_kpts)
        if self.training:
            first["kpts_sigma"], second["kpts_sigma"] = gather(kpts_sigma_head), gather(self.mocs_sigma)
        return first, second


HEADS = {Detect: MOCSDetect, Segment26: MOCSSegment26, Pose26: MOCSPose26}
"""Released head class to its MOCS counterpart."""
