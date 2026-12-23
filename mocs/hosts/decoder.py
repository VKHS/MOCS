"""MOCS for decoder-based end-to-end detectors (D-FINE, DEIM, DINO, DDQ, Deformable DETR and their relatives).

Such a detector already lets its loss reach the decoder, so there is no coupling to set. The criterion below replaces
the classification loss of the final decoder layer and returns the query-object pairs on which the host evaluates its
own box and distillation losses. Auxiliary layers and denoising queries keep the host's losses. With
``regress_carriers=False`` only the classification target changes and the host's Hungarian pairs are returned as they are.

    criterion = DecoderCriterion(MOCSConfig())
    out = criterion(logits, boxes, targets, indices)        # final layer, boxes as normalized (cx, cy, w, h)
    loss = out.classification + out.hinge + host_box_losses(boxes, targets, out.indices)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import MOCSConfig
from ..losses import LevelMemory, level_cross_entropy, list_mle, paired_iou, pooled_level_sorting, support_hinge
from .builder import BatchTargets, HostAssignment, Objects, TargetBuilder
from .similarity import BoxSimilarity

Indices = list[tuple[Tensor, Tensor]]
"""Per image, matched query indices and object indices, as returned by the usual Hungarian matchers."""


@dataclass
class DecoderLoss:
    """Terms of the final decoder layer."""

    classification: Tensor
    """Level cross-entropy plus the weighted sorting term, normalized by the target mass."""
    hinge: Tensor
    """Weighted support hinge, normalized by the target mass."""
    indices: Indices
    """Query-object pairs for the host's box losses."""
    weight: list[Tensor]
    """Effective target of every returned pair, for hosts that weight their box losses."""
    second_indices: Indices | None
    """Destinations of the second boxes under MOCS-2."""
    normalizer: Tensor
    targets: BatchTargets


def to_corners(boxes: Tensor) -> Tensor:
    """``(cx, cy, w, h)`` to ``(x1, y1, x2, y2)``."""
    centre, size = boxes[..., :2], boxes[..., 2:]
    return torch.cat([centre - size / 2, centre + size / 2], -1)


class DecoderCriterion:
    """Effective targets and losses for the queries of a final decoder layer."""

    def __init__(self, config: MOCSConfig) -> None:
        self.config = config
        self.builder = TargetBuilder(config)
        self.memory = LevelMemory(config.memory if config.sorting == "pooled" else 0)
        self.stats: Counter = Counter()

    def __call__(
        self, logits: Tensor, boxes: Tensor, targets: list[dict[str, Tensor]], indices: Indices,
        quality: Tensor | None = None, logits2: Tensor | None = None, boxes2: Tensor | None = None,
    ) -> DecoderLoss:  # fmt: skip
        """``logits`` are ``(B, Q, C)`` and ``boxes`` ``(B, Q, 4)``; ``targets`` carry ``labels`` and ``boxes`` per image.

        ``quality`` is the host's classification target ``(B, Q)`` of its matched queries; the IoU of the pair by default.
        """
        cfg = self.config
        batch, queries, classes = logits.shape
        size = max((len(t["labels"]) for t in targets), default=0)
        labels = torch.zeros(batch, size, dtype=torch.long, device=logits.device)
        valid = torch.zeros(batch, size, dtype=torch.bool, device=logits.device)
        objects = torch.zeros(batch, size, 4, device=logits.device)
        for x, t in enumerate(targets):
            n = len(t["labels"])
            labels[x, :n], valid[x, :n], objects[x, :n] = t["labels"], True, to_corners(t["boxes"].float())
        corners = to_corners(boxes.float())
        kernels = [BoxSimilarity(corners, objects)]
        host = self._host(corners.detach(), labels, objects, indices, quality, (batch, queries, classes))
        second = ()
        if cfg.has_second and logits2 is not None:
            kernels.append(BoxSimilarity(to_corners(boxes2.float()), objects))
            second = (logits2, kernels[1])
        built = self.builder(logits, host, Objects(labels, valid), kernels[0], *second)
        self.stats.update(built.stats)

        normalizer = built.mass.sum().clamp(min=1.0)
        classification = level_cross_entropy(logits, built.target, normalizer)
        if second:
            classification = classification + level_cross_entropy(logits2, built.target2, normalizer)
        classification = classification + self._sorting(logits, logits2 if second else None, built)
        b, q, j, g = built.hinge.unbind(1)
        u, omega = (torch.as_tensor(v, dtype=torch.float32, device=logits.device) for v in (cfg.omega.u, cfg.omega.omega))
        hinge = support_hinge(kernels[0].paired(b, q, g), u[j - 1], omega[j - 1], cfg.hinge_margin)
        pairs = self._split(built.regress, batch) if cfg.regress_carriers else indices
        weight = [built.target[x, q].amax(-1) for x, (q, _) in enumerate(pairs)]
        return DecoderLoss(
            classification, cfg.hinge_weight * hinge / normalizer, pairs, weight,
            self._split(built.regress2, batch) if second else None, normalizer, built,
        )  # fmt: skip

    def _host(self, corners, labels, objects, indices, quality, shape) -> HostAssignment:
        """The Hungarian assignment as the host's positives, with its target on the assigned class."""
        batch, queries, classes = shape
        positive = torch.zeros(batch, queries, dtype=torch.bool, device=corners.device)
        partner = torch.zeros(batch, queries, dtype=torch.long, device=corners.device)
        target = torch.zeros(batch, queries, classes, device=corners.device)
        for x, (q, g) in enumerate(indices):
            q, g = q.to(corners.device).long(), g.to(corners.device).long()
            positive[x, q], partner[x, q] = True, g
            value = paired_iou(corners[x, q], objects[x, g]) if quality is None else quality[x, q].detach().float()
            target[x, q, labels[x, g]] = value
        return HostAssignment(positive, partner, target)

    def _sorting(self, logits: Tensor, logits2: Tensor | None, built: BatchTargets) -> Tensor:
        cfg = self.config
        b, q, c, slot = built.pairs.unbind(1)
        if cfg.sorting == "none" or not b.numel():
            return logits.sum() * 0.0
        z = logits[b, q, c]
        if logits2 is not None:
            z = torch.where(slot == 0, z, logits2[b, q, c])
        within = b * logits.shape[2] + c
        if cfg.sorting == "listmle":
            return cfg.sort_weight * list_mle(z, built.level, within)
        pooled = cfg.sorting == "pooled"
        return cfg.sort_weight * pooled_level_sorting(
            z, built.level, c if pooled else within, self.memory if pooled else None,
            cfg.sort_width, cfg.background_ratio, update=z.requires_grad,
        )  # fmt: skip

    @staticmethod
    def _split(rows: Tensor, batch: int) -> Indices:
        """Rows ``(b, q, g)`` as one ``(queries, objects)`` pair per image."""
        return [(rows[rows[:, 0] == x, 1], rows[rows[:, 0] == x, 2]) for x in range(batch)]
