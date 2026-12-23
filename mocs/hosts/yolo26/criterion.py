"""The MOCS criterion of YOLO26's one-to-one head, for boxes, keypoints and masks.

The released loss runs first, which yields the host's assignment and its quality target. The mixin then builds the
effective target, replaces the classification loss by the level cross-entropy with pooled sorting, and points every
regression term at the carriers' partners. The task losses of the released criterion (keypoints, masks) read the
returned partners, so they follow the chain without further changes. The one-to-many branch keeps its released loss.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from ultralytics.utils.loss import E2ELoss, PoseLoss26, SegmentLoss26, interpolate_bilinear, v8DetectionLoss

from ...config import MOCSConfig
from ...losses import LevelMemory, list_mle, pooled_level_sorting, support_hinge
from ...stage_d import HypothesisList, mix_levels
from ..builder import BatchTargets, HostAssignment, Objects, TargetBuilder
from ..similarity import BoxSimilarity, KeypointSimilarity, MaskSimilarity, Similarity
from .head import second_view


class RecordingAssigner:
    """Pass-through around the released assigner that keeps its last inputs and outputs."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.objects: tuple[Tensor, Tensor, Tensor] | None = None
        self.result: tuple[Tensor, ...] | None = None
        self.extra: dict[str, Any] = {}

    def __call__(self, scores, boxes, anchors, labels, objects, valid, **extra):
        self.result = self.inner(scores, boxes, anchors, labels, objects, valid, **extra)
        self.objects, self.extra = (labels, objects, valid), extra
        return self.result


class MOCSLoss:
    """Mixin over a released YOLO26 loss of the one-to-one branch."""

    def mocs_setup(self, config: MOCSConfig) -> None:
        self.mocs = config
        self.assigner = RecordingAssigner(self.assigner)
        self.mocs_builder = TargetBuilder(config)
        self.mocs_memory = LevelMemory(config.memory if config.sorting == "pooled" else 0)
        self.mocs_stats: Counter = Counter()
        self.mocs_targets: BatchTargets | None = None
        self.mocs_teacher = None
        profile = config.omega
        self.mocs_u = torch.as_tensor(profile.u, dtype=torch.float32, device=self.device)
        self.mocs_omega = torch.as_tensor(profile.omega, dtype=torch.float32, device=self.device)

    # -- task hooks -----------------------------------------------------------------------------------------------
    def mocs_similarity(self, preds: dict[str, Tensor], boxes: Tensor, anchors: Tensor, strides: Tensor) -> Similarity:
        """Similarity kernel of the task; ``boxes`` are the decoded boxes in pixels."""
        return BoxSimilarity(boxes, self.assigner.objects[1])

    # -- the loss -------------------------------------------------------------------------------------------------
    def get_assigned_targets_and_loss(self, preds: dict[str, Tensor], batch: dict[str, Any], **assign_kwargs) -> tuple:
        """Box, classification and distance losses toward the effective target, with the partners they use."""
        assigned, loss, items = super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        self.mocs_targets = None
        if self.mocs.target == "control":
            return assigned, loss, items
        fg, partner, _, anchors, strides = assigned
        labels, objects, valid = self.assigner.objects
        views = [preds] + ([second_view(preds)] if self.mocs.has_second and "second_scores" in preds else [])
        scores = [view["scores"].permute(0, 2, 1) for view in views]
        # Under mixed precision the network returns 16-bit numbers, and decoding in 16 bits would round a coordinate beyond
        # 512 pixels to half a pixel. The ladder has steps of 0.05, so boxes are decoded in single precision.
        distances = [view["boxes"].permute(0, 2, 1).contiguous().float() for view in views]
        anchors, strides = anchors.float(), strides.float()
        grid_boxes = [self.bbox_decode(anchors, d) for d in distances]
        kernels = [self.mocs_similarity(v, g * strides, anchors, strides) for v, g in zip(views, grid_boxes)]

        host = HostAssignment(fg.bool(), partner.long(), self.assigner.result[2])
        targets = self.mocs_builder(
            scores[0], host, Objects(labels[..., 0].long(), valid[..., 0].bool()), kernels[0],
            *((scores[1], kernels[1]) if len(views) == 2 else ()),
        )  # fmt: skip
        self.mocs_targets = targets
        self.mocs_stats.update(targets.stats)
        goals = [targets.target, targets.target2][: len(views)]
        if self.mocs.teacher:
            goals = self._distill(goals, targets, batch["img"], [g.detach() * strides for g in grid_boxes], scores)

        size = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]
        normalizer = targets.mass.sum().clamp(min=1.0)
        new = torch.zeros_like(loss)
        new[1] = (self._classification(scores, goals) + self._sorting(scores, targets)) * self.hyp.cls
        if self.mocs.regress_carriers:
            fg, partner = self._partners(targets.regress, fg.shape)
            goal = self._object_boxes(partner, objects)
            iou, distance = self.bbox_loss(
                distances[0], grid_boxes[0], anchors, goal / strides, targets.target, normalizer, fg, size, strides
            )
            iou = iou + self.mocs.hinge_weight * self._hinge(kernels[0], targets) / normalizer
            assigned = (fg, partner, goal, anchors, strides)
        else:  # the host's own regression
            iou, distance = loss[0] / self.hyp.box, loss[2] / self.hyp.dfl
        if len(views) == 2:
            fg2, partner2 = self._partners(targets.regress2, fg.shape)
            count = fg2.sum().clamp(min=1)
            iou2, distance2 = self.bbox_loss(
                distances[1], grid_boxes[1], anchors, self._object_boxes(partner2, objects) / strides,
                fg2[..., None].float(), count, fg2, size, strides,
            )  # fmt: skip
            iou, distance = iou + self.mocs.second_box_weight * iou2, distance + self.mocs.second_box_weight * distance2
        new[0], new[2] = iou * self.hyp.box, distance * self.hyp.dfl
        return assigned, new, dict(zip(items, new.detach()))

    # -- terms ----------------------------------------------------------------------------------------------------
    def _distill(
        self, goals: list[Tensor], targets: BatchTargets, images: Tensor, boxes: list[Tensor], scores: list[Tensor]
    ) -> list[Tensor]:
        """Stage D: cross-entropy targets with the levels of the admitted pairs mixed with the teacher's expected levels.

        Sorting, box losses and hinge keep the levels of the matching target.
        """
        from .teach import load_teacher

        if self.mocs_teacher is None:
            self.mocs_teacher = load_teacher(self.mocs.teacher, self.device)
        b, a, c, slot = targets.pairs.unbind(1)
        mixed = []
        for s, goal in enumerate(goals):
            goal, mine = goal.clone(), slot == s
            if mine.any():
                index = (b[mine], a[mine], c[mine])
                listed = HypothesisList(index[0], boxes[s][index[0], index[1]], index[2], scores[s][index].detach().float())
                goal[index] = mix_levels(targets.level[mine], self.mocs_teacher.levels(images, listed), self.mocs.teacher_share)
            mixed.append(goal)
        return mixed

    def _classification(self, scores: list[Tensor], goals: list[Tensor]) -> Tensor:
        """Cross-entropy to the targets over all pairs of both hypotheses, divided by the target mass."""
        total = scores[0].new_zeros(scores[0].shape[0], dtype=torch.float32)
        mass = torch.zeros_like(total)
        for logits, goal in zip(scores, goals):
            loss = F.binary_cross_entropy_with_logits(logits.float(), goal, reduction="none")
            if self.class_weights is not None:
                loss = loss * self.class_weights
            total, mass = total + loss.flatten(1).sum(1), mass + goal.flatten(1).sum(1)
        if self.mocs.normalizer == "image":
            return (total / mass.clamp(min=1.0)).mean()
        return total.sum() / mass.sum().clamp(min=1.0)

    def _sorting(self, scores: list[Tensor], targets: BatchTargets) -> Tensor:
        """Weighted sorting term over the admitted pairs of the batch."""
        cfg = self.mocs
        b, a, c, slot = targets.pairs.unbind(1)
        if cfg.sorting == "none" or not b.numel():
            return scores[0].sum() * 0.0
        logits = scores[0][b, a, c]
        if len(scores) == 2:
            logits = torch.where(slot == 0, logits, scores[1][b, a, c])
        within = b * scores[0].shape[2] + c
        if cfg.sorting == "listmle":
            return cfg.sort_weight * list_mle(logits, targets.level, within)
        pooled = cfg.sorting == "pooled"
        return cfg.sort_weight * pooled_level_sorting(
            logits, targets.level, c if pooled else within, self.mocs_memory if pooled else None,
            cfg.sort_width, cfg.background_ratio, update=logits.requires_grad,
        )  # fmt: skip

    def _hinge(self, kernel: Similarity, targets: BatchTargets) -> Tensor:
        """Hinge that keeps every carrier feasible for the objects lower thresholds need it to hold."""
        b, a, j, g = targets.hinge.unbind(1)
        if not b.numel() or self.mocs.hinge_weight == 0:
            return targets.level.new_zeros(())
        return support_hinge(kernel.paired(b, a, g), self.mocs_u[j - 1], self.mocs_omega[j - 1], self.mocs.hinge_margin)

    # -- index helpers --------------------------------------------------------------------------------------------
    def _partners(self, rows: Tensor, shape: torch.Size) -> tuple[Tensor, Tensor]:
        """Foreground mask and object index per anchor from rows ``(b, a, g)``."""
        fg = torch.zeros(shape, dtype=torch.bool, device=self.device)
        partner = torch.zeros(shape, dtype=torch.long, device=self.device)
        fg[rows[:, 0], rows[:, 1]] = True
        partner[rows[:, 0], rows[:, 1]] = rows[:, 2]
        return fg, partner

    @staticmethod
    def _object_boxes(partner: Tensor, objects: Tensor) -> Tensor:
        """Box of the partner of every anchor, in pixels."""
        if not objects.shape[1]:
            return objects.new_zeros(*partner.shape, 4)
        return objects.gather(1, partner[..., None].expand(-1, -1, 4))


class MOCSDetectionLoss(MOCSLoss, v8DetectionLoss):
    """Boxes."""


class MOCSSegmentLoss(MOCSLoss, SegmentLoss26):
    """Masks: feasibility on hard masks at prototype resolution, partners for the released mask loss."""

    def mocs_similarity(self, preds, boxes, anchors, strides):
        extra = self.assigner.extra
        coefficients = preds["mask_coefficient"].permute(0, 2, 1)
        return MaskSimilarity(coefficients, extra["proto"], boxes, extra["mask_scale"], extra["gt_masks"])

    def loss(self, preds, batch):
        total, items = super().loss(preds, batch)
        targets = self.mocs_targets
        if targets is None or targets.regress2 is None:
            return total, items
        view = second_view(preds)
        coefficients = view["mask_coefficient"].permute(0, 2, 1).contiguous()
        if not targets.regress2.shape[0]:  # keep the second layers in the graph for distributed training
            return total + 0.0 * coefficients.sum(), items
        proto = view["proto"][0] if isinstance(view["proto"], tuple) else view["proto"]
        masks = batch["masks"].to(self.device).float()
        if tuple(masks.shape[-2:]) != tuple(proto.shape[-2:]):
            proto = interpolate_bilinear(proto, masks.shape[-2:])
        fg, partner = self._partners(targets.regress2, coefficients.shape[:2])
        size = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=coefficients.dtype) * self.stride[0]
        second = self.calculate_segmentation_loss(
            fg, masks, partner, self._object_boxes(partner, self.assigner.objects[1]),
            batch["batch_idx"].view(-1, 1), proto, coefficients, size,
        )  # fmt: skip
        total = total.clone()
        total[1] = total[1] + self.mocs.second_box_weight * second * self.hyp.box * coefficients.shape[0]
        return total, items


class MOCSPoseLoss(MOCSLoss, PoseLoss26):
    """Keypoints: feasibility by OKS, partners for the released keypoint losses."""

    def _keypoints(self, preds: dict[str, Tensor], anchors: Tensor) -> Tensor:
        """Decoded keypoints on the feature grid in single precision, with their scales when the head predicts them."""
        shape = (preds["kpts"].shape[0], -1, *self.kpt_shape)
        keypoints = preds["kpts"].permute(0, 2, 1).contiguous().view(shape).float()
        if self.rle_loss is not None and preds.get("kpts_sigma") is not None:
            sigma = preds["kpts_sigma"].permute(0, 2, 1).contiguous().view(shape[0], -1, self.kpt_shape[0], 2).float()
            keypoints = torch.cat([keypoints, sigma], -1)
        return self.kpts_decode(anchors, keypoints)

    def mocs_similarity(self, preds, boxes, anchors, strides):
        objects = self.assigner.objects[1]
        side = (objects[..., 2:] - objects[..., :2]).clamp(min=0)
        keypoints = self._keypoints(preds, anchors)[..., :2] * strides[:, None]
        # the scale of the released validator: 0.53 times the box area
        return KeypointSimilarity(keypoints, self.assigner.extra["gt_kpts"], 0.53 * side.prod(-1), self.keypoint_loss.sigmas)

    def loss(self, preds, batch):
        total, items = super().loss(preds, batch)
        targets = self.mocs_targets
        if targets is None or targets.regress2 is None:
            return total, items
        view = second_view(preds)
        anchors, strides = self._cached_anchors(preds["feats"])
        keypoints = self._keypoints(view, anchors)
        if not targets.regress2.shape[0]:  # keep the second layers in the graph for distributed training
            return total + 0.0 * keypoints.sum(), items
        fg, partner = self._partners(targets.regress2, keypoints.shape[:2])
        terms = self.calculate_keypoints_loss(
            fg, partner, self.assigner.extra["gt_kpts"], strides,
            self._object_boxes(partner, self.assigner.objects[1]), keypoints,
        )  # fmt: skip
        gains = [self.hyp.pose, self.hyp.kobj] + ([self.hyp.rle] if self.rle_loss is not None else [])
        total = total.clone()
        for slot, term, gain in zip((1, 2, 5), terms, gains):
            total[slot] = total[slot] + self.mocs.second_box_weight * term * gain * keypoints.shape[0]
        return total, items


class MOCSEndToEndLoss(E2ELoss):
    """The released schedule of the two branches with the MOCS loss on the one-to-one branch."""

    def __init__(self, model, released, trained, config: MOCSConfig) -> None:
        super().__init__(model, released)
        self.one2one = trained(model, tal_topk=7, tal_topk2=1)
        self.one2one.mocs_setup(config)

    @property
    def stats(self) -> Counter:
        """Counts of the target construction since the last reset."""
        return self.one2one.mocs_stats
