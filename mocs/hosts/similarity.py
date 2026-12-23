"""Similarity kernels on the training device.

Each kernel answers two questions about physical hypotheses ``(image b, anchor a)``: the detached similarity to every
object of the image, which feeds the feasibility graph and the gate, and the differentiable similarity to one given
object, which feeds the support hinge. The evaluator's own similarity is used for each task: box IoU, object keypoint
similarity, and mask IoU at prototype resolution. The detached values are computed in double precision like the
evaluator's, so a pair whose overlap lies exactly on a threshold is feasible there. Mixed precision does not enter:
a matrix product under autocast would count the pixels of two masks in 16 bits.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from typing import Protocol

import torch
from torch import Tensor

from ..losses import paired_iou


class Similarity(Protocol):
    """What the target builder and the hinge need from a task."""

    def matrix(self, b: Tensor, a: Tensor) -> Tensor:
        """Detached similarity ``(P, G)`` of hypotheses ``(b, a)`` to all objects of their image."""

    def paired(self, b: Tensor, a: Tensor, g: Tensor) -> Tensor:
        """Differentiable similarity ``(P,)`` of hypotheses ``(b, a)`` to objects ``g`` of their image."""


def precise(values: Tensor) -> Tensor:
    """Double precision. Apple's GPU backend has none and stays in single precision."""
    return values if values.device.type == "mps" else values.double()


class BoxSimilarity:
    """Box IoU. Boxes are ``(B, A, 4)`` and objects ``(B, G, 4)``, both ``x1 y1 x2 y2`` in pixels."""

    def __init__(self, boxes: Tensor, objects: Tensor) -> None:
        self.boxes, self.objects = boxes.float(), objects.float()

    def matrix(self, b: Tensor, a: Tensor) -> Tensor:
        return paired_iou(precise(self.boxes.detach()[b, a][:, None]), precise(self.objects[b]))

    def paired(self, b: Tensor, a: Tensor, g: Tensor) -> Tensor:
        return paired_iou(self.boxes[b, a], self.objects[b, g])


class KeypointSimilarity:
    """OKS with the evaluator's per-joint constants, ``exp(-d^2 / (2 s^2 (2 sigma_j)^2))`` averaged over labelled joints.

    An object without labelled joints or with zero area is ignored by the evaluator and reaches no hypothesis.
    """

    def __init__(self, keypoints: Tensor, objects: Tensor, area: Tensor, sigmas: Tensor, block: int = 4096) -> None:
        self.keypoints = keypoints.float()  # (B, A, K, 2) in pixels
        self.objects = objects.float()  # (B, G, K, 3) in pixels with a visibility flag
        self.area = area.float()  # (B, G)
        self.kappa2 = (2.0 * sigmas.float()) ** 2
        self.block = block

    def _oks(self, k: Tensor, objects: Tensor, area: Tensor) -> Tensor:
        visible = objects[..., 2] > 0
        d2 = (k - objects[..., :2]).pow(2).sum(-1)
        e = torch.exp(-d2 / (2.0 * area[..., None].clamp(min=1e-9) * self.kappa2)) * visible
        value = e.sum(-1) / visible.sum(-1).clamp(min=1)
        return torch.where(visible.any(-1) & (area > 0), value, torch.zeros_like(value))

    def matrix(self, b: Tensor, a: Tensor) -> Tensor:
        parts = [
            self._oks(precise(self.keypoints.detach()[bb, aa][:, None]), precise(self.objects[bb]), precise(self.area[bb]))
            for bb, aa in zip(b.split(self.block), a.split(self.block))
        ]
        return torch.cat(parts) if parts else precise(self.keypoints.new_zeros(0, self.objects.shape[1]))

    def paired(self, b: Tensor, a: Tensor, g: Tensor) -> Tensor:
        return self._oks(self.keypoints[b, a], self.objects[b, g], self.area[b, g])


def without_autocast(method):
    """Run a method of a kernel in the precision of its own tensors, whatever autocast surrounds the loss."""

    @wraps(method)
    def run(self, *args: Tensor) -> Tensor:
        device = self.objects.device.type
        with torch.autocast(device, enabled=False) if device in ("cuda", "cpu") else nullcontext():
            return method(self, *args)

    return run


class MaskSimilarity:
    """Mask IoU on the prototype grid.

    Feasibility uses hard masks (logit above zero, cropped to the predicted box, as the decoder does); the hinge uses the
    sigmoid mask as a differentiable surrogate.
    """

    def __init__(self, coefficients: Tensor, prototypes: Tensor, boxes: Tensor, scale: Tensor, objects: Tensor) -> None:
        self.coefficients = coefficients.float()  # (B, A, M)
        self.prototypes = prototypes.float()  # (B, M, h, w)
        self.boxes = boxes.float()  # (B, A, 4) in pixels
        self.scale = scale.float().view(-1)  # prototype pixels per image pixel, (B,)
        self.objects = objects.flatten(2).float()  # (B, G, h w)
        self.area = self.objects.sum(-1)

    def _inside(self, boxes: Tensor) -> Tensor:
        """Indicator of the box interior on the prototype grid, ``(P, h w)``."""
        h, w = self.prototypes.shape[-2:]
        x = torch.arange(w, device=boxes.device)[None, None, :]
        y = torch.arange(h, device=boxes.device)[None, :, None]
        x1, y1, x2, y2 = (v[:, None, None] for v in boxes.unbind(-1))
        return ((x >= x1) & (x < x2) & (y >= y1) & (y < y2)).flatten(1)

    @without_autocast
    def matrix(self, b: Tensor, a: Tensor) -> Tensor:
        out = precise(self.area.new_zeros(b.numel(), self.objects.shape[1]))
        for image in torch.unique(b).tolist():
            for rows in torch.nonzero(b == image).flatten().split(1024):
                logits = self.coefficients.detach()[image, a[rows]] @ self.prototypes[image].detach().flatten(1)
                hard = ((logits > 0) & self._inside(self.boxes.detach()[image, a[rows]] * self.scale[image])).float()
                overlap = precise(hard @ self.objects[image].T)  # whole numbers of pixels
                union = hard.sum(1, keepdim=True) + self.area[image][None, :] - overlap
                out[rows] = overlap / union.clamp(min=1.0)
        return out

    @without_autocast
    def paired(self, b: Tensor, a: Tensor, g: Tensor) -> Tensor:
        out = self.coefficients.new_zeros(b.numel())
        for image in torch.unique(b).tolist():
            rows = torch.nonzero(b == image).flatten()
            logits = self.coefficients[image, a[rows]] @ self.prototypes[image].flatten(1)
            soft = torch.sigmoid(logits) * self._inside(self.boxes.detach()[image, a[rows]] * self.scale[image])
            truth = self.objects[image, g[rows]]
            overlap = (soft * truth).sum(1)
            out = out.index_put((rows,), overlap / (soft.sum(1) + truth.sum(1) - overlap).clamp(min=1e-6))
        return out
