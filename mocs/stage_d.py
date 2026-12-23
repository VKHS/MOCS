"""Stage D (optional): a set scorer on RoI features teaches the head per-threshold probabilities.

The teacher sees more evidence per box than the head: multi-level RoI-aligned neck features, the box geometry, the
native logit and the class, processed jointly for all admitted hypotheses of an image by a one-pass set transformer. It
is trained on the frozen lists of a MOCS model toward the per-threshold indicators of the self-consistent target. The
head then continues for a few epochs with its levels mixed one to one with the teacher's expected levels, and the
teacher is discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import roi_align

from .core.profile import Profile
from .losses import list_mle


@dataclass
class HypothesisList:
    """Admitted hypotheses of a batch in one flat list."""

    image: Tensor
    boxes: Tensor
    """``(P, 4)`` in input pixels."""
    cls: Tensor
    logit: Tensor


class RoITokens(nn.Module):
    """One token per hypothesis from RoI-aligned features of every neck level, geometry, native logit and class."""

    def __init__(self, channels: list[int], strides: list[int], classes: int, width: int = 256, pool: int = 7) -> None:
        super().__init__()
        self.strides, self.pool = strides, pool
        self.reduce = nn.ModuleList(nn.Conv2d(c, 32, 1) for c in channels)
        self.visual = nn.Sequential(nn.Linear(32 * len(channels) * pool * pool, width), nn.LayerNorm(width), nn.GELU())
        self.geometry = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.category = nn.Embedding(classes, width)

    def forward(self, features: list[Tensor], hypotheses: HypothesisList, size: tuple[int, int]) -> Tensor:
        rois = torch.cat([hypotheses.image[:, None].to(hypotheses.boxes), hypotheses.boxes], 1)
        crops = [
            roi_align(layer(f), rois, self.pool, 1.0 / stride, sampling_ratio=2, aligned=True)
            for layer, f, stride in zip(self.reduce, features, self.strides)
        ]
        height, width = size
        x1, y1, x2, y2 = hypotheses.boxes.unbind(1)
        w, h = (x2 - x1).clamp(min=1.0), (y2 - y1).clamp(min=1.0)
        shape = torch.stack(
            [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (w / width).log(), (h / height).log(), (w / h).log(),
             hypotheses.logit.clamp(-12, 12) / 6], 1,
        )  # fmt: skip
        return self.visual(torch.cat(crops, 1).flatten(1)) + self.geometry(shape) + self.category(hypotheses.cls)


class SetScorer(nn.Module):
    """One-pass set transformer over the hypotheses of every image; ``k`` logits per hypothesis, one per threshold."""

    def __init__(self, channels: list[int], strides: list[int], classes: int, k: int, width: int = 256, blocks: int = 2) -> None:
        super().__init__()
        self.tokens = RoITokens(channels, strides, classes, width)
        layer = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, k))

    def forward(self, features: list[Tensor], hypotheses: HypothesisList, size: tuple[int, int]) -> Tensor:
        tokens = self.tokens(features, hypotheses, size)
        if not tokens.shape[0]:
            return tokens.new_zeros(0, self.head[-1].out_features)
        padded, mask, position = pad_by_image(tokens, hypotheses.image)
        mixed = self.blocks(padded, src_key_padding_mask=mask)
        return self.head(mixed[hypotheses.image, position])


def pad_by_image(tokens: Tensor, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Pad flat tokens to ``(B, N, D)``; also the padding mask and the slot of every token."""
    batch = int(image.max()) + 1
    counts = torch.bincount(image, minlength=batch)
    order = torch.argsort(image, stable=True)
    start = torch.cumsum(counts, 0) - counts
    position = torch.empty_like(image)
    position[order] = torch.arange(image.numel(), device=image.device) - start[image[order]]
    padded = tokens.new_zeros(batch, int(counts.max()), tokens.shape[1])
    padded[image, position] = tokens
    mask = torch.arange(padded.shape[1], device=image.device)[None, :] >= counts[:, None]
    mask[counts == 0, 0] = False  # an all-masked row would produce NaN
    return padded, mask, position


def scorer_loss(logits: Tensor, depth: Tensor, image: Tensor, profile: Profile) -> Tensor:
    """Per-threshold cross-entropy to basis membership plus the list likelihood of the levels inside each image."""
    steps = torch.arange(1, profile.k + 1, device=depth.device)
    omega = torch.as_tensor(profile.omega, dtype=logits.dtype, device=logits.device)
    member = (depth[:, None] >= steps).to(logits.dtype)
    bce = (F.binary_cross_entropy_with_logits(logits, member, reduction="none") * omega).sum()
    level = (member * omega).sum(1)
    return bce / level.sum().clamp(min=1.0) + list_mle(expected_level(logits, profile, as_logit=True), level, image)


def expected_level(logits: Tensor, profile: Profile, as_logit: bool = False) -> Tensor:
    """``sum_u w_u q_u``, the level the teacher expects, optionally as a logit."""
    omega = torch.as_tensor(profile.omega, dtype=logits.dtype, device=logits.device)
    level = (logits.sigmoid() * omega).sum(1)
    return torch.logit(level, 1e-6) if as_logit else level


def mix_levels(level: Tensor, teacher: Tensor, share: float = 0.5) -> Tensor:
    """Mixed target ``(1 - s) T + s sum_u w_u q_u``. Cross-entropy is affine in the target, so mixing targets is mixing losses."""
    return (1.0 - share) * level + share * teacher.to(level)


class Teacher(nn.Module):
    """A frozen detector that supplies neck features and the scorer trained on them."""

    def __init__(self, detector: nn.Module, scorer: SetScorer, profile: Profile) -> None:
        super().__init__()
        self.detector, self.scorer, self.profile = detector, scorer, profile
        for p in self.detector.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "Teacher":
        super().train(mode)
        self.detector.eval()
        return self

    @torch.no_grad()
    def features(self, images: Tensor) -> list[Tensor]:
        """Inputs of the detection head of the frozen detector."""
        seen: list[list[Tensor]] = []
        handle = self.detector.model[-1].register_forward_pre_hook(lambda _, inputs: seen.append(list(inputs[0])))
        try:
            self.detector(images)
        finally:
            handle.remove()
        return seen[0]

    @torch.no_grad()
    def levels(self, images: Tensor, hypotheses: HypothesisList) -> Tensor:
        """Expected level of every hypothesis."""
        logits = self.scorer(self.features(images), hypotheses, tuple(images.shape[-2:]))
        return expected_level(logits.float(), self.profile)
