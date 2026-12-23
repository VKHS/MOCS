"""Training losses: level cross-entropy, pooled level sorting with memory, the support hinge and gradient coupling."""

from __future__ import annotations

from collections import deque

import torch
import torch.nn.functional as F
from torch import Tensor

EQUAL_LEVELS = 1e-6
"""Two targets closer than this are the same level and stay unordered."""


# -- coupling --------------------------------------------------------------------------------------------------------
def scale_gradient(x: Tensor, gamma: float) -> Tensor:
    """``gamma x + (1 - gamma) sg(x)``: the value of ``x`` bit for bit, with its backward gradient scaled by ``gamma``.

    ``gamma = 0`` is the detach of the released head and ``gamma = 1`` leaves the graph unchanged.
    """
    if gamma == 0:
        return x.detach()
    if gamma == 1 or not x.requires_grad:
        return x
    return x.detach() + gamma * (x - x.detach())


# -- classification ----------------------------------------------------------------------------------------------------
def level_cross_entropy(logits: Tensor, target: Tensor, normalizer: Tensor | float) -> Tensor:
    """Cross-entropy to the levels over all anchor-class pairs, divided by the target mass.

    Cross-entropy is affine in its target, so one logit trained toward ``T = sum_u w_u y_u`` receives exactly the
    profile-weighted sum of the cross-entropies to the per-threshold indicators ``y_u``.
    """
    return F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="sum") / normalizer


class _PairwiseSorting(torch.autograd.Function):
    """Value and gradient of the sorting error, accumulated over blocks of positives without storing the pair matrix."""

    @staticmethod
    def forward(ctx, z, level, group, positives, z_memory, level_memory, group_memory, kappa, block):
        batch = z.numel()
        z_all = torch.cat([z, z_memory])
        level_all = torch.cat([level, level_memory])
        group_all = torch.cat([group, group_memory])
        remembered = torch.arange(z_all.numel(), device=z.device) >= batch
        value = z.new_zeros(())
        gradient = torch.zeros_like(z_all)
        used = 0
        for rows in positives.split(block):
            gap = level_all[rows, None] - level_all[None, :]
            same = group_all[rows, None] == group_all[None, :]
            lower = torch.where(same & (gap > EQUAL_LEVELS), gap, 0.0)
            higher = torch.where(same & (gap < -EQUAL_LEVELS) & remembered[None, :], -gap, 0.0)
            weight = lower.sum(1) + higher.sum(1)
            active = weight > 0
            used += int(active.sum())
            step = torch.sigmoid((z_all[None, :] - z_all[rows, None]) / kappa)
            scale = torch.where(active, 1.0 / weight.clamp(min=1e-12), 0.0)[:, None]
            value = value + ((lower * step + higher * (1.0 - step)) * scale).sum()
            slope = (lower - higher) * step * (1.0 - step) / kappa * scale
            gradient += slope.sum(0)
            gradient.index_add_(0, rows, -slope.sum(1))
        count = max(used, 1)
        ctx.save_for_backward(gradient[:batch] / count)
        return value / count

    @staticmethod
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        return (upstream * gradient, *([None] * 8))


class LevelMemory:
    """Detached logits, levels and categories of the hypotheses sorted in the last ``size`` iterations."""

    def __init__(self, size: int = 8) -> None:
        self.size = size
        self._queue: deque[tuple[Tensor, Tensor, Tensor]] = deque(maxlen=size) if size else deque(maxlen=0)

    def read(self, like: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if not self._queue:
            empty = like.new_zeros(0)
            return empty, empty, torch.zeros(0, dtype=torch.long, device=like.device)
        logits, levels, groups = zip(*self._queue)
        return torch.cat(logits).to(like), torch.cat(levels).to(like), torch.cat(groups).to(like.device)

    def write(self, logits: Tensor, levels: Tensor, groups: Tensor) -> None:
        if self.size:
            self._queue.append((logits.detach().float(), levels.detach().float(), groups.detach()))

    def clear(self) -> None:
        self._queue.clear()

    def __len__(self) -> int:
        return len(self._queue)


def sample_background(logits: Tensor, level: Tensor, group: Tensor, ratio: int) -> Tensor:
    """Indices of up to ``ratio`` background hypotheses per positive in every group, the highest scored first."""
    background = torch.nonzero(level <= 0).flatten()
    if ratio == 0 or not background.numel():
        return background[:0]
    n_groups = int(group.max()) + 1
    quota = ratio * torch.bincount(group[level > 0], minlength=n_groups)
    order = background[torch.argsort(logits[background], descending=True, stable=True)]
    order = order[torch.argsort(group[order], stable=True)]
    counts = torch.bincount(group[order], minlength=n_groups)
    start = torch.cumsum(counts, 0) - counts
    position = torch.arange(order.numel(), device=order.device) - start[group[order]]
    return order[position < quota[group[order]]]


def pooled_level_sorting(
    logits: Tensor,
    level: Tensor,
    group: Tensor,
    memory: LevelMemory | None = None,
    kappa: float = 0.5,
    ratio: int = 4,
    update: bool = True,
    block: int = 256,
) -> Tensor:
    """Sorting error over levels, pooled across the images of a batch and the level memory.

    For a positive ``i`` of a category, inversions below lower-level hypotheses of the batch, the sampled background and
    the memory are averaged with the level gaps as weights, together with its inversions above higher-level memory
    entries. Pairs of equal level carry no weight. Inside the batch both members of a pair receive gradient; memory
    entries are constants. ``group`` is the category index, or an (image, category) index for within-image sorting.
    """
    logits, level = logits.float(), level.float()
    positive = torch.nonzero(level > 0).flatten()
    if not positive.numel():
        return logits.sum() * 0.0
    chosen = torch.cat([positive, sample_background(logits.detach(), level, group, ratio)])
    z, t, g = logits[chosen], level[chosen].detach(), group[chosen]
    if memory is None:
        empty = z.new_zeros(0).detach()
        remembered = (empty, empty, g[:0])
    else:
        remembered = memory.read(z.detach())
    rows = torch.arange(positive.numel(), device=z.device)
    value = _PairwiseSorting.apply(z, t, g, rows, *remembered, kappa, block)
    if memory is not None and update:
        memory.write(z, t, g)
    return value


def list_mle(logits: Tensor, level: Tensor, group: Tensor) -> Tensor:
    """Plackett-Luce likelihood of the order of levels inside each group, averaged over groups (ablation rows)."""
    total, count = logits.sum() * 0.0, 0
    for g in torch.unique(group[level > 0]):
        inside = group == g
        z = logits[inside].float()[torch.argsort(level[inside], descending=True, stable=True)]
        n = int((level[inside] > 0).sum())
        tail = torch.logcumsumexp(z.flip(0), 0).flip(0)
        total = total + (tail - z)[:n].mean()
        count += 1
    return total / max(count, 1)


# -- regression --------------------------------------------------------------------------------------------------------
def paired_iou(a: Tensor, b: Tensor, eps: float = 1e-9) -> Tensor:
    """IoU of corresponding boxes ``(x1, y1, x2, y2)``, differentiable in both."""
    corner = torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])
    overlap = corner.clamp(min=0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    return overlap / (area_a + area_b - overlap).clamp(min=eps)


def support_hinge(similarity: Tensor, threshold: Tensor, weight: Tensor, margin: float = 0.02) -> Tensor:
    """``sum_(u, g) w_u [u + m - sim(b_i, g)]_+`` over the support pairs of all carriers.

    The hinge is zero once a carrier stays feasible for every object that the chain needs it to hold.
    """
    return (weight * (threshold + margin - similarity).clamp(min=0)).sum()
