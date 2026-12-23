"""Certified sharing census: which object pairs can share one hypothesis, at which thresholds.

Two objects can compete for a hypothesis at threshold ``u`` only if some hypothesis has similarity at least ``u`` with
both, so the *sharing threshold* ``u*(A, B) = max_b min{sim(b, A), sim(b, B)}`` locates the regime of a dataset from its
annotations alone. For boxes it is bracketed by an interval branch-and-bound with exact rational witnesses, for masks
it has a closed form, and for keypoints it is bracketed by a dual bound and an explicit witness.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

import numpy as np

from .. import native
from ..core.profile import Profile

OUTWARD = 1e-12
"""Relative slack added to floating-point upper bounds so that pruning stays sound."""


# -- boxes -------------------------------------------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of corresponding boxes ``(x1, y1, x2, y2)``."""
    wh = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    overlap = np.clip(wh, 0, None).prod(-1)
    area = lambda t: np.clip(t[..., 2:] - t[..., :2], 0, None).prod(-1)  # noqa: E731
    union = area(a) + area(b) - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def exact_iou(a: list[Fraction | int], b: list[Fraction | int]) -> Fraction:
    """IoU of two boxes in rational arithmetic; corners are fractions or whole numbers."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    overlap = w * h if w > 0 and h > 0 else Fraction(0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return Fraction(overlap, union) if union > 0 else Fraction(0)


def iou_upper_bound(low: np.ndarray, high: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Upper bound of ``IoU(b, target)`` over boxes with ``low <= b <= high`` coordinate-wise.

    The intersection grows and ``|b \\ target|`` shrinks monotonically between the largest and the smallest box of
    the region, so their extreme values bound the ratio ``|b & A| / (|A| + |b \\ A|)``.
    """
    largest = np.concatenate([low[..., :2], high[..., 2:]], -1)
    smallest = np.concatenate([high[..., :2], low[..., 2:]], -1)

    def overlap(box: np.ndarray) -> np.ndarray:
        wh = np.minimum(box[..., 2:], target[..., 2:]) - np.maximum(box[..., :2], target[..., :2])
        return np.clip(wh, 0, None).prod(-1)

    area = np.clip(target[..., 2:] - target[..., :2], 0, None).prod(-1)
    inner = np.clip(smallest[..., 2:] - smallest[..., :2], 0, None).prod(-1)
    outside = np.clip(inner - overlap(smallest), 0, None)
    return overlap(largest) / np.maximum(area + outside, 1e-300) * (1 + OUTWARD) + OUTWARD


def _candidates(a: np.ndarray, b: np.ndarray, steps: int = 33) -> np.ndarray:
    """Witness candidates: the hull, the intersection and the segment of boxes between the two objects."""
    t = np.linspace(0, 1, steps)[None, :, None]
    line = a[:, None] * (1 - t) + b[:, None] * t
    hull = np.concatenate([np.minimum(a[:, :2], b[:, :2]), np.maximum(a[:, 2:], b[:, 2:])], 1)[:, None]
    core = np.concatenate([np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])], 1)[:, None]
    return np.concatenate([hull, core, line], 1)


@dataclass
class SharingDepth:
    """Per pair, how many thresholds are certified shareable and how many could be."""

    certified: np.ndarray
    possible: np.ndarray


def sharing_depth(a: np.ndarray, b: np.ndarray, profile: Profile, rounds: int = 80, cap: int | None = None) -> SharingDepth:
    """Bracket the sharing threshold of box pairs on the ladder of a profile.

    A threshold counts as certified when an explicit box reaches it on both objects in rational arithmetic, and as
    excluded when every region of the search box is pruned by an outward-rounded bound. ``cap`` limits the regions per
    pair and threshold: 200 million in the compiled kernel, 400 thousand in the reference.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    n, k = len(a), profile.k
    pool = _candidates(a, b)
    worst = np.minimum(box_iou(pool, a[:, None]), box_iou(pool, b[:, None]))
    best = pool[np.arange(n), worst.argmax(1)]
    certified = np.array([_verify(best[p], a[p], b[p], profile) for p in range(n)], dtype=np.int64)
    possible = np.full(n, k, dtype=np.int64)
    # IoU(A, B) >= 2u - 1 is necessary (triangle inequality of the Jaccard distance)
    ceiling = (1.0 + box_iou(a, b)) / 2.0
    possible = np.minimum(possible, np.searchsorted(profile.u, ceiling + OUTWARD, side="right"))
    possible = np.maximum(possible, certified)
    hull_low, hull_high = np.minimum(a, b), np.maximum(a, b)
    lo = np.concatenate([hull_low[:, :2], hull_low[:, :2]], 1)
    hi = np.concatenate([hull_high[:, 2:], hull_high[:, 2:]], 1)
    probe = certified + 1  # the threshold examined next; one that stays open is skipped and only its successor excluded
    open_pairs = np.flatnonzero(certified < possible)
    while open_pairs.size:
        verdict = _decide(a, b, lo, hi, open_pairs, probe[open_pairs], profile, certified, rounds, cap)
        excluded, raised = open_pairs[verdict == 0], open_pairs[verdict == 1]
        possible[excluded] = np.minimum(possible[excluded], probe[excluded] - 1)
        probe[raised] = np.maximum(probe[raised], certified[raised]) + 1
        probe[open_pairs[verdict == -1]] += 1
        open_pairs = open_pairs[(verdict != 0) & (probe[open_pairs] <= possible[open_pairs])]
    return SharingDepth(certified, possible)


def _verify(box: np.ndarray, a: np.ndarray, b: np.ndarray, profile: Profile) -> int:
    """Number of thresholds that ``box`` reaches on both objects, decided exactly."""
    x, p, q = ([Fraction(float(v)) for v in t] for t in (box, a, b))
    if x[2] <= x[0] or x[3] <= x[1]:
        return 0
    value = min(exact_iou(x, p), exact_iou(x, q))
    return sum(1 for u in profile.thresholds if value >= u)


def _polish(box: np.ndarray, a: np.ndarray, b: np.ndarray, sweeps: int = 60) -> np.ndarray:
    """Pattern search on the smaller of the two IoUs, from a promising box (one row per pair)."""
    box = box.copy()
    value = np.minimum(box_iou(box, a), box_iou(box, b))
    step = 0.05 * (np.maximum(a, b) - np.minimum(a, b)).max(1)
    moves = np.concatenate([np.eye(4), -np.eye(4), [[1, 0, 1, 0], [-1, 0, -1, 0], [0, 1, 0, 1], [0, -1, 0, -1]],
                            [[1, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1]]])  # fmt: skip
    for _ in range(sweeps):
        trial = box[:, None] + step[:, None, None] * moves[None]
        gain = np.minimum(box_iou(trial, a[:, None]), box_iou(trial, b[:, None]))
        pick = gain.argmax(1)
        better = gain[np.arange(len(box)), pick] > value
        box[better] = trial[better, pick[better]]
        value = np.where(better, gain[np.arange(len(box)), pick], value)
        step = np.where(better, step * 1.5, step * 0.5)
    return box


def _decide(a, b, lo, hi, pairs, probe, profile, certified, rounds, cap) -> np.ndarray:
    """Interval search of all open pairs at once: 1 a witness reaches the probed threshold (``certified`` is raised in
    place), 0 no box does, -1 undecided within the limits."""
    target = profile.u[probe - 1]
    verdict = np.zeros(pairs.size, dtype=np.int64)
    pool = _candidates(a[pairs], b[pairs])
    start = np.minimum(box_iou(pool, a[pairs][:, None]), box_iou(pool, b[pairs][:, None])).argmax(1)
    polished = _polish(pool[np.arange(pairs.size), start], a[pairs], b[pairs])
    for r, p in enumerate(pairs):
        depth = _verify(polished[r], a[p], b[p], profile)
        certified[p] = max(certified[p], depth)
        verdict[r] = int(depth >= probe[r])
    owner = np.flatnonzero(verdict == 0)
    if native.available():
        answer, witness = np.empty(owner.size, dtype=np.int32), np.zeros((owner.size, 4))
        native.library().mocs_shareable(
            owner.size, a[pairs[owner]], b[pairs[owner]], target[owner], cap or 200_000_000, answer, witness,
            np.empty(owner.size, dtype=np.int64),
        )  # fmt: skip
        for r, found, box in zip(owner, answer, witness):
            p = pairs[r]
            verdict[r] = found
            if found == 1:
                depth = _verify(box, a[p], b[p], profile)
                certified[p] = max(certified[p], depth)
                verdict[r] = 1 if depth >= probe[r] else -1
        return verdict
    cap = cap or 400_000
    low, high = lo[pairs[owner]].copy(), hi[pairs[owner]].copy()
    count = np.ones(pairs.size, dtype=np.int64)
    for _ in range(rounds):
        pa, pb, u = a[pairs[owner]], b[pairs[owner]], target[owner]
        keep = np.minimum(iou_upper_bound(low, high, pa), iou_upper_bound(low, high, pb)) >= u
        owner, low, high, pa, pb, u = (t[keep] for t in (owner, low, high, pa, pb, u))
        if not owner.size:
            return verdict
        centre = (low + high) / 2
        hit = np.minimum(box_iou(centre, pa), box_iou(centre, pb)) >= u
        for r in np.flatnonzero(hit):
            p = pairs[owner[r]]
            if verdict[owner[r]] == 0 and (depth := _verify(centre[r], a[p], b[p], profile)) >= probe[owner[r]]:
                certified[p], verdict[owner[r]] = max(certified[p], depth), 1
        count += np.bincount(owner, minlength=pairs.size)
        verdict[(count > cap) & (verdict == 0)] = -1
        alive = verdict[owner] == 0
        owner, low, high = owner[alive], low[alive], high[alive]
        axis = (high - low).argmax(1)
        rows = np.arange(owner.size)
        middle = (low[rows, axis] + high[rows, axis]) / 2
        left_high, right_low = high.copy(), low.copy()
        left_high[rows, axis], right_low[rows, axis] = middle, middle
        owner = np.concatenate([owner, owner])
        low, high = np.concatenate([low, right_low]), np.concatenate([left_high, high])
    verdict[np.unique(owner)] = -1
    return verdict


# -- masks -------------------------------------------------------------------------------------------------------------
def mask_sharing_threshold(a_only: int, b_only: int, common: int) -> Fraction:
    """``u*`` of two masks from ``|A \\ B|``, ``|B \\ A|`` and ``|A & B|``, in closed form.

    With the larger exclusive part labelled ``a``, the best mask keeps the intersection, all of ``B \\ A`` and ``y`` pixels of
    ``A \\ B``; ``y`` is the floor or the ceiling of the positive root of ``y^2 + (b + 2c) y = (b + c)(a + b)``.
    """
    a, b, c = max(a_only, b_only), min(a_only, b_only), common
    if a + b + c == 0:
        raise ValueError("both masks are empty")
    if c == 0 and b == 0:
        return Fraction(0)
    root = (isqrt((b + 2 * c) ** 2 + 4 * (b + c) * (a + b)) - (b + 2 * c)) // 2
    best = Fraction(0)
    for y in range(max(0, root - 1), min(a, root + 2) + 1):
        best = max(best, min(Fraction(c + y, a + b + c), Fraction(b + c, b + c + y)))
    return best


# -- keypoints ---------------------------------------------------------------------------------------------------------
@dataclass
class OKSBounds:
    """Certified bracket ``lower <= u*_OKS <= upper`` with the keypoint set that attains the lower bound."""

    lower: float
    upper: float
    witness: np.ndarray


def oks_sharing_bounds(
    joints_a: np.ndarray, joints_b: np.ndarray, visible_a: np.ndarray, visible_b: np.ndarray,
    area_a: float, area_b: float, sigmas: np.ndarray, positions: int = 2001, lambdas: int = 101, grid: int = 61,
) -> OKSBounds:  # fmt: skip
    """Bracket the OKS sharing threshold of two persons.

    An optimal keypoint set lies joint by joint on the segments between the two persons. The upper bound minimizes the
    Lagrangian dual over a grid of multipliers, each joint's one-dimensional maximum raised by its Lipschitz slack; the
    lower bound is the best explicit keypoint set among the dual's primal points and an exact Pareto search on a grid.
    """
    va, vb = np.asarray(visible_a, bool), np.asarray(visible_b, bool)
    na, nb = int(va.sum()), int(vb.sum())
    if not na or not nb or area_a <= 0 or area_b <= 0:
        raise ValueError("both persons need labelled joints and positive area")
    d = np.linalg.norm(np.asarray(joints_b, float) - np.asarray(joints_a, float), axis=1)
    kappa = 2.0 * np.asarray(sigmas, float)
    rate_a, rate_b = d**2 / (2 * area_a * kappa**2), d**2 / (2 * area_b * kappa**2)

    def scores(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-joint shares of the two OKS values at position ``t`` of every segment."""
        return (
            np.where(va[:, None], np.exp(-rate_a[:, None] * t**2), 0.0) / na,
            np.where(vb[:, None], np.exp(-rate_b[:, None] * (1 - t) ** 2), 0.0) / nb,
        )

    t = np.linspace(0, 1, positions)[None, :]
    fa, fb = scores(t)
    # |d/dt exp(-r t^2)| <= sqrt(2 r / e); half a grid step away from the nearest sample
    step = 0.5 / (positions - 1)
    slack_a = np.where(va, np.sqrt(2 * rate_a / np.e), 0.0) / na * step
    slack_b = np.where(vb, np.sqrt(2 * rate_b / np.e), 0.0) / nb * step
    upper, lower, witness = np.inf, -np.inf, np.zeros(d.size)
    for lam in np.linspace(0, 1, lambdas):
        value = lam * fa + (1 - lam) * fb
        best = value.argmax(1)
        rows = np.arange(d.size)
        upper = min(upper, float((value[rows, best] + lam * slack_a + (1 - lam) * slack_b).sum()))
        low = min(fa[rows, best].sum(), fb[rows, best].sum())
        if low > lower:
            lower, witness = float(low), t[0, best]
    # Pareto frontier of joint-wise sums on a coarse grid (a two-objective knapsack)
    coarse = np.linspace(0, 1, grid)[None, :]
    ga, gb = scores(coarse)
    front = [(0.0, 0.0, ())]
    for j in range(d.size):
        sums = [(x + ga[j, s], y + gb[j, s], (*path, s)) for x, y, path in front for s in range(grid)]
        sums.sort(key=lambda p: (-p[0], -p[1]))
        front, ceiling = [], -1.0
        for x, y, path in sums:
            if y > ceiling + 1e-9:
                front.append((x, y, path))
                ceiling = y
        if len(front) > 4000:
            front = front[:: len(front) // 4000 + 1]
    x, y, path = max(front, key=lambda p: min(p[0], p[1]))
    if min(x, y) > lower:
        lower, witness = float(min(x, y)), coarse[0, list(path)]
    point = np.asarray(joints_a, float) + witness[:, None] * (np.asarray(joints_b, float) - np.asarray(joints_a, float))
    return OKSBounds(lower, min(upper, 1.0), point)


# -- mass --------------------------------------------------------------------------------------------------------------
@dataclass
class ShareableMass:
    """Object-threshold mass of the objects with a partner that can share a hypothesis, as a fraction."""

    lower: float
    upper: float
    by_threshold: np.ndarray
    objects: int
    pairs: int


def shareable_mass(boxes: list[np.ndarray], classes: list[np.ndarray], profile: Profile, block: int = 4096) -> ShareableMass:
    """Certified shareable mass of a set of images from their non-crowd boxes (``x1 y1 x2 y2``) and classes."""
    first, second, base = [], [], 0
    for image_boxes, image_classes in zip(boxes, classes):
        n = len(image_boxes)
        i, j = np.triu_indices(n, 1)
        same = image_classes[i] == image_classes[j]
        first.append(i[same] + base)
        second.append(j[same] + base)
        base += n
    everything = np.concatenate([b.reshape(-1, 4) for b in boxes]) if base else np.zeros((0, 4))
    first, second = np.concatenate(first), np.concatenate(second)
    low, high = np.zeros(base, dtype=np.int64), np.zeros(base, dtype=np.int64)
    for start in range(0, first.size, block):
        i, j = first[start : start + block], second[start : start + block]
        depth = sharing_depth(everything[i], everything[j], profile)
        for target, value in ((low, depth.certified), (high, depth.possible)):
            np.maximum.at(target, i, value)
            np.maximum.at(target, j, value)
    levels = profile.levels
    share = np.array([(low >= j).mean() for j in range(1, profile.k + 1)]) if base else np.zeros(profile.k)
    total = max(base, 1)
    return ShareableMass(float(levels[low].sum() / total), float(levels[high].sum() / total), share, base, first.size)
