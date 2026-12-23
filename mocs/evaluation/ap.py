"""Average precision under two matchers.

The official evaluator walks down the ranking and gives every detection the most similar object that is still free; it
never revisits a pair. The exact evaluator credits a detection when it raises the size of a maximum matching of the
prefix, so a later detection can make an earlier one change its object. Without ignore regions the official count never
exceeds the exact one at any prefix. Everything else (score pooling, precision envelope, 101 recall points, detection
budget) is shared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import native
from ..core.engine import SparseLadder
from ..core.matching import Matching, augment
from ..core.profile import Profile

RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class ImageResult:
    """Scored hypotheses of one image against its objects.

    ``similarity[i, g]`` is the evaluator's similarity (box IoU, OKS or mask IoU). ``ignore[i]`` is the largest overlap of
    hypothesis ``i`` with an ignore region of its class, measured as the evaluator does for such regions.
    """

    score: np.ndarray
    cls: np.ndarray
    similarity: np.ndarray
    object_cls: np.ndarray
    ignore: np.ndarray | None = None

    def ladder(self, profile: Profile) -> SparseLadder:
        """Class-consistent ladder graph of the image."""
        same = self.cls[:, None] == self.object_cls[None, :]
        hyp, obj = np.nonzero(same & (np.asarray(self.similarity, dtype=np.float64) >= profile.u[0]))
        value = np.asarray(self.similarity, dtype=np.float64)[hyp, obj]
        return SparseLadder.from_edges(self.score.size, self.object_cls.size, profile, hyp, obj, value)

    def with_scores(self, score: np.ndarray) -> "ImageResult":
        return ImageResult(np.asarray(score, dtype=np.float64), self.cls, self.similarity, self.object_cls, self.ignore)


def hits(ladder: SparseLadder, order: np.ndarray, exact: bool) -> np.ndarray:
    """``hits[j-1, i]``: whether hypothesis ``i`` is a true positive at threshold ``j`` in the ranking ``order``."""
    order = np.asarray(order, dtype=np.int32)
    handle = native.library()
    if handle is not None:
        out = np.empty((ladder.k, ladder.n_hypotheses), dtype=np.uint8)
        handle.mocs_hits(
            ladder.n_hypotheses, ladder.n_objects, ladder.k, ladder.row_ptr, ladder.col, ladder.deep, ladder.similarity,
            order, order.size, int(exact), out,
        )  # fmt: skip
        return out.astype(bool)
    out = np.zeros((ladder.k, ladder.n_hypotheses), dtype=bool)
    graph = ladder.dense()
    for j in range(1, ladder.k + 1):
        if exact:
            matching = Matching.empty(graph)
            for i in order:
                out[j - 1, i] = augment(graph, j, matching, int(i))
            continue
        taken: set[int] = set()
        for i in order:
            free = [g for g in graph.neighbours(int(i), j) if g not in taken]
            if free:
                taken.add(max(free, key=lambda g: (graph.similarity[i, g], g)))
                out[j - 1, i] = True
    return out


def average_precision(score: np.ndarray, hit: np.ndarray, ignored: np.ndarray, n_objects: int) -> np.ndarray:
    """101-point interpolated AP per threshold from pooled detections, ``hit`` and ``ignored`` being ``(k, N)``."""
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="mergesort")
    out = np.zeros(hit.shape[0])
    for j in range(hit.shape[0]):
        counted = ~ignored[j, order]
        tp = np.cumsum(hit[j, order] & counted)
        fp = np.cumsum(~hit[j, order] & counted)
        if not tp.size:
            continue
        recall = tp / n_objects
        precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        where = np.searchsorted(recall, RECALL_POINTS, side="left")
        inside = where < envelope.size
        out[j] = envelope[where[inside]].sum() / RECALL_POINTS.size
    return out


@dataclass
class Precision:
    """Average precision in points (0 to 100)."""

    ap: float
    """Profile-weighted mean over thresholds, then mean over categories with objects."""
    by_threshold: np.ndarray
    by_category: dict[int, float]


def evaluate(
    images: list[ImageResult], profile: Profile, budget: int | None = 100, exact: bool = False, per_category: bool = False
) -> Precision:
    """AP of a set of images.

    ``budget`` keeps the top hypotheses of every image across classes (``AP^glob_K``); with ``per_category`` it is
    applied to every image and category instead, the convention of ``maxDets``. ``None`` is full budget. ``exact``
    switches from the official matcher to maximum matching.
    """
    score, cls, hit, ignored = [], [], [], []
    objects: dict[int, int] = {}
    for image in images:
        for c in image.object_cls:
            objects[int(c)] = objects.get(int(c), 0) + 1
        order = np.argsort(-np.asarray(image.score, dtype=np.float64), kind="mergesort")
        if budget is not None and per_category:
            seen: dict[int, int] = {}
            keep = np.zeros(order.size, dtype=bool)
            for t, i in enumerate(order):
                seen[int(image.cls[i])] = seen.get(int(image.cls[i]), 0) + 1
                keep[t] = seen[int(image.cls[i])] <= budget
            order = order[keep]
        elif budget is not None:
            order = order[:budget]
        if not order.size:
            continue
        found = hits(image.ladder(profile), order, exact)[:, order]
        depth = np.zeros(order.size, dtype=np.int64) if image.ignore is None else profile.depth(image.ignore[order])
        score.append(image.score[order])
        cls.append(image.cls[order])
        hit.append(found)
        ignored.append(~found & (np.arange(1, profile.k + 1)[:, None] <= depth[None, :]))
    if not objects:
        return Precision(float("nan"), np.full(profile.k, np.nan), {})
    table = np.zeros((len(objects), profile.k))
    names = sorted(objects)
    if score:
        scores, classes = np.concatenate(score), np.concatenate(cls)
        all_hits, all_ignored = np.concatenate(hit, 1), np.concatenate(ignored, 1)
        for row, c in enumerate(names):
            mine = classes == c
            table[row] = average_precision(scores[mine], all_hits[:, mine], all_ignored[:, mine], objects[c])
    by_category = {c: float(100 * np.dot(table[row], profile.omega)) for row, c in enumerate(names)}
    mean = 100 * table.mean(0)
    return Precision(float(np.dot(mean, profile.omega)), mean, by_category)
