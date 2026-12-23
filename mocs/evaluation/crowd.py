"""Pedestrian metrics at one IoU threshold: log-average miss rate and the Jaccard index."""

from __future__ import annotations

import numpy as np

from ..core.graph import LadderGraph
from ..core.matching import maximum_matching
from ..core.profile import Profile
from .ap import ImageResult, hits

HALF = Profile.ap50()


def miss_rate(images: list[ImageResult], low: float = 1e-2, high: float = 1e0, points: int = 9) -> float:
    """``MR^-2`` in points: geometric mean of the miss rate at false positives per image spaced evenly in log scale.

    Detections are matched by the official rule at IoU 0.5; those that only overlap an ignore region are dropped. A
    reference point below the first operating point has miss rate one.
    """
    score, hit, objects = [], [], 0
    for image in images:
        objects += image.object_cls.size
        order = np.argsort(-np.asarray(image.score, dtype=np.float64), kind="mergesort")
        if not order.size:
            continue
        found = hits(image.ladder(HALF), order, exact=False)[0, order]
        ignored = np.zeros(order.size, dtype=bool) if image.ignore is None else (image.ignore[order] >= 0.5) & ~found
        score.append(image.score[order][~ignored])
        hit.append(found[~ignored])
    if not objects:
        return float("nan")
    if not score:
        return 100.0
    scores, tp = np.concatenate(score), np.concatenate(hit)
    order = np.argsort(-scores, kind="mergesort")
    per_image = np.cumsum(~tp[order]) / max(len(images), 1)
    miss = 1.0 - np.cumsum(tp[order]) / objects
    reference = np.logspace(np.log10(low), np.log10(high), points)
    last = np.searchsorted(per_image, reference, side="right") - 1
    values = np.where(last >= 0, miss[np.maximum(last, 0)], 1.0)
    return float(100 * np.exp(np.log(np.maximum(values, 1e-10)).mean()))


def jaccard_index(images: list[ImageResult], score_thresholds: np.ndarray | None = None) -> tuple[float, float]:
    """``JI`` in points and the score threshold that attains it.

    At a score threshold every image contributes ``|matched| / (|kept| + |objects| - |matched|)`` with a maximum matching at
    IoU 0.5 between the kept detections and the objects; detections on ignore regions are dropped. The index is the mean
    over images at the best threshold.
    """
    levels = np.arange(0.0, 1.0, 0.05) if score_thresholds is None else np.asarray(score_thresholds)
    values = np.zeros(levels.size)
    counted = 0
    for image in images:
        if not image.object_cls.size:
            continue
        counted += 1
        graph = LadderGraph.from_similarity(image.similarity, HALF, image.cls, image.object_cls)
        for s, level in enumerate(levels):
            kept = np.flatnonzero(image.score > level)
            matching = maximum_matching(graph, 1, kept[np.argsort(-image.score[kept], kind="mergesort")])
            matched = matching.size
            drop = 0
            if image.ignore is not None and kept.size:
                drop = int(((image.ignore[kept] >= 0.5) & (matching.of_hyp[kept] < 0)).sum())
            values[s] += matched / max(kept.size - drop + image.object_cls.size - matched, 1)
    if not counted:
        return float("nan"), float("nan")
    values = 100 * values / counted
    best = int(values.argmax())
    return float(values[best]), float(levels[best])
