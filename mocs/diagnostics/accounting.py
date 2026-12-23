"""Where the gap to the oracle goes: Shapley values of four idempotent fixes and three chain steps.

Every fix permutes the native scores inside one image and category and hands them back in decreasing order, so the
calibration across images stays untouched until the last step:

``B``  background hypotheses (feasible for no object) move last;
``D``  dominated hypotheses (no executed gain) move behind executed ones;
``Q``  executed hypotheses are ordered by the threshold they reach on their own;
``M``  executed hypotheses of a component with several objects are ordered by their executed gain;
``R``  executed gains order the whole image and category, ``X`` the whole image, ``C`` all images.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from math import factorial

import numpy as np

from ..core.engine import label_image
from ..core.oracle import singleton_values
from ..core.profile import Profile
from ..evaluation.ap import ImageResult, evaluate
from .headroom import with_native_ties

FIXES = ("B", "D", "Q", "M")
STEPS = ("R", "X", "C")


@dataclass
class _Labels:
    background: np.ndarray
    gain: np.ndarray
    single: np.ndarray
    component: np.ndarray
    """Component index of members of multi-object components, -1 elsewhere."""


def _label(image: ImageResult, profile: Profile) -> _Labels:
    """Oracle labels of one image under the native convention."""
    ladder = image.ladder(profile)
    target = label_image(ladder, profile, image.score, generator="greedy")
    graph = ladder.dense()
    component = np.full(image.score.size, -1, dtype=np.int64)
    for c, (hyps, objs) in enumerate(graph.components()):
        if objs.size > 1:
            component[hyps] = c
    return _Labels(~(graph.depth > 0).any(1), target.levels, singleton_values(graph, profile), component)


def _reorder(ranking: np.ndarray, members: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Stably sort the members of a ranking by ``key`` within the positions they occupy."""
    where = np.flatnonzero(members[ranking])
    inside = ranking[where]
    out = ranking.copy()
    out[where] = inside[np.argsort(key[inside], kind="stable")]
    return out


def apply_fixes(image: ImageResult, labels: _Labels, fixes: str) -> np.ndarray:
    """Scores of one image after the named fixes, applied in the order B, D, Q, M, R, X, C."""
    native = np.asarray(image.score, dtype=np.float64)
    score = native.copy()
    executed = labels.gain > 0
    for c in np.unique(image.cls):
        mine = np.flatnonzero(image.cls == c)
        ranking = mine[np.argsort(-native[mine], kind="stable")]
        everyone = np.ones(native.size, dtype=bool)
        if "B" in fixes:
            ranking = _reorder(ranking, everyone, labels.background.astype(float))
        if "D" in fixes:
            ranking = _reorder(ranking, ~labels.background, (~executed).astype(float))
        if "Q" in fixes:
            ranking = _reorder(ranking, executed, -labels.single)
        if "M" in fixes:
            for part in np.unique(labels.component[mine]):
                if part >= 0:
                    ranking = _reorder(ranking, executed & (labels.component == part), -labels.gain)
        if "R" in fixes:
            ranking = _reorder(ranking, everyone, -labels.gain)
        score[ranking] = np.sort(native[mine])[::-1]
    if "X" in fixes:
        ranking = np.argsort(-score, kind="stable")
        score[_reorder(ranking, np.ones(native.size, dtype=bool), -labels.gain)] = np.sort(native)[::-1]
    return with_native_ties(labels.gain, native) if "C" in fixes else score


@dataclass
class Accounting:
    """Average precision at the native ranking and the oracle, and the points between them."""

    native: float
    oracle: float
    shares: dict[str, float]


def account(images: list[ImageResult], profile: Profile, budget: int | None = 100) -> Accounting:
    """Attribute the gap between the native ranking and the oracle under the official matcher."""
    labels = [_label(image, profile) for image in images]

    def value(fixes: str) -> float:
        moved = [image.with_scores(apply_fixes(image, label, fixes)) for image, label in zip(images, labels)]
        return evaluate(moved, profile, budget).ap

    coalitions = [frozenset(c) for size in range(len(FIXES) + 1) for c in combinations(FIXES, size)]
    table = {coalition: value("".join(f for f in FIXES if f in coalition)) for coalition in coalitions}
    shares = dict.fromkeys(FIXES, 0.0)
    for order in permutations(FIXES):
        done: frozenset[str] = frozenset()
        for fix in order:
            shares[fix] += (table[done | {fix}] - table[done]) / factorial(4)
            done = done | {fix}
    applied, previous = "".join(FIXES), table[frozenset(FIXES)]
    for step in STEPS:
        applied += step
        current = value(applied)
        shares[step] = current - previous
        previous = current
    return Accounting(table[frozenset()], previous, shares)
