"""The candidate deficit: object-threshold mass that no ranking of a list can realize, split into its two causes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.engine import SparseLadder, label_image
from ..core.graph import LadderGraph
from ..core.matching import free_set, maximum_matching
from ..core.profile import Profile
from ..core.projection import SolverOptions


@dataclass
class Deficit:
    """Shares of the object-threshold mass, in points (0 to 100)."""

    total: float
    geometric: float
    """Objects that no hypothesis of the list reaches."""
    competition: float
    """Hall deficiency of the reached objects: they compete for too few hypotheses."""
    geometric_by_threshold: np.ndarray
    competition_by_threshold: np.ndarray
    objects: int


def rank_and_reach(ladder: SparseLadder, profile: Profile) -> tuple[np.ndarray, np.ndarray]:
    """``r_u(E)`` and the number of reached objects per threshold."""
    depth = label_image(ladder, profile, np.zeros(ladder.n_hypotheses), generator="greedy").depth
    rank = np.array([(depth >= j).sum() for j in range(1, ladder.k + 1)])
    best = np.zeros(ladder.n_objects, dtype=np.int64)
    np.maximum.at(best, ladder.col, ladder.deep.astype(np.int64))
    reached = np.array([(best >= j).sum() for j in range(1, ladder.k + 1)])
    return rank, reached


def candidate_deficit(ladders: list[SparseLadder], profile: Profile, budget: int | None = None) -> Deficit:
    """Deficit of a set of lists, pooled over images.

    ``|G| - r_u(E)`` splits exactly into the unreached objects and the largest excess of a set of reached objects over the
    hypotheses that reach it. With a budget ``K`` the best ``K`` hypotheses of every image are kept, which adds
    ``r_u - min(K, r_u)`` to the total; the two terms always describe the whole list.
    """
    k = profile.k
    objects = 0
    geometric, competition, cut = np.zeros(k), np.zeros(k), np.zeros(k)
    for ladder in ladders:
        rank, reached = rank_and_reach(ladder, profile)
        objects += ladder.n_objects
        geometric += ladder.n_objects - reached
        competition += reached - rank
        if budget is not None:
            cut += np.maximum(rank - budget, 0)
    if not objects:
        return Deficit(0.0, 0.0, 0.0, np.zeros(k), np.zeros(k), 0)
    scale = 100.0 / objects
    geo, comp = geometric * scale, competition * scale
    g, c = float(np.dot(profile.omega, geo)), float(np.dot(profile.omega, comp))
    return Deficit(g + c + float(np.dot(profile.omega, cut * scale)), g, c, geo, comp, objects)


def tight_set(graph: LadderGraph, j: int) -> tuple[np.ndarray, int]:
    """The free set ``Q_u(E)`` at threshold ``j`` and its excess ``|Q| - |N_u(Q)|``, which equals ``|G| - r_u(E)``."""
    inside = free_set(graph, j, maximum_matching(graph, j))
    reachers = (graph.depth[:, inside] >= j).any(axis=1).sum()
    return np.flatnonzero(inside), int(inside.sum() - reachers)


def admission_split(decoded: LadderGraph, admitted: np.ndarray, j: int) -> tuple[int, int]:
    """Unreached objects of an admitted sub-list: ``(filtering, geometry)``.

    Filtering counts the objects that only excluded hypotheses reach, geometry those no decoded hypothesis reaches.
    """
    everyone = (decoded.depth >= j).any(axis=0)
    some = (decoded.depth[admitted] >= j).any(axis=0)
    return int((everyone & ~some).sum()), int((~everyone).sum())


def value_of_hypothesis(graph: LadderGraph, profile: Profile, row: np.ndarray) -> float:
    """``Delta(i' | E)``: coverage added by a hypothesis with ladder depths ``row`` to all of ``E``."""
    gain = 0.0
    for j in range(1, graph.k + 1):
        inside = free_set(graph, j, maximum_matching(graph, j))
        gain += profile.omega[j - 1] * bool(((np.asarray(row) >= j) & inside).any())
    return float(gain)


def projection_statistics(ladders: list[SparseLadder], logits: list[np.ndarray], profile: Profile) -> dict[str, float]:
    """How the projection of a set of lists is computed: shares of components, changed targets, certified gaps."""
    options = SolverOptions(time_cap=float("inf"))
    how: dict[str, int] = {}
    changed = executed = 0
    gap = 0.0
    for ladder, z in zip(ladders, logits):
        greedy = label_image(ladder, profile, z, generator="greedy")
        projected = label_image(ladder, profile, z, options=options)
        for name, count in projected.how.items():
            how[name] = how.get(name, 0) + count
        changed += int((greedy.depth != projected.depth).sum())
        executed += int((projected.depth > 0).sum())
        gap = max(gap, projected.gap)
    total = max(sum(how.values()), 1)
    out = {f"components_{name}_percent": 100 * count / total for name, count in sorted(how.items())}
    out.update(components=total, changed_percent=100 * changed / max(executed, 1), executed=executed, largest_gap=gap)
    return out
