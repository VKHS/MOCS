"""Algorithm 1: the exact matching oracle of one image under a convention.

The oracle executes hypotheses one at a time. At step ``t`` the thresholds whose rank still exceeds ``t - 1`` are
unsaturated; among the hypotheses that augment at the highest of them, the first one in the convention is executed,
and it gains the level of that threshold. Teacher mode runs until no threshold is unsaturated and labels every
hypothesis; budget mode stops after ``K`` selections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import LadderGraph
from .matching import Matching, augment, free_set, ranks
from .profile import Profile


@dataclass
class OracleResult:
    """Trajectory of the oracle and what it leaves behind."""

    executed: list[int]
    """Hypotheses in execution order."""
    depth: np.ndarray
    """``depth[i]``: ladder depth of the threshold at which ``i`` was executed, 0 if it never was."""
    levels: np.ndarray
    """``T(i) = Theta_depth[i]``, the static target of the convention."""
    ranks: np.ndarray
    """``r_u(E)`` per threshold."""
    matchings: list[Matching]
    """A maximum matching of the executed set per threshold (not coherent across thresholds)."""
    free: np.ndarray
    """``free[j-1, g]``: whether object ``g`` lies in the free set ``Q_{u_j}(E)`` (teacher mode)."""

    @property
    def runs(self) -> list[list[int]]:
        """Executed hypotheses grouped by the threshold that admitted them, highest first."""
        out: list[list[int]] = []
        for t, i in enumerate(self.executed):
            if t and self.depth[i] == self.depth[self.executed[t - 1]]:
                out[-1].append(i)
            else:
                out.append([i])
        return out


def convention(scores: np.ndarray, native: np.ndarray | None = None) -> np.ndarray:
    """Strict order by decreasing score; ties by decreasing native score, then by index."""
    scores = np.asarray(scores, dtype=np.float64)
    index = np.arange(scores.size)
    keys = (index, -scores) if native is None else (index, -np.asarray(native, dtype=np.float64), -scores)
    return np.lexsort(keys)


def run_oracle(
    graph: LadderGraph, profile: Profile, order: np.ndarray | list[int] | None = None, budget: int | None = None
) -> OracleResult:
    """Run Algorithm 1 under the convention ``order`` (earlier is preferred); ``budget=None`` is teacher mode."""
    order = np.arange(graph.n_hypotheses) if order is None else np.asarray(order, dtype=np.int64)
    total = ranks(graph)
    matchings = [Matching.empty(graph) for _ in range(graph.k)]
    depth = np.zeros(graph.n_hypotheses, dtype=np.int64)
    executed: list[int] = []
    limit = graph.n_hypotheses if budget is None else budget
    while len(executed) < limit:
        t = len(executed) + 1
        unsaturated = [j for j in range(1, graph.k + 1) if total[j - 1] >= t]
        if not unsaturated:
            break
        top = unsaturated[-1]
        reachable = free_set(graph, top, matchings[top - 1])
        chosen = next(int(i) for i in order if depth[i] == 0 and any(reachable[g] for g in graph.neighbours(int(i), top)))
        for j in unsaturated:
            if not augment(graph, j, matchings[j - 1], chosen):
                raise AssertionError("a hypothesis that augments at a threshold must augment below it")
        depth[chosen] = top
        executed.append(chosen)
    free = np.stack([free_set(graph, j, matchings[j - 1]) for j in range(1, graph.k + 1)]) if graph.k else np.zeros((0, 0))
    return OracleResult(executed, depth, profile.level_of(depth), total, matchings, free)


def conditional_gains(graph: LadderGraph, profile: Profile, selected: np.ndarray | list[int]) -> np.ndarray:
    """``Delta(i | S)`` for every hypothesis, from one reverse search per threshold (0 for members of ``S``)."""
    gains = np.zeros(graph.n_hypotheses)
    selected = [int(i) for i in selected]
    for j in range(1, graph.k + 1):
        matching = Matching.empty(graph)
        for i in selected:
            augment(graph, j, matching, i)
        inside = free_set(graph, j, matching)
        gains += profile.omega[j - 1] * ((graph.depth >= j) & inside[None, :]).any(axis=1)
    gains[selected] = 0.0
    return gains


def singleton_values(graph: LadderGraph, profile: Profile) -> np.ndarray:
    """``q_i = F({i})``: the level of the highest threshold at which the hypothesis is feasible for some object."""
    best = graph.depth.max(axis=1) if graph.n_objects else np.zeros(graph.n_hypotheses, dtype=np.int64)
    return profile.level_of(best)


def best_value(graph: LadderGraph, profile: Profile, budget: int) -> float:
    """``V_K = sum_u w_u min(K, r_u(E))``: the largest coverage of any ``K`` hypotheses."""
    return float(np.dot(profile.omega, np.minimum(budget, ranks(graph))))
