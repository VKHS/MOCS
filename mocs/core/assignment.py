"""Single-assignment targets: what a score read off one assigned partner can carry.

The controls fix one partial matching of hypotheses to objects and score each matched hypothesis by the threshold
ladder of its partner, ``w(i, g) = Theta_depth(i, g)``. ``A*`` breaks ties among maximum-weight assignments by the
scores; ``A#`` takes the member of the maximum-weight assignments whose target is nearest the predictions, the same
selection principle the matching family uses.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .graph import LadderGraph
from .matching import Matching, ranks
from .oracle import run_oracle
from .profile import Profile
from .target import ImageTarget

RULES = ("astar", "asharp")


def lexicographic_assignment(ladder: np.ndarray, secondary: np.ndarray, unit: float) -> list[tuple[int, int]]:
    """Maximum-weight assignment under ``ladder``, ties by the largest sum of ``secondary``.

    One assignment with weights ``L * ladder + secondary`` decides both criteria once ``L`` times the smallest
    difference between two ladder sums (``unit``, a common divisor of the profile weights) exceeds the range of the
    secondary sum.
    """
    if not ladder.size:
        return []
    feasible = ladder > 0
    spread = np.abs(np.where(feasible, secondary, 0.0)).max(axis=1).sum()
    scale = (2.0 * spread + 1.0) / unit
    weight = np.where(feasible, scale * ladder + secondary, 0.0)
    rows, columns = linear_sum_assignment(weight, maximize=True)
    return [(int(i), int(g)) for i, g in zip(rows, columns) if feasible[i, g]]


def assign(graph: LadderGraph, profile: Profile, logits: np.ndarray, rule: str = "astar") -> list[tuple[int, int]]:
    """``A*`` (ties by score) or ``A#`` (ties by ``<T_mu, z>``), solved per component."""
    if rule not in RULES:
        raise ValueError(f"unknown assignment rule {rule!r}; choose from {RULES}")
    logits = np.asarray(logits, dtype=np.float64)
    unit = 1.0 / profile.denominator
    pairs: list[tuple[int, int]] = []
    for hyps, objs in graph.components():
        ladder = profile.level_of(graph.depth[np.ix_(hyps, objs)])
        z = logits[hyps][:, None]
        secondary = np.broadcast_to(1.0 / (1.0 + np.exp(-z)), ladder.shape) if rule == "astar" else ladder * z
        pairs += [(int(hyps[i]), int(objs[g])) for i, g in lexicographic_assignment(ladder, secondary, unit)]
    return pairs


def assignment_target(graph: LadderGraph, profile: Profile, pairs: list[tuple[int, int]]) -> ImageTarget:
    """Ladder target ``T_mu`` of an assignment: one partner per hypothesis, no support pairs."""
    depth = np.zeros(graph.n_hypotheses, dtype=np.int64)
    partner = np.full(graph.n_hypotheses, -1, dtype=np.int64)
    for i, g in pairs:
        depth[i], partner[i] = graph.depth[i, g], g
    free = run_oracle(graph, profile).free if graph.n_hypotheses else np.ones((graph.k, graph.n_objects), dtype=bool)
    return ImageTarget(
        depth, profile.level_of(depth), partner, np.zeros((0, 3), dtype=np.int64), free, 0.0, Counter(assignment=1)
    )


def is_expressible(graph: LadderGraph) -> bool:
    """Whether one matching of the graph is maximum at every active threshold.

    An integer feasibility program: a matching at the lowest threshold that contains ``r_j`` pairs of depth at least
    ``j`` for every ``j``. The verdict is confirmed combinatorially.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_array

    total = ranks(graph)
    edges = np.argwhere(graph.depth >= 1)
    if not edges.size:
        return True
    n_edges = len(edges)
    column = np.arange(n_edges)
    deep = graph.depth[edges[:, 0], edges[:, 1]]
    rows = [
        LinearConstraint(coo_array((np.ones(n_edges), (edges[:, 0], column)), (graph.n_hypotheses, n_edges)), -np.inf, 1),
        LinearConstraint(coo_array((np.ones(n_edges), (edges[:, 1], column)), (graph.n_objects, n_edges)), -np.inf, 1),
        LinearConstraint(np.stack([(deep >= j).astype(float) for j in range(1, graph.k + 1)]), total, total),
    ]
    result = milp(np.zeros(n_edges), integrality=np.ones(n_edges), bounds=Bounds(0, 1), constraints=rows)
    if result.x is None:
        return False
    chosen = edges[result.x > 0.5]
    matching = Matching.empty(graph)
    for i, g in chosen:
        if matching.of_hyp[i] >= 0 or matching.of_obj[g] >= 0:
            raise RuntimeError("the solver returned an invalid matching")
        matching.of_hyp[i], matching.of_obj[g] = g, i
    d = graph.depth[chosen[:, 0], chosen[:, 1]]
    if any((d >= j).sum() != total[j - 1] for j in range(1, graph.k + 1)):
        raise RuntimeError("the solver returned a matching that is not maximum at every threshold")
    return True
