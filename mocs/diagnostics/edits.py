"""Edits of the candidate list: what moving hypotheses or adding second ones can recover of the deficit.

A move replaces the neighbourhood of a hypothesis by a subset of its reach. Per threshold, the best rank that moves
attain is the rank of the union graph and the fewest moves are a minimum-cost matching. Across thresholds one
configuration must serve all of them, which is an integer program with one choice per hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_array

from ..core.graph import LadderGraph
from ..core.matching import coverage, ranks
from ..core.profile import Profile


def fewest_moves(edges: np.ndarray, reach: np.ndarray) -> tuple[int, int]:
    """At one threshold: the largest rank that moves attain and the fewest moves that attain it.

    ``edges`` and ``reach`` are boolean hypothesis-by-object matrices; pairs already feasible cost nothing.
    """
    union = edges | reach
    size = max(union.shape)
    weight = np.where(union, size + 1.0 + edges, 0.0)
    rows, columns = linear_sum_assignment(weight, maximize=True)
    matched = union[rows, columns]
    return int(matched.sum()), int((~edges[rows, columns] & matched).sum())


@dataclass
class Configuration:
    """One choice per hypothesis: ``-1`` keeps it (or adds nothing), otherwise the object it is placed on."""

    choice: np.ndarray
    coverage: float


def best_configuration(
    graph: LadderGraph, profile: Profile, object_depth: np.ndarray, gate: np.ndarray, mode: str
) -> Configuration:
    """Best use of one edit per primary, solved exactly.

    ``mode='move'`` lets every primary stay or jump exactly onto a gate object; ``mode='place'`` keeps the primaries and
    gives each at most one second hypothesis on a gate object. ``object_depth[g, x]`` is the ladder depth between
    objects ``g`` and ``x``.
    """
    if mode not in ("move", "place"):
        raise ValueError("mode is 'move' or 'place'")
    options = [(i, -1) for i in range(graph.n_hypotheses) if mode == "move"]
    options += [(int(i), int(g)) for i, g in np.argwhere(gate)]
    fixed = [] if mode == "move" else list(range(graph.n_hypotheses))
    rows = [graph.depth[i] if g < 0 else object_depth[g] for i, g in options] + [graph.depth[i] for i in fixed]
    if not rows:
        return Configuration(np.full(graph.n_hypotheses, -1), 0.0)
    depth = np.stack(rows)
    n_options, n_sources = len(options), len(rows)
    source, target, threshold = [], [], []
    for j in range(1, graph.k + 1):
        s, g = np.nonzero(depth >= j)
        source.append(s), target.append(g), threshold.append(np.full(s.size, j))
    source, target, threshold = (np.concatenate(v) for v in (source, target, threshold))
    n_edges, m = source.size, graph.n_objects
    column = n_options + np.arange(n_edges)
    total = n_options + n_edges
    ones = np.ones(n_edges)
    # an active source is matched at most once per threshold; a fixed source is always active
    slot = (threshold - 1) * n_sources + source
    r, c, v = [slot], [column], [ones]
    chosen = source < n_options
    pick = np.unique(slot[chosen])
    r.append(pick), c.append(pick % n_sources), v.append(-np.ones(pick.size))
    right = np.zeros(graph.k * n_sources)
    right[(np.arange(graph.k * n_sources) % n_sources) >= n_options] = 1.0
    use = coo_array((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (graph.k * n_sources, total))
    capacity = coo_array((ones, ((threshold - 1) * m + target, column)), (graph.k * m, total))
    owner = np.array([i for i, _ in options], dtype=np.int64)
    once = coo_array((np.ones(n_options), (owner, np.arange(n_options))), (graph.n_hypotheses, total))
    cost = np.concatenate([np.zeros(n_options), -profile.omega[threshold - 1]])
    integral = np.concatenate([np.ones(n_options), np.zeros(n_edges)])
    result = milp(
        cost, integrality=integral, bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(use.tocsr(), -np.inf, right),
            LinearConstraint(capacity.tocsr(), -np.inf, 1),
            LinearConstraint(once.tocsr(), -np.inf, 1),
        ],
    )  # fmt: skip
    if result.x is None:
        raise RuntimeError(f"configuration program failed: {result.message}")
    choice = np.full(graph.n_hypotheses, -1, dtype=np.int64)
    for (i, g), on in zip(options, result.x[:n_options] > 0.5):
        if on and g >= 0:
            choice[i] = g
    return Configuration(choice, configuration_coverage(graph, profile, object_depth, choice, mode))


def configuration_coverage(
    graph: LadderGraph, profile: Profile, object_depth: np.ndarray, choice: np.ndarray, mode: str
) -> float:
    """``F`` of the list after the edits of a configuration."""
    placed = np.flatnonzero(choice >= 0)
    if mode == "move":
        depth = graph.depth.copy()
        depth[placed] = object_depth[choice[placed]]
    else:
        depth = np.vstack([graph.depth, object_depth[choice[placed]]])
    return coverage(LadderGraph(depth, graph.k), profile.omega)


def per_threshold_bound(graph: LadderGraph, profile: Profile, object_depth: np.ndarray, gate: np.ndarray, mode: str) -> float:
    """Coverage bound that lets every threshold choose its own edits, on the reach of the gate destinations."""
    value = 0.0
    for j in range(1, graph.k + 1):
        near = object_depth >= j
        reach = (gate.astype(np.int64) @ near.astype(np.int64)) > 0
        own = graph.depth >= j
        joint = own | reach if mode == "move" else np.vstack([own, reach])
        value += profile.omega[j - 1] * fewest_moves(np.zeros_like(joint), joint)[0]
    return float(value)


def rank_vector(graph: LadderGraph) -> np.ndarray:
    """Ranks per threshold, re-exported for the edit studies."""
    return ranks(graph)
