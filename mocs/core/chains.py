"""Valid targets are chains of bases.

A chain of bases assigns every hypothesis a ladder depth ``d(i)`` in ``0..k``; the basis at threshold ``j`` is
``B_j = {i : d(i) >= j}``. The chain is valid when every ``B_j`` can be matched at threshold ``j`` and has the size of
a maximum matching there, and the target it defines is ``T(i) = Theta_d(i)``. This module checks and enumerates
chains, and builds the coherent matchings from which the regression partners are read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .graph import LadderGraph
from .matching import Matching, augment, free_set, is_independent, ranks


def basis(depth: np.ndarray, j: int) -> np.ndarray:
    """``B_j``: the hypotheses whose level reaches threshold ``j``."""
    return np.flatnonzero(np.asarray(depth) >= j)


def is_chain_of_bases(graph: LadderGraph, depth: np.ndarray, total: np.ndarray | None = None) -> bool:
    """Whether a depth vector is a valid target of the graph."""
    depth = np.asarray(depth)
    if depth.shape != (graph.n_hypotheses,) or (depth.size and (depth.min() < 0 or depth.max() > graph.k)):
        return False
    total = ranks(graph) if total is None else total
    return all(basis(depth, j).size == total[j - 1] and is_independent(graph, j, basis(depth, j)) for j in range(1, graph.k + 1))


def enumerate_chains(graph: LadderGraph) -> Iterator[np.ndarray]:
    """Every valid target of a small graph, by exhaustive extension from the highest threshold down."""
    total = ranks(graph)

    def extend(j: int, depth: np.ndarray) -> Iterator[np.ndarray]:
        if j == 0:
            yield depth.copy()
            return
        held = basis(depth, j + 1) if j < graph.k else np.zeros(0, dtype=np.int64)
        rest = [i for i in range(graph.n_hypotheses) if depth[i] == 0 and (graph.depth[i] >= j).any()]
        for extra in combinations(rest, int(total[j - 1]) - held.size):
            if is_independent(graph, j, [*held, *extra]):
                chosen = list(extra)
                depth[chosen] = j
                yield from extend(j - 1, depth)
                depth[chosen] = 0

    yield from extend(graph.k, np.zeros(graph.n_hypotheses, dtype=np.int64))


def enumerate_bases(graph: LadderGraph, j: int) -> list[frozenset[int]]:
    """Every basis of the matroid at threshold ``j`` of a small graph."""
    size = int(ranks(graph)[j - 1])
    loops_removed = [i for i in range(graph.n_hypotheses) if (graph.depth[i] >= j).any()]
    return [frozenset(s) for s in combinations(loops_removed, size) if is_independent(graph, j, s)]


def objective(depth: np.ndarray, logits: np.ndarray, levels: np.ndarray) -> float:
    """``<T, z>``: the linear objective whose maximizer over valid targets is nearest the predictions."""
    return float(np.dot(np.asarray(levels)[np.asarray(depth, dtype=np.int64)], np.asarray(logits, dtype=np.float64)))


def coherent_matchings(graph: LadderGraph, depth: np.ndarray, order: np.ndarray | None = None) -> list[Matching]:
    """One matching per threshold, each extending the one above it, that saturate the bases of a chain.

    The matching at the highest threshold is carried down and extended along shortest augmenting paths, so an object
    held by a carrier changes hands only where a new carrier forces it. Partners read off this family are consistent
    with every basis at once, unlike the partners recorded when hypotheses enter the oracle's trajectory.
    """
    order = np.arange(graph.n_hypotheses) if order is None else np.asarray(order, dtype=np.int64)
    family: list[Matching] = []
    matching = Matching.empty(graph)
    for j in range(graph.k, 0, -1):
        for i in order:
            if depth[i] >= j and matching.of_hyp[i] < 0 and not augment(graph, j, matching, int(i)):
                raise ValueError(f"the set at threshold {j} cannot be matched: not a chain of bases")
        family.append(matching.copy())
    return family[::-1]


@dataclass
class Carriers:
    """Regression partners of the hypotheses that receive a positive level."""

    partner: np.ndarray
    """``g+(i)``: the partner at the carrier's top threshold, -1 for hypotheses without a level."""
    support: list[tuple[int, int, int]]
    """``(i, j, g)``: at threshold ``j`` below its top the chain matches carrier ``i`` to another object ``g``."""


def carriers(depth: np.ndarray, family: list[Matching]) -> Carriers:
    """Read the top partner and the support pairs ``Sigma(i)`` of every carrier off a coherent family."""
    depth = np.asarray(depth)
    partner = np.full(depth.size, -1, dtype=np.int64)
    support: list[tuple[int, int, int]] = []
    for i in np.flatnonzero(depth > 0):
        partner[i] = family[depth[i] - 1].of_hyp[i]
        for j in range(1, int(depth[i])):
            g = int(family[j - 1].of_hyp[i])
            if g != partner[i]:
                support.append((int(i), j, g))
    return Carriers(partner, support)


def free_sets(graph: LadderGraph, family: list[Matching]) -> np.ndarray:
    """``free[j-1, g] = 1{g in Q_{u_j}(E)}``; the free set is the same for every maximum matching."""
    return np.stack([free_set(graph, j, family[j - 1]) for j in range(1, graph.k + 1)])


def greedy_basis(graph: LadderGraph, j: int, order: np.ndarray) -> np.ndarray:
    """The matroid greedy at one threshold: scan the order and keep what stays independent."""
    matching = Matching.empty(graph)
    for i in order:
        augment(graph, j, matching, int(i))
    return np.flatnonzero(matching.of_hyp >= 0)
