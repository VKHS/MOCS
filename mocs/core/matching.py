"""Maximum matchings, augmenting paths and free sets on one threshold of a ladder graph.

A matching is stored as two arrays: ``of_hyp[i]`` is the object matched to hypothesis ``i`` and ``of_obj[g]`` the
hypothesis matched to object ``g`` (-1 when free). All searches are breadth first, so augmenting paths are shortest.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .graph import LadderGraph


@dataclass
class Matching:
    """A matching between hypotheses and objects."""

    of_hyp: np.ndarray
    of_obj: np.ndarray

    @classmethod
    def empty(cls, graph: LadderGraph) -> "Matching":
        return cls(np.full(graph.n_hypotheses, -1, dtype=np.int64), np.full(graph.n_objects, -1, dtype=np.int64))

    def copy(self) -> "Matching":
        return Matching(self.of_hyp.copy(), self.of_obj.copy())

    @property
    def size(self) -> int:
        return int((self.of_obj >= 0).sum())

    def pairs(self) -> list[tuple[int, int]]:
        return [(int(i), int(g)) for i, g in enumerate(self.of_hyp) if g >= 0]


def augment(graph: LadderGraph, j: int, matching: Matching, i: int) -> bool:
    """Bring hypothesis ``i`` into the matching along a shortest augmenting path at threshold ``j``, if one exists."""
    if matching.of_hyp[i] >= 0:
        raise ValueError(f"hypothesis {i} is already matched")
    came_from: dict[int, int] = {}
    queue = deque([i])
    while queue:
        a = queue.popleft()
        for g in graph.neighbours(a, j):
            if g in came_from:
                continue
            came_from[g] = a
            holder = int(matching.of_obj[g])
            if holder < 0:
                while True:  # flip the path back to i
                    a = came_from[g]
                    previous = int(matching.of_hyp[a])
                    matching.of_hyp[a], matching.of_obj[g] = g, a
                    if a == i:
                        return True
                    g = previous
            queue.append(holder)
    return False


def free_set(graph: LadderGraph, j: int, matching: Matching) -> np.ndarray:
    """``Q``: objects from which an alternating path reaches an object that the matching leaves free.

    One reverse search from the free objects. For a maximum matching of a hypothesis set ``S`` the result depends on
    ``S`` only, and a further hypothesis raises the rank of ``S`` exactly when it can match a member of ``Q``.
    """
    inside = matching.of_obj < 0
    queue = deque(int(g) for g in np.flatnonzero(inside))
    matched = np.flatnonzero(matching.of_hyp >= 0)
    while queue:
        g = queue.popleft()
        for a in matched:
            if graph.depth[a, g] >= j:
                held = int(matching.of_hyp[a])
                if not inside[held]:
                    inside[held] = True
                    queue.append(held)
    return inside


def maximum_matching(graph: LadderGraph, j: int, hypotheses: np.ndarray | list[int] | None = None) -> Matching:
    """A maximum matching of the given hypotheses (all by default) at threshold ``j``."""
    matching = Matching.empty(graph)
    for i in range(graph.n_hypotheses) if hypotheses is None else hypotheses:
        augment(graph, j, matching, int(i))
    return matching


def rank(graph: LadderGraph, j: int, hypotheses: np.ndarray | list[int] | None = None) -> int:
    """``r_{u_j}(S)``: the size of a maximum matching of ``S`` at threshold ``j``."""
    return maximum_matching(graph, j, hypotheses).size


def ranks(graph: LadderGraph, hypotheses: np.ndarray | list[int] | None = None) -> np.ndarray:
    """``(r_{u_1}(S), ..., r_{u_k}(S))``. The matching found at one threshold stays valid at every lower one."""
    out = np.zeros(graph.k, dtype=np.int64)
    matching = Matching.empty(graph)
    pool = [int(i) for i in (range(graph.n_hypotheses) if hypotheses is None else hypotheses)]
    for j in range(graph.k, 0, -1):
        for i in pool:
            if matching.of_hyp[i] < 0:
                augment(graph, j, matching, i)
        out[j - 1] = matching.size
    return out


def is_independent(graph: LadderGraph, j: int, hypotheses: np.ndarray | list[int]) -> bool:
    """Whether all given hypotheses can be matched at once at threshold ``j`` (independence in the matroid)."""
    matching = Matching.empty(graph)
    return all(augment(graph, j, matching, int(i)) for i in hypotheses)


def coverage(graph: LadderGraph, omega: np.ndarray, hypotheses: np.ndarray | list[int] | None = None) -> float:
    """``F(S) = sum_u w_u r_u(S)``."""
    return float(np.dot(omega, ranks(graph, hypotheses)))
