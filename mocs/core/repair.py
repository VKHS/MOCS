"""Class conflicts: what zeroing loses and the repair that never keeps less.

An anchor whose pairs execute in two classes keeps one level and zeroes the other. The functions here measure the
level mass this leaves on the table and implement the class-exclusive repair, which reserves every shared anchor for
one class *before* projecting, so its targets are conflict-free and valid on the lists they are computed on.
Training uses zeroing; the repair is an offline tool.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .graph import LadderGraph
from .matching import ranks
from .profile import Profile
from .projection import SolverOptions
from .target import matching_target


@dataclass
class ClassLists:
    """One ladder graph per class on a common set of anchors (row ``a`` of every graph is anchor ``a``)."""

    graphs: list[LadderGraph]
    logits: list[np.ndarray]
    profile: Profile

    @property
    def n_anchors(self) -> int:
        return self.graphs[0].n_hypotheses

    def shared(self) -> np.ndarray:
        """Anchors that reach objects of two or more classes."""
        reaches = np.stack([(g.depth > 0).any(axis=1) for g in self.graphs])
        return np.flatnonzero(reaches.sum(axis=0) >= 2)

    def restricted(self, c: int, keep: np.ndarray) -> LadderGraph:
        """Class ``c`` with the edges of the anchors outside ``keep`` removed."""
        depth = np.where(keep[:, None], self.graphs[c].depth, 0)
        return LadderGraph(depth, self.graphs[c].k)

    def mass(self, c: int, keep: np.ndarray) -> float:
        """``V_c``: level mass of any valid target of class ``c`` on the kept anchors."""
        return float(np.dot(self.profile.omega, ranks(self.restricted(c, keep))))

    def targets(self, keep: list[np.ndarray]) -> np.ndarray:
        """Projected levels of every class on its kept anchors, ``levels[c, a]``."""
        options = SolverOptions(time_cap=float("inf"))
        return np.stack([
            matching_target(self.restricted(c, keep[c]), self.profile, self.logits[c], options=options).levels
            for c in range(len(self.graphs))
        ])  # fmt: skip


def zeroing(levels: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Exception 2: every anchor keeps its largest level (ties: larger logit, then lower class)."""
    out = np.zeros_like(levels)
    for a in np.flatnonzero((levels > 0).any(axis=0)):
        c = max(range(levels.shape[0]), key=lambda c: (levels[c, a], logits[c][a] if levels[c, a] > 0 else -np.inf, -c))
        out[c, a] = levels[c, a]
    return out


def shortfall(graph: LadderGraph, profile: Profile, depth: np.ndarray, anchor: int) -> float:
    """Level mass lost by zeroing one anchor against the best valid target without it.

    ``sum_u w_u (1{i in B_u} - (r_u(E) - r_u(E - i)))``: the weight of the thresholds at which the anchor is in the basis
    although the rank would not drop without it. It is at most the zeroed level.
    """
    keep = np.arange(graph.n_hypotheses) != anchor
    drop = ranks(graph) - ranks(LadderGraph(np.where(keep[:, None], graph.depth, 0), graph.k))
    member = np.arange(1, graph.k + 1) <= depth[anchor]
    return float(np.dot(profile.omega, member.astype(float) - drop))


def keep_masks(lists: ClassLists, assignment: dict[int, int]) -> list[np.ndarray]:
    """Anchors each class may use when every shared anchor is reserved for one class."""
    keep = [np.ones(lists.n_anchors, dtype=bool) for _ in lists.graphs]
    for a, chosen in assignment.items():
        for c in range(len(lists.graphs)):
            keep[c][a] = c == chosen
    return keep


def assignment_mass(lists: ClassLists, assignment: dict[int, int]) -> float:
    """``M(alpha) = sum_c V_c(E_c^alpha)``."""
    return sum(lists.mass(c, keep) for c, keep in enumerate(keep_masks(lists, assignment)))


def survivors_assignment(lists: ClassLists, kept_levels: np.ndarray) -> dict[int, int]:
    """``alpha_Z``: every shared anchor goes to the class where it is still positive after zeroing.

    Shared anchors without a level go to the class in which they reach the highest threshold.
    """
    out: dict[int, int] = {}
    for a in lists.shared():
        if (kept_levels[:, a] > 0).any():
            out[int(a)] = int(kept_levels[:, a].argmax())
        else:
            out[int(a)] = int(np.argmax([g.depth[a].max(initial=0) for g in lists.graphs]))
    return out


def improve_assignment(lists: ClassLists, assignment: dict[int, int]) -> dict[int, int]:
    """Single-anchor moves while one of them raises the mass; a local optimum is within half of the best."""
    current, mass = dict(assignment), assignment_mass(lists, assignment)
    improved = True
    while improved:
        improved = False
        for a in current:
            for c, graph in enumerate(lists.graphs):
                if c == current[a] or not (graph.depth[a] > 0).any():
                    continue
                moved = {**current, a: c}
                value = assignment_mass(lists, moved)
                if value > mass + 1e-12:
                    current, mass, improved = moved, value, True
    return current


def best_assignment(lists: ClassLists) -> tuple[dict[int, int], float]:
    """Exhaustive best class assignment of the shared anchors of a small image."""
    shared = [int(a) for a in lists.shared()]
    options = [[c for c, g in enumerate(lists.graphs) if (g.depth[a] > 0).any()] for a in shared]
    best = max((dict(zip(shared, pick)) for pick in product(*options)), key=lambda a: assignment_mass(lists, a))
    return best, assignment_mass(lists, best)


def class_exclusive_repair(lists: ClassLists, local_moves: bool = False) -> np.ndarray:
    """Conflict-free valid levels ``[c, a]`` whose mass is at least what zeroing keeps."""
    everyone = [np.ones(lists.n_anchors, dtype=bool) for _ in lists.graphs]
    kept = zeroing(lists.targets(everyone), np.stack(lists.logits))
    assignment = survivors_assignment(lists, kept)
    if local_moves:
        assignment = improve_assignment(lists, assignment)
    return lists.targets(keep_masks(lists, assignment))


def pairwise_repair(lists: ClassLists) -> np.ndarray:
    """Delete the losing pairs, project again, repeat until no conflict remains (can end below zeroing)."""
    keep = [np.ones(lists.n_anchors, dtype=bool) for _ in lists.graphs]
    logits = np.stack(lists.logits)
    while True:
        levels = lists.targets(keep)
        lost = (levels > 0) & (zeroing(levels, logits) == 0)
        if not lost.any():
            return levels
        for c, a in np.argwhere(lost):
            keep[c][a] = False


def agnostic_bound(lists: ClassLists) -> float:
    """``sum_u w_u rho_u``: the matching number of the class-agnostic graph, a bound on every repair."""
    joined = LadderGraph(np.hstack([g.depth for g in lists.graphs]), lists.graphs[0].k)
    return float(np.dot(lists.profile.omega, ranks(joined)))
