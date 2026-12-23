"""What the single-assignment ladder family leaves on a fixed list.

Members of the family fix one partial matching per image and class and score each matched hypothesis by the ladder of
its partner. The oracle minus any member bounds the headroom ``H*`` from above; three references are computed: a
maximum-weight assignment (R1), the partners of the official matcher (R2), and a coordinate search (R3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.assignment import assign, is_expressible
from ..core.engine import label_image
from ..core.graph import LadderGraph
from ..core.matching import ranks
from ..core.oracle import singleton_values
from ..core.profile import Profile
from ..evaluation.ap import ImageResult, evaluate

Pairs = list[tuple[int, int]]


@dataclass
class Headroom:
    """Average precision of the oracle and of the references, and the bound on what the family leaves."""

    oracle: float
    references: dict[str, float]
    non_expressible: float
    """Object-threshold mass (points) of the components that no single matching covers at every threshold."""

    @property
    def bound(self) -> float:
        """Upper bound of ``H*`` in AP points: the gap to the best reference."""
        return self.oracle - max(self.references.values())


def family_scores(graph: LadderGraph, profile: Profile, pairs: Pairs, native: np.ndarray) -> np.ndarray:
    """Scores of the member that fixes ``pairs``: partner ladders, ties by the native order."""
    level = np.zeros(graph.n_hypotheses)
    for i, g in pairs:
        level[i] = profile.levels[graph.depth[i, g]]
    return with_native_ties(level, native)


def with_native_ties(level: np.ndarray, native: np.ndarray) -> np.ndarray:
    """Break ties of a level score by the native score, within and across images, without crossing a level."""
    native = np.asarray(native, dtype=np.float64)
    return level + 1e-7 * native / (1.0 + np.abs(native))


def official_partners(graph: LadderGraph, profile: Profile, native: np.ndarray) -> Pairs:
    """Partners that the official matcher gives at the lowest threshold in the order of singleton values."""
    order = np.lexsort((-np.asarray(native, dtype=np.float64), -singleton_values(graph, profile)))
    taken: set[int] = set()
    pairs: Pairs = []
    for i in order:
        free = [g for g in graph.neighbours(int(i), 1) if g not in taken]
        if free:
            g = max(free, key=lambda o: (float(graph.similarity[i, o]), o))
            taken.add(g)
            pairs.append((int(i), g))
    return pairs


def partial_matchings(graph: LadderGraph, limit: int = 4096) -> list[Pairs] | None:
    """Every partial matching of a component at the lowest threshold, or None when there are more than ``limit``."""
    out: list[Pairs] = []

    def extend(i: int, used: frozenset[int], pairs: Pairs) -> bool:
        if i == graph.n_hypotheses:
            out.append(list(pairs))
            return len(out) <= limit
        if not extend(i + 1, used, pairs):
            return False
        return all(extend(i + 1, used | {g}, [*pairs, (i, g)]) for g in graph.neighbours(i, 1) if g not in used)

    return out if extend(0, frozenset(), []) else None


def single_edge_changes(graph: LadderGraph, pairs: Pairs) -> list[Pairs]:
    """Matchings reached from ``pairs`` by moving, adding or removing one pair."""
    out = []
    current = dict(pairs)
    for i in range(graph.n_hypotheses):
        if i in current:
            out.append([(a, g) for a, g in pairs if a != i])
        for g in graph.neighbours(i, 1):
            if current.get(i) != g:
                out.append([(a, o) for a, o in pairs if a != i and o != g] + [(i, g)])
    return out


def headroom(
    images: list[ImageResult], profile: Profile, budget: int | None = 100, exact: bool = True, sweeps: int = 5,
    search: bool = True,
) -> Headroom:  # fmt: skip
    """Oracle, references R1 to R3 and the non-expressible mass of a set of lists."""
    graphs = [image.ladder(profile).dense() for image in images]
    parts = [graph.components() for graph in graphs]
    executed = [label_image(image.ladder(profile), profile, image.score, generator="greedy").levels for image in images]
    oracle = [image.with_scores(with_native_ties(level, image.score)) for image, level in zip(images, executed)]

    def score(members: list[Pairs]) -> float:
        lists = [
            image.with_scores(family_scores(graph, profile, pairs, image.score))
            for image, graph, pairs in zip(images, graphs, members)
        ]
        return evaluate(lists, profile, budget, exact).ap

    first = [assign(graph, profile, image.score, "astar") for graph, image in zip(graphs, images)]
    second = [official_partners(graph, profile, image.score) for graph, image in zip(graphs, images)]
    references = {"R1": score(first), "R2": score(second)}

    blocked, total = 0.0, 0.0
    hard: list[tuple[float, int, int]] = []
    for x, (graph, components) in enumerate(zip(graphs, parts)):
        total += graph.n_objects
        for c, (hyps, objs) in enumerate(components):
            part = graph.subgraph(hyps, objs)
            if objs.size > 1:
                hard.append((-float(np.dot(profile.omega, ranks(part))), x, c))
                if not is_expressible(part):
                    blocked += objs.size
    if search:
        members = [list(p) for p in (first if references["R1"] >= references["R2"] else second)]
        best = max(references.values())
        for _ in range(sweeps):
            moved = False
            for _, x, c in sorted(hard):
                hyps, objs = parts[x][c]
                part = graphs[x].subgraph(hyps, objs)
                outside = [(i, g) for i, g in members[x] if i not in set(hyps.tolist())]
                local = {int(h): a for a, h in enumerate(hyps)}
                position = {int(g): a for a, g in enumerate(objs)}
                inside = [(local[i], position[g]) for i, g in members[x] if i in local]
                for candidate in partial_matchings(part) or single_edge_changes(part, inside):
                    trial = outside + [(int(hyps[i]), int(objs[g])) for i, g in candidate]
                    value = score([*members[:x], trial, *members[x + 1 :]])
                    if value > best + 1e-9:
                        best, moved, members[x] = value, True, trial
            if not moved:
                break
        references["R3"] = best
    return Headroom(evaluate(oracle, profile, budget, exact).ap, references, 100 * blocked / max(total, 1))
