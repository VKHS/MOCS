"""MOCS-2: where the second hypothesis of an anchor is regressed.

Three candidate sets are kept apart. The *reference set* holds the primary hypotheses only; its chain, its coherent
matchings and its free sets decide the destination of every second hypothesis. The *enlarged set* adds the second
hypotheses and decides their levels. Reading destinations from the primaries alone keeps a second hypothesis from
removing its own target by reaching it, and from depending on what the other second hypotheses currently do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chains import carriers, coherent_matchings, free_sets
from .graph import LadderGraph
from .matching import Matching, augment, free_set
from .oracle import convention, run_oracle
from .profile import Profile

ROUTING_RULES = ("free", "neighbourhood", "unassigned", "nearest", "lone_gain", "greedy")


@dataclass
class ReferenceChain:
    """The primaries' own chain: levels, top partners, free sets and what its matchings leave unassigned."""

    graph: LadderGraph
    profile: Profile
    depth: np.ndarray
    partner: np.ndarray
    """``g1(i)``, or -1 when the primary carries no reference level."""
    free: np.ndarray
    """``free[j-1, g] = 1{g in Q_{u_j}(E1)}``."""
    unmatched: np.ndarray
    """``unmatched[j-1, g]``: the reference matching at threshold ``j`` leaves object ``g`` without a partner."""
    order: np.ndarray
    """Primaries by decreasing score."""


def reference_chain(graph: LadderGraph, profile: Profile, logits: np.ndarray, native: np.ndarray | None = None) -> ReferenceChain:
    """Algorithm 1 in teacher mode on the primaries under their own scores, with its coherent matchings."""
    order = convention(logits, native)
    depth = run_oracle(graph, profile, order).depth
    family = coherent_matchings(graph, depth, order)
    return ReferenceChain(
        graph, profile, depth, carriers(depth, family).partner, free_sets(graph, family),
        np.stack([m.of_obj < 0 for m in family]), order,
    )  # fmt: skip


def gate_objects(similarity: np.ndarray, partner: np.ndarray, gate: float, allowed: np.ndarray | None = None) -> np.ndarray:
    """``D[i, g]``: destinations open to the second hypothesis of primary ``i``: similar enough, not its own partner."""
    inside = np.asarray(similarity, dtype=np.float64) >= gate
    if allowed is not None:
        inside &= allowed
    held = np.flatnonzero(partner >= 0)
    inside[held, partner[held]] = False
    return inside


def _scan(eligible: np.ndarray, inside: np.ndarray, similarity: np.ndarray) -> np.ndarray:
    """Most similar eligible gate object at the highest threshold that offers one, else -1.

    ``eligible[j-1, g]`` marks the objects a rule accepts at threshold ``j``.
    """
    n = inside.shape[0]
    chosen = np.full(n, -1, dtype=np.int64)
    score = np.where(inside, np.asarray(similarity, dtype=np.float64), -np.inf)
    for j in range(eligible.shape[0], 0, -1):
        candidate = np.where(eligible[j - 1][None, :], score, -np.inf)
        found = np.isfinite(candidate).any(axis=1) & (chosen < 0)
        chosen[found] = candidate[found].argmax(axis=1)
    return chosen


def destinations(
    reference: ReferenceChain,
    similarity: np.ndarray,
    gate: float = 0.3,
    rule: str = "free",
    allowed: np.ndarray | None = None,
    object_depth: np.ndarray | None = None,
) -> np.ndarray:
    """``g'(i)`` for every primary, or -1 when no eligible object exists.

    ``free`` is the rule of MOCS-2. The others need no second hypothesis either; ``neighbourhood``, ``lone_gain`` and
    ``greedy`` reason about a box placed exactly on an object and need ``object_depth[g, x]``, the ladder depth of
    the similarity between objects ``g`` and ``x``.
    """
    inside = gate_objects(similarity, reference.partner, gate, allowed)
    if inside.shape[1] == 0:
        return np.full(inside.shape[0], -1, dtype=np.int64)
    k = reference.profile.k
    if rule == "free":
        return _scan(reference.free, inside, similarity)
    if rule == "unassigned":
        return _scan(reference.unmatched, inside, similarity)
    if rule == "nearest":
        return _scan(np.ones((1, inside.shape[1]), dtype=bool), inside, similarity)
    if object_depth is None:
        raise ValueError(f"rule {rule!r} needs the ladder depths between objects")
    if rule == "neighbourhood":
        meets = np.stack([((object_depth >= j) & reference.free[j - 1][None, :]).any(axis=1) for j in range(1, k + 1)])
        return _scan(meets, inside, similarity)
    if rule == "lone_gain":
        gain = placement_gains(reference.graph, reference.profile, object_depth, [])
        value = np.where(inside, gain[None, :] + 1e-9 * np.asarray(similarity, dtype=np.float64), 0.0)
        best = value.argmax(axis=1)
        return np.where((inside & (gain > 0)[None, :]).any(axis=1), best, -1)
    if rule == "greedy":
        return greedy_destinations(reference, similarity, inside, object_depth)
    raise ValueError(f"unknown routing rule {rule!r}; choose from {ROUTING_RULES}")


def placement_gains(graph: LadderGraph, profile: Profile, object_depth: np.ndarray, placed: list[int]) -> np.ndarray:
    """Coverage gained by one more box placed exactly on each object, given the boxes already placed."""
    current = graph if not placed else LadderGraph(np.vstack([graph.depth, object_depth[placed]]), graph.k)
    gains = np.zeros(graph.n_objects)
    matching = Matching.empty(current)
    for j in range(graph.k, 0, -1):
        for i in range(current.n_hypotheses):
            if matching.of_hyp[i] < 0:
                augment(current, j, matching, i)
        inside = free_set(current, j, matching)
        gains += profile.omega[j - 1] * ((object_depth >= j) & inside[None, :]).any(axis=1)
    return gains


def greedy_destinations(
    reference: ReferenceChain, similarity: np.ndarray, inside: np.ndarray, object_depth: np.ndarray
) -> np.ndarray:
    """Coordinated destinations: primaries by decreasing score, each taking the placement with the largest gain.

    The coverage of a set of placements is monotone and submodular and each primary places one box, so the greedy
    configuration gains at least half of what the best one gains.
    """
    chosen = np.full(inside.shape[0], -1, dtype=np.int64)
    placed: list[int] = []
    gain = placement_gains(reference.graph, reference.profile, object_depth, placed)
    for i in reference.order:
        options = np.flatnonzero(inside[i] & (gain > 1e-12))
        if not options.size:
            continue
        g = max(options, key=lambda o: (round(gain[o], 9), float(similarity[i, o]), -o))
        chosen[i] = g
        placed.append(int(g))
        gain = placement_gains(reference.graph, reference.profile, object_depth, placed)
    return chosen


def anchor_destinations(
    reference: ReferenceChain,
    similarity: np.ndarray,
    anchors: np.ndarray,
    gate: float = 0.3,
    rule: str = "free",
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One destination per physical hypothesis: ``(anchor ids, g'(a))``, with -1 where the gate offers nothing.

    A second hypothesis has one box, while its anchor can own primary pairs in several classes. The gates of these
    pairs are pooled, and every object that one of them already holds in the reference chain is excluded, so for one
    class per anchor this is :func:`destinations`.
    """
    if rule not in ("free", "unassigned", "nearest"):
        raise ValueError(f"rule {rule!r} is defined for one class per anchor only")
    ids, group = np.unique(np.asarray(anchors, dtype=np.int64), return_inverse=True)
    inside = np.asarray(similarity, dtype=np.float64) >= gate
    if allowed is not None:
        inside &= allowed
    pooled = np.zeros((ids.size, inside.shape[1]), dtype=bool)
    np.logical_or.at(pooled, group, inside)
    held = np.flatnonzero(reference.partner >= 0)
    pooled[group[held], reference.partner[held]] = False
    first = np.zeros(ids.size, dtype=np.int64)
    first[group[::-1]] = np.arange(group.size)[::-1]  # all pairs of an anchor share its box
    if pooled.shape[1] == 0:
        return ids, np.full(ids.size, -1, dtype=np.int64)
    eligible = {
        "free": reference.free,
        "unassigned": reference.unmatched,
        "nearest": np.ones((1, pooled.shape[1]), dtype=bool),
    }[rule]
    return ids, _scan(eligible, pooled, np.asarray(similarity)[first])
