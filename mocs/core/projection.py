"""The projected target: the valid target nearest the current predictions.

Cross-entropy is affine in its target and every valid target carries the same multiset of levels, so the valid target
nearest the predictions maximizes the linear objective ``<T, z>`` over chains of bases. For one component:

1.  the self-consistent greedy ``T*`` (Algorithm 1 under the order of the scores) is the incumbent;
2.  it is returned at once when a structural test proves it optimal: one object, one run, nested greedy bases, or a
    chain that is forced;
3.  otherwise the component program is solved. An integral optimum closes the search at the root, and a fractional one
    starts a best-bound branch-and-bound on the variable with the largest ``w_j |z_i|``;
4.  the search ends at certified closure or at a node or time cap, and then the validated bound of the open nodes
    minus the value of the incumbent is the certified gap.

Every output is a valid target. Two cheaper generators, LP-order rounding and the step-deviation search, are here too.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field, replace
from itertools import count

import numpy as np

from .. import native
from .certificate import Certificate, Leaf
from .chains import greedy_basis, is_chain_of_bases, objective
from .graph import LadderGraph
from .matching import Matching, augment, free_set
from .oracle import OracleResult, convention, run_oracle
from .profile import Profile
from .program import ComponentProgram, store_logits


@dataclass(frozen=True)
class SolverOptions:
    """Limits of the certified search."""

    node_cap: int = 200
    time_cap: float = 0.020
    """Seconds of branching after the root program; ``float('inf')`` disables the clock."""
    gap_tolerance: float = 1e-9
    """Nats within which a validated bound counts as met."""
    decimals: int = 9
    """Decimal grid on which logits enter the exact arithmetic."""
    presolve: bool = True
    """Remove hypotheses that an exchange argument proves unnecessary before solving the program."""
    keep_certificate: bool = False
    """Store a replayable certificate of the full component (this skips the presolve)."""


@dataclass
class ComponentTarget:
    """Projected target of one component."""

    depth: np.ndarray
    how: str
    """``one_object``, ``one_run``, ``nested``, ``forced``, ``root``, ``branched``, ``node_cap`` or ``time_cap``."""
    gap: float = 0.0
    """Certified gap ``gamma_C`` in nats (0 at closure)."""
    nodes: int = 0
    root_bound: float | None = None
    fractional_root: bool = False
    certificate: Certificate | None = field(default=None, repr=False)


# -- structural shortcuts --------------------------------------------------------------------------------------------
def is_forced(graph: LadderGraph, depth: np.ndarray, total: np.ndarray) -> bool:
    """Whether only one chain of bases exists: at every threshold the extension of the basis above has no choice."""
    matching = Matching.empty(graph)
    for j in range(graph.k, 0, -1):
        inside = free_set(graph, j, matching)
        held = depth > j
        able = ((graph.depth >= j) & inside[None, :]).any(axis=1) & ~held
        if able.sum() != total[j - 1] - held.sum():
            return False
        for i in np.flatnonzero(depth == j):
            augment(graph, j, matching, int(i))
    return True


def shortcut(graph: LadderGraph, greedy: OracleResult, order: np.ndarray) -> str | None:
    """Name of the first structural test that proves the greedy chain optimal, or None."""
    if graph.n_objects == 1:
        return "one_object"
    if np.unique(greedy.depth[greedy.depth > 0]).size <= 1:
        return "one_run"
    if all(
        np.array_equal(greedy_basis(graph, j, order), np.flatnonzero(greedy.depth >= j))
        for j in range(1, graph.k + 1)
        if greedy.ranks[j - 1] > 0
    ):
        return "nested"
    return "forced" if is_forced(graph, greedy.depth, greedy.ranks) else None


def exchange_presolve(graph: LadderGraph, order: np.ndarray) -> np.ndarray:
    """Hypotheses that some projection uses: drop ``a`` when the hypotheses that dominate it already span it.

    ``b`` dominates ``a`` when it precedes ``a`` in the order (so its logit is no smaller) and reaches every object at
    least as deep. If ``a`` lies in the span of its dominators at the lowest threshold, a circuit through ``a`` and
    dominators exists there, so every chain that uses ``a`` leaves one dominator ``b`` of that circuit out. Handing
    ``a``'s depth and partners to ``b`` keeps the chain valid and cannot lower ``<T, z>``. Removing hypotheses from the
    end of the order repeats the argument, so one projection survives.
    """
    order = np.asarray(order, dtype=np.int64)
    if native.available():
        keep = np.empty(graph.n_hypotheses, dtype=np.uint8)
        dense = np.ascontiguousarray(graph.depth, dtype=np.uint8)
        native.library().mocs_presolve(*graph.depth.shape, dense, order.astype(np.int32), keep)
        return np.flatnonzero(keep)
    kept = []
    for t, a in enumerate(order):
        earlier = order[:t]
        dominators = earlier[(graph.depth[earlier] >= graph.depth[a]).all(axis=1)]
        matching = Matching.empty(graph)
        for b in dominators:
            augment(graph, 1, matching, int(b))
        if augment(graph, 1, matching, int(a)):
            kept.append(int(a))
    return np.sort(np.array(kept, dtype=np.int64))


# -- generators ------------------------------------------------------------------------------------------------------
def self_consistent(
    graph: LadderGraph, profile: Profile, logits: np.ndarray, native_scores: np.ndarray | None = None
) -> OracleResult:
    """``T*``: the oracle under the order of the scorer's own predictions."""
    return run_oracle(graph, profile, convention(logits, native_scores))


def round_by_levels(graph: LadderGraph, profile: Profile, levels: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Oracle under the order of fractional levels (ties by logit): the primal step of LP-order rounding."""
    order = np.lexsort((np.arange(logits.size), -np.asarray(logits, dtype=np.float64), -np.round(levels, 9)))
    return run_oracle(graph, profile, order).depth


def lp_order_rounding(
    graph: LadderGraph, profile: Profile, logits: np.ndarray, native_scores: np.ndarray | None = None, decimals: int = 9
) -> ComponentTarget:
    """Solve the root program only, run the oracle in the order of its fractional levels, keep the better of that and ``T*``."""
    greedy = self_consistent(graph, profile, logits, native_scores)
    program = ComponentProgram(graph, profile, store_logits(logits, decimals), decimals, greedy.ranks)
    root = program.solve()
    depth = greedy.depth
    rounded = round_by_levels(graph, profile, program.fractional_levels(root.x), np.asarray(logits, dtype=np.float64))
    if program.value(rounded) > program.value(depth):
        depth = rounded
    gap = max(0.0, program.to_float(root.bound - program.value(depth)))
    fractional = bool(program.fractional(root.x))
    return ComponentTarget(depth, "lp_order", gap, 1, program.to_float(root.bound), fractional)


def step_deviation(
    graph: LadderGraph, profile: Profile, logits: np.ndarray, native_scores: np.ndarray | None = None, rounds: int = 3
) -> ComponentTarget:
    """Local search over the oracle's trajectory.

    Each round tries, for every step and every other candidate of that step, the trajectory that keeps the earlier
    steps, forces the candidate and lets the scores decide the rest; it moves to the best completion while that helps.
    """
    order = convention(logits, native_scores)
    current = run_oracle(graph, profile, order)
    value = objective(current.depth, logits, profile.levels)
    for _ in range(rounds):
        best_value, best = value, None
        for t in range(len(current.executed)):
            prefix = current.executed[:t]
            top = int(current.depth[current.executed[t]])
            matching = Matching.empty(graph)
            for i in prefix:
                augment(graph, top, matching, i)
            inside = free_set(graph, top, matching)
            able = np.flatnonzero(((graph.depth >= top) & inside[None, :]).any(axis=1) & (matching.of_hyp < 0))
            for i in able:
                if i == current.executed[t]:
                    continue
                forced = [*prefix, int(i)]
                rest = [int(a) for a in order if a not in set(forced)]
                candidate = run_oracle(graph, profile, forced + rest)
                v = objective(candidate.depth, logits, profile.levels)
                if v > best_value + 1e-12:
                    best_value, best = v, candidate
        if best is None:
            break
        current, value = best, best_value
    return ComponentTarget(current.depth, "step_deviation")


# -- certified search -----------------------------------------------------------------------------------------------
def project_component(
    graph: LadderGraph,
    profile: Profile,
    logits: np.ndarray,
    native_scores: np.ndarray | None = None,
    options: SolverOptions = SolverOptions(),
    greedy: np.ndarray | None = None,
) -> ComponentTarget:
    """``T#`` of one component at certified closure, otherwise a valid target with a certified gap.

    ``greedy`` hands over the depth vector of ``T*`` when the caller has it and has already run the structural tests.
    """
    logits = np.asarray(logits)
    order = convention(logits, native_scores)
    reason = None
    if greedy is None:
        trajectory = run_oracle(graph, profile, order)
        greedy = trajectory.depth
        if not trajectory.executed:
            return ComponentTarget(greedy, "background")
        reason = shortcut(graph, trajectory, order)
        if reason is not None and not options.keep_certificate:
            return ComponentTarget(greedy, reason)

    if options.presolve and not options.keep_certificate:
        kept = exchange_presolve(graph, order)
        if kept.size < graph.n_hypotheses:
            # the greedy executes no removed hypothesis: its dominators come first and span it at every threshold
            native_kept = None if native_scores is None else np.asarray(native_scores)[kept]
            inner = replace(options, presolve=False)
            reduced = project_component(graph.subgraph(kept), profile, logits[kept], native_kept, inner, greedy[kept])
            depth = np.zeros(graph.n_hypotheses, dtype=np.int64)
            depth[kept] = reduced.depth
            reduced.depth = depth
            return reduced

    total = np.array([(greedy >= j).sum() for j in range(1, graph.k + 1)])
    stored = store_logits(logits, options.decimals)
    program = ComponentProgram(graph, profile, stored, options.decimals, total)
    as_float = np.array([v / 10**options.decimals for v in stored])
    incumbent, value = greedy, program.value(greedy)
    tolerance = max(0, round(options.gap_tolerance * program.scale))

    leaves: list[Leaf] = []
    order_of = count()
    root = program.solve()
    nodes = 1
    fractional_root = bool(program.fractional(root.x))
    # heap entries: (-bound, tie, path, solution); the largest bound is examined first
    heap = [(-root.bound, next(order_of), (), root)]
    how = "root"
    start = time.perf_counter()
    while heap:
        negative_bound, _, path, solution = heapq.heappop(heap)
        for depth in _primal(program, profile, solution.x, as_float):
            v = program.value(depth)
            if v > value and is_chain_of_bases(graph, depth, total):
                incumbent, value = depth, v
        if -negative_bound <= value + tolerance:
            leaves.append(Leaf(list(path), "bound", solution.dual))
            continue
        if nodes >= options.node_cap or time.perf_counter() - start > options.time_cap:
            how = "node_cap" if nodes >= options.node_cap else "time_cap"
            heapq.heappush(heap, (negative_bound, next(order_of), path, solution))
            break
        candidates = program.fractional(solution.x)
        if not candidates:  # integral within tolerance: the residue is rounding of the dual on the grid
            leaves.append(Leaf(list(path), "bound", solution.dual))
            continue
        how = "branched"
        i, j = candidates[0]
        for fixed in (1, 0):
            child_path = (*path, (i, j, fixed))
            child = program.solve({(a, b): v for a, b, v in child_path})
            nodes += 1
            if child.feasible:
                heapq.heappush(heap, (-child.bound, next(order_of), child_path, child))
            else:
                leaves.append(Leaf(list(child_path), "empty", child.dual))
    open_bound = max((-entry[0] for entry in heap), default=value)
    leaves += [Leaf(list(path), "bound", solution.dual) for _, _, path, solution in heap]
    gap = max(0, open_bound - value)
    certificate = None
    if options.keep_certificate:
        certificate = Certificate(
            graph.depth.tolist(), graph.k, [str(w) for w in profile.weights], stored, options.decimals,
            [int(d) for d in incumbent], leaves,
        )  # fmt: skip
    return ComponentTarget(
        incumbent,
        reason if reason is not None else how,
        program.to_float(gap) if gap > tolerance else 0.0,
        nodes,
        program.to_float(root.bound),
        fractional_root,
        certificate,
    )


def _primal(program: ComponentProgram, profile: Profile, x: np.ndarray, logits: np.ndarray) -> list[np.ndarray]:
    """Chains read off a relaxation: the solution itself when integral, and LP-order rounding."""
    if not program.fractional(x):
        return [program.chain(x)]
    return [round_by_levels(program.graph, profile, program.fractional_levels(x), logits)]


def projection_value(graph: LadderGraph, profile: Profile, logits: np.ndarray) -> tuple[float, np.ndarray]:
    """Exhaustive optimum of ``<T, z>`` over the valid targets of a small graph."""
    from .chains import enumerate_chains

    best, arg = -np.inf, None
    for depth in enumerate_chains(graph):
        v = objective(depth, logits, profile.levels)
        if v > best:
            best, arg = v, depth
    if arg is None:
        raise ValueError("no chain of bases exists for an empty graph")
    return best, arg
