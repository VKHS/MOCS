"""Algorithm 2: levels, regression partners, support pairs and free sets of one image."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .chains import carriers, coherent_matchings, free_sets
from .graph import LadderGraph
from .oracle import convention, run_oracle
from .profile import Profile
from .projection import (
    ComponentTarget,
    SolverOptions,
    lp_order_rounding,
    project_component,
    self_consistent,
    step_deviation,
)

GENERATORS = ("projection", "greedy", "lp_order", "step_deviation", "native")


@dataclass
class ImageTarget:
    """What the matching oracle returns for one image."""

    depth: np.ndarray
    """Ladder depth of every hypothesis in the chain of bases (0 for unexecuted ones)."""
    levels: np.ndarray
    """Target levels ``T(i)``."""
    partner: np.ndarray
    """Top partner ``g+(i)`` of every carrier, -1 otherwise."""
    support: np.ndarray
    """Sorted rows ``(i, j, g)``: at threshold ``j`` the chain matches carrier ``i`` to an object ``g != g+(i)``."""
    free: np.ndarray
    """``free[j-1, g] = 1{g in Q_{u_j}(E)}``."""
    gap: float = 0.0
    """Certified gap of the image in nats, summed over components."""
    how: Counter = field(default_factory=Counter)
    """How the components were closed."""

    @property
    def mass(self) -> float:
        """Total level mass, equal to the coverage ``F(E)`` for every valid target."""
        return float(self.levels.sum())


def generate(
    graph: LadderGraph,
    profile: Profile,
    logits: np.ndarray,
    native: np.ndarray | None,
    generator: str,
    options: SolverOptions,
) -> ComponentTarget:
    """Valid target of one component by the chosen generator."""
    if generator == "projection":
        return project_component(graph, profile, logits, native, options)
    if generator == "greedy":
        return ComponentTarget(self_consistent(graph, profile, logits, native).depth, "greedy")
    if generator == "native":
        if native is None:
            raise ValueError("the native convention needs an external score")
        return ComponentTarget(run_oracle(graph, profile, convention(native)).depth, "native")
    if generator == "lp_order":
        return lp_order_rounding(graph, profile, logits, native, options.decimals)
    if generator == "step_deviation":
        return step_deviation(graph, profile, logits, native)
    raise ValueError(f"unknown generator {generator!r}; choose from {GENERATORS}")


def matching_target(
    graph: LadderGraph,
    profile: Profile,
    logits: np.ndarray,
    native: np.ndarray | None = None,
    generator: str = "projection",
    options: SolverOptions = SolverOptions(),
) -> ImageTarget:
    """Label the hypotheses of one image component by component (reference implementation of Algorithm 2)."""
    logits = np.asarray(logits, dtype=np.float64)
    n = graph.n_hypotheses
    depth = np.zeros(n, dtype=np.int64)
    partner = np.full(n, -1, dtype=np.int64)
    free = np.ones((graph.k, graph.n_objects), dtype=bool)  # an object no hypothesis reaches is free everywhere
    support: list[tuple[int, int, int]] = []
    gap, how = 0.0, Counter()
    for hyps, objs in graph.components():
        part = graph.subgraph(hyps, objs)
        z = logits[hyps]
        nat = None if native is None else np.asarray(native)[hyps]
        target = generate(part, profile, z, nat, generator, options)
        family = coherent_matchings(part, target.depth, convention(z, nat))
        read = carriers(target.depth, family)
        depth[hyps] = target.depth
        held = read.partner >= 0
        partner[hyps[held]] = objs[read.partner[held]]
        support += [(int(hyps[i]), j, int(objs[g])) for i, j, g in read.support]
        free[:, objs] = free_sets(part, family)
        gap += target.gap
        how[target.how] += 1
    rows = np.array(sorted(support), dtype=np.int64).reshape(-1, 3)
    return ImageTarget(depth, profile.level_of(depth), partner, rows, free, gap, how)
