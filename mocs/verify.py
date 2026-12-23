"""Recompute the numbers printed with the method, and test its statements by enumeration.

Every check names the statement it belongs to, the expected value and the value this package computes. The expected value
is the number the paper prints or, for an enumeration, the count its statement implies. The instances use exact
coordinates; the enumerations cover all small cases or random cases with a fixed seed.

    python -m mocs verify                 # all checks, a table on the terminal
    python -m mocs verify --output validation
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from . import scenes
from .core.assignment import assign, assignment_target, is_expressible
from .core.certificate import check_certificate
from .core.chains import (
    carriers,
    coherent_matchings,
    enumerate_chains,
    is_chain_of_bases,
    objective,
)
from .core.effective import Pairs, effective_target
from .core.engine import SparseLadder, label_image
from .core.graph import LadderGraph
from .core.matching import coverage, ranks
from .core.oracle import best_value, conditional_gains, convention, run_oracle, singleton_values
from .core.profile import Profile
from .core.program import ComponentProgram, store_logits
from .core.projection import SolverOptions, lp_order_rounding, project_component, step_deviation
from .core.repair import (
    ClassLists,
    agnostic_bound,
    assignment_mass,
    best_assignment,
    class_exclusive_repair,
    pairwise_repair,
    shortfall,
    zeroing,
)
from .core.second import destinations, gate_objects, placement_gains, reference_chain
from .core.target import matching_target
from .diagnostics.census import exact_iou, mask_sharing_threshold, oks_sharing_bounds
from .diagnostics.deficit import admission_split, candidate_deficit, tight_set, value_of_hypothesis
from .diagnostics.drift import drift_certificate, regret_bound
from .diagnostics.edits import best_configuration, configuration_coverage, fewest_moves, per_threshold_bound
from .diagnostics.headroom import headroom
from .evaluation.ap import ImageResult, evaluate, hits
from .stats import holm, interaction, p_from_interval, paired_interval, paired_p_value, shapley

AP = Profile.ap()
EXACT = SolverOptions(time_cap=float("inf"))
REPORTED = Path(__file__).with_name("data") / "reported.json"
"""Values printed in the paper, transcribed from its tables."""


@dataclass
class Check:
    """One comparison."""

    statement: str
    quantity: str
    expected: str
    computed: str
    passed: bool


Row = tuple[str, str, str, bool]
REGISTRY: list[tuple[str, Callable[[], list[Row]]]] = []


def check(statement: str):
    """Register a function that returns rows ``(quantity, expected, computed, passed)``."""

    def wrap(function: Callable[[], list[Row]]):
        REGISTRY.append((statement, function))
        return function

    return wrap


def same(quantity: str, printed: float, computed: float, digits: int) -> Row:
    """Compare a printed decimal with a computed value at the printed precision."""
    ok = abs(round(float(computed), digits) - printed) < 0.5 * 10**-digits
    return quantity, f"{printed:.{digits}f}", f"{float(computed):.{digits}f}", ok


def equal(quantity: str, expected, computed) -> Row:
    return quantity, str(expected), str(computed), expected == computed


def levels_text(levels) -> str:
    return "(" + ", ".join(f"{float(v):.3g}" for v in levels) + ")"


def cross_entropy(target: np.ndarray, p: np.ndarray) -> float:
    return float(-(target * np.log(p) + (1 - target) * np.log(1 - p)).sum())


def boxes(*rows) -> np.ndarray:
    return np.array(rows, dtype=float)


def single_class(score, similarity, ignore=None) -> ImageResult:
    similarity = np.asarray(similarity, dtype=float)
    return ImageResult(
        np.asarray(score, float), np.zeros(len(score), int), similarity, np.zeros(similarity.shape[1], int), ignore
    )


# -- worked examples ---------------------------------------------------------------------------------------------------
@check("Figure 1(a)-(d): one score, a ladder of matchings")
def ladder_of_matchings() -> list[Row]:
    example = scenes.pair_and_ladder()
    s = example.similarity
    graph = example.graph(AP)
    result = run_oracle(graph, AP)
    image = single_class([0.9, 0.5], s.astype(float))
    ladder = image.ladder(AP)
    exact, official = hits(ladder, np.array([0, 1]), True), hits(ladder, np.array([0, 1]), False)
    one = assignment_target(graph, AP, assign(graph, AP, example.logits[:2], "astar")).levels
    return [
        same("IoU(p, A)", 0.960, s[0, 0], 3), same("IoU(p, B)", 0.607, s[0, 1], 3),
        same("IoU(q, A)", 0.651, s[1, 0], 3), same("IoU(q, B)", 0.333, s[1, 1], 3),
        equal("ranks r_u", [2, 2, 2, 1, 1, 1, 1, 1, 1, 1], result.ranks.tolist()),
        equal("executed gains of p, q", "(1, 0.3)", levels_text(result.levels)),
        equal("singleton values of p, q", "(1, 0.4)", levels_text(singleton_values(graph, AP))),
        equal("best single assignment", "(1, 0)", levels_text(one)),
        equal("hits under maximum matching", [10, 3], exact.sum(0).tolist()),
        equal("hits under the official matcher", [10, 0], official.sum(0).tolist()),
        equal("component is expressible", False, is_expressible(graph)),
    ]  # fmt: skip


@check("Figure 1(e), Table S22: the greedy chain misses the nearest valid target")
def greedy_misses() -> list[Row]:
    example = scenes.greedy_misses()
    graph, z = example.graph(AP), example.logits
    p = np.array(list(example.scores.values()))
    greedy = run_oracle(graph, AP, convention(z))
    best = project_component(graph, AP, z, options=EXACT)
    stored = project_component(graph, AP, z, options=SolverOptions(decimals=3, keep_certificate=True, time_cap=float("inf")))
    verdict = check_certificate(stored.certificate)
    rounded = np.round(z, 3)
    return [
        equal("greedy target of a, b, d", "(0.9, 0.2, 0)", levels_text(greedy.levels)),
        equal("projected target", "(0, 0.9, 0.2)", levels_text(AP.level_of(best.depth))),
        same("<T*, z>", 0.4051, objective(greedy.depth, z, AP.levels), 4),
        same("<T#, z>", 1.0996, objective(best.depth, z, AP.levels), 4),
        same("cross-entropy to T*", 5.91, cross_entropy(greedy.levels, p), 2),
        same("cross-entropy to T#", 5.22, cross_entropy(AP.level_of(best.depth), p), 2),
        same("greedy value, logits stored to 0.001", 0.4047, objective(greedy.depth, rounded, AP.levels), 4),
        same("validated bound, logits stored to 0.001", 1.0999, verdict.bound, 4),
        equal("certified gap", "0", str(verdict.gap)), equal("certificate accepted", True, verdict.accepted),
        equal("nodes", 1, stored.nodes),
    ]  # fmt: skip


@check("Figure 1(f), Proposition 7(i): a hypothesis that does not exist yet")
def missing_hypothesis() -> list[Row]:
    two, three = scenes.pair_and_ladder(), scenes.pair_and_ladder(True)
    graph, enlarged = two.graph(AP), three.graph(AP)
    before = candidate_deficit([SparseLadder.from_graph(graph)], AP)
    after = candidate_deficit([SparseLadder.from_graph(enlarged)], AP)
    levels = matching_target(enlarged, AP, np.array([3.0, 1.0, 2.0]), options=EXACT).levels
    return [
        same("value of the new hypothesis", 0.6, value_of_hypothesis(graph, AP, enlarged.depth[2]), 1),
        same("deficit before (%)", 35, before.total, 0), same("deficit after (%)", 5, after.total, 0),
        same("competition before (%)", 0, before.competition, 0),
        equal("levels of p, q, p'", "(1, 0, 0.9)", levels_text(levels)),
    ]  # fmt: skip


@check("Figure 1(g), Corollary 5: copies are not duplicates")
def copies() -> list[Row]:
    graph = scenes.pair_and_ladder().graph(AP)
    pair = graph.subgraph([0, 0])
    triple = graph.subgraph([0, 1, 0])
    interval = lambda a: scenes.rational(a, 0, Fraction(a) + 1, 1)  # noqa: E731
    objects = [interval(0), interval("0.05")]
    listed = [interval("0.025"), interval("0.28")]
    small = LadderGraph.from_similarity(np.array([[exact_iou(h, g) for g in objects] for h in listed], object), AP)
    copy_last = small.subgraph([0, 1, 0])
    return [
        equal("{p, copy}", "(1, 0.3)", levels_text(run_oracle(pair, AP).levels)),
        equal("{p, q, copy}", "(1, 0.3, 0)", levels_text(run_oracle(triple, AP).levels)),
        equal("copy ranked before q", "(1, 0, 0.3)", levels_text(run_oracle(triple, AP, [0, 2, 1]).levels)),
        equal("{i, j} on intervals", "(1, 0.3)", levels_text(run_oracle(small, AP).levels)),
        equal("copy of i ranked last", "(1, 0, 1)", levels_text(run_oracle(copy_last, AP).levels)),
        same("its marginal", 0.7, conditional_gains(copy_last, AP, [0, 1])[2], 1),
    ]


def figure_four() -> tuple[Pairs, LadderGraph, np.ndarray]:
    """The two-class image of Figure 4: pairs d, a, b (person) and b, k (horse) on objects A, B and H."""
    p = np.array([0.99, 0.60, 0.55, 0.45, 0.40])
    depth = np.array([[4, 0, 0], [9, 0, 0], [9, 2, 0], [0, 0, 5], [0, 0, 3]])
    similarity = np.array([[0.667, 0.3, 0], [0.905, 0.45, 0], [0.905, 0.56, 0], [0, 0, 0.71], [0, 0, 0.62]])
    pairs = Pairs(
        np.array([0, 1, 2, 2, 3]), np.array([0, 0, 0, 1, 1]), np.zeros(5, int), np.log(p / (1 - p)),
        np.array([False, True, True, False, False]), np.array([0, 0.905, 0.56, 0, 0]), np.array([-1, 0, 1, -1, -1]),
    )  # fmt: skip
    return pairs, LadderGraph(depth, 10, similarity), p


@check("Figure 4, Algorithm S1: one image through the effective target")
def effective_example() -> list[Row]:
    pairs, graph, p = figure_four()
    oracle = matching_target(graph, AP, pairs.logit, options=EXACT)
    loose, strict = effective_target(pairs, oracle), effective_target(pairs, oracle, strict=True)
    z = max(1.0, loose.target.sum())
    loss = -(loose.target * np.log(p) + (1 - loose.target) * np.log(1 - p)) / z
    horse = LadderGraph(graph.depth[3:, 2:], 10)
    lost = shortfall(horse, AP, np.array([5, 0]), 0)
    repaired = run_oracle(horse.subgraph([1]), AP).levels
    return [
        equal("returned target", "(0.2, 0, 0.9, 0.5, 0)", levels_text(oracle.levels)),
        equal("effective target", "(0.2, 0.905, 0.9, 0, 0)", levels_text(loose.target)),
        equal("strict target", "(0.2, 0, 0.9, 0, 0)", levels_text(strict.target)),
        same("normalizer Z", 2.005, z, 3),
        equal("loss shares", "(1.84, 0.27, 0.31, 0.30, 0.25)", "(" + ", ".join(f"{v:.2f}" for v in loss) + ")"),
        equal("hinge of b on B at thresholds", [1, 2], loose.hinge[:, 1].tolist()),
        same("level-mass shortfall of the conflict", 0.3, lost, 1),
        equal("repair gives k the level", "(0.3)", levels_text(repaired)),
    ]


@check("Proposition 2: ignore regions can lift the official count above the exact one")
def ignore_regions() -> list[Row]:
    objects = boxes([0, 0, 1, 1], [0.5, 0, 1.5, 1], [5, 0, 6, 1])
    listed = boxes([0.2, 0, 1.2, 1], [-0.2, 0, 0.8, 1], [0.7, 0, 1.7, 1], [5, 0, 6, 1])
    region = np.array([-1, 0, 0.52, 1.0])
    cover = np.clip(np.minimum(listed[:, 2], region[2]) - np.maximum(listed[:, 0], region[0]), 0, None)
    image = single_class([0.9, 0.8, 0.7, 0.6], scenes.iou_matrix(listed, objects), cover)
    return [
        same("AP under maximum matching", 44.49, evaluate([image], AP, exact=True).ap, 2),
        same("official AP", 45.33, evaluate([image], AP).ap, 2), same("IoA of d2 with the region", 0.72, cover[1], 2),
    ]  # fmt: skip


@check("Theorem 1: admission across categories is a separate decision")
def admission() -> list[Row]:
    def image(cls: int, objects: list[int]) -> ImageResult:
        return ImageResult(np.array([0.9]), np.array([cls]), (np.array(objects) == cls)[None].astype(float), np.array(objects))

    return [
        same("AP of admissions (A, A)", 50.00, evaluate([image(0, [0, 1]), image(0, [0])], AP, exact=True).ap, 2),
        same("AP of admissions (B, A)", 75.25, evaluate([image(1, [0, 1]), image(0, [0])], AP, exact=True).ap, 2),
    ]


@check("Proposition 6: what a single partner cannot express")
def single_partner() -> list[Row]:
    objects = boxes([-0.44, -0.53, 0.61, 0.56], [-0.11, -0.51, 0.93, 0.47])
    listed = boxes([-0.20, -0.50, 0.96, 0.53], [-0.06, -0.59, 1.00, 0.41])
    similarity = scenes.iou_matrix(listed, objects)
    graph = LadderGraph.from_similarity(similarity, AP)
    image = single_class([0.6, 0.5], similarity)
    weight = assignment_target(graph, AP, assign(graph, AP, np.zeros(2), "astar")).levels
    first = single_class([0.9, 0.5], scenes.pair_and_ladder().similarity.astype(float))
    second = single_class([0.8, 0.7], [[0.52], [0.0]])
    exact = headroom([first, second], AP, None, exact=True)
    official = headroom([first, second], AP, None, exact=False)
    return [
        same("AP of the maximum-weight member", 42.72, evaluate([image.with_scores(weight)], AP, None, True).ap, 2),
        same("AP of the oracle", 45.25, evaluate([image.with_scores(run_oracle(graph, AP).levels)], AP, None, True).ap, 2),
        same("pooled instance, oracle, exact", 46.83, exact.oracle, 2),
        same("pooled instance, best member, exact", 42.72, max(exact.references.values()), 2),
        same("pooled instance, oracle, official", 35.84, official.oracle, 2),
        same("pooled instance, best member, official", 36.93, max(official.references.values()), 2),
    ]


@check("Proposition 13: partners recorded on entry break the chain, coherent ones do not")
def chain_preservation() -> list[Row]:
    example = scenes.pair_and_ladder()
    graph = example.graph(AP)
    depth = run_oracle(graph, AP).depth
    read = carriers(depth, coherent_matchings(graph, depth))
    a, b = example.objects["A"], example.objects["B"]
    drifted = LadderGraph.from_similarity(np.array([[exact_iou(a, a), exact_iou(a, b)], example.similarity[1]], object), AP)
    return [
        equal("support pairs of p", [(0, 1, 1), (0, 2, 1), (0, 3, 1)], read.support),
        same("IoU(p, B) after moving p onto A", 0.5873, exact_iou(a, b), 4),
        equal("level of q before and after", "(0.3, 0.2)",
              levels_text([run_oracle(graph, AP).levels[1], run_oracle(drifted, AP).levels[1]])),
    ]  # fmt: skip


@check("Proposition 14: the projection can be nearer than every assignment target")
def prediction_nearest() -> list[Row]:
    example = scenes.expressible_but_farther()
    graph, z = example.graph(AP), np.array([0.0, 3.0, 2.0])
    found = {levels_text(AP.level_of(d)): objective(d, z, AP.levels) for d in enumerate_chains(graph)}
    single = assignment_target(graph, AP, assign(graph, AP, z, "asharp"))
    best = project_component(graph, AP, z, options=EXACT)
    # part (ii): the scale of the combined weights needs a common divisor of the profile weights
    odd = Profile.of([1, 2], [Fraction(49, 100), Fraction(51, 100)])
    combined = [3 * 0.49 + 0.0 + 3 * 0.49 + 0.49 * 1, 3 * 1.0 + 0.0]
    return [
        equal("valid targets and their values", {"(0, 0.9, 0.3)": 3.3, "(0.3, 0.9, 0)": 2.7, "(0.9, 0.3, 0)": 0.9},
              {k: round(v, 6) for k, v in sorted(found.items())}),
        equal("component is expressible", True, is_expressible(graph)),
        equal("assignment target", "(0.9, 0.3, 0)", levels_text(single.levels)),
        same("distance to the projection (nats)", 2.4,
             objective(best.depth, z, AP.levels) - objective(single.depth, z, AP.levels), 1),
        same("combined weight of the wrong assignment", 3.43, combined[0], 2),
        same("combined weight of the ladder optimum", 3.0, combined[1], 1),
        equal("divisor that restores the order", "1/100", str(Fraction(1, odd.denominator))),
    ]  # fmt: skip


@check("Proposition 5: both orders of two interchangeable hypotheses can be stable")
def self_consistent_orders() -> list[Row]:
    pa, pb, q = 0.6, 1.0, 0.4

    def flow(z: np.ndarray, steps: int = 40000, rate: float = 0.05) -> np.ndarray:
        for _ in range(steps):
            mean = np.array([q * pa, q * (pb - pa)]) if z[0] > z[1] else np.array([0.0, q * pb])
            z = z + rate * (mean - 1 / (1 + np.exp(-z)))
        return 1 / (1 + np.exp(-z))

    entropy = lambda x: float(-(x * np.log(x) + (1 - x) * np.log(1 - x)))  # noqa: E731
    above, below = flow(np.array([0.5, 0.0])), flow(np.array([0.0, 0.5]))
    return [
        equal("fixed point from a above b", "(0.24, 0.16)", levels_text(np.round(above, 3))),
        equal("limit from b above a", "(0, 0.4)", levels_text(np.round(below, 2))),
        same("loss of the first order (nats)", 0.991, entropy(q * pa) + entropy(q * (pb - pa)), 3),
        same("loss of the second order (nats)", 0.673, entropy(q * pb), 3),
        same("top-one coverage, first order", 0.24, q * pa, 2), same("top-one coverage, second order", 0.40, q * pb, 2),
    ]  # fmt: skip


@check("Proposition 8, Figures 2(d) and S3(f): moves, and thresholds that disagree")
def moves() -> list[Row]:
    edges = np.array([[1, 1, 0], [0, 0, 1], [0, 0, 1]], bool)
    reach = np.zeros((3, 3), bool)
    reach[2, 1] = True
    half = Profile.of([1, 2])
    graph = LadderGraph(np.array([[1, 0], [0, 1]]), 2)  # h reaches A and k reaches B at the lower threshold only
    objects = np.array([[1, 0], [0, 2]])
    gate = np.array([[False, True], [False, False]])  # h may move onto B, which both thresholds then reach
    best = best_configuration(graph, half, objects, gate, "move").coverage
    bound = per_threshold_bound(graph, half, objects, gate, "move")
    return [
        equal("rank before a move", 2, fewest_moves(edges, np.zeros_like(edges))[0]),
        equal("rank and moves with one move", (3, 1), fewest_moves(edges, reach)),
        same("per-threshold bound", 1.5, bound, 1), same("best single configuration", 1.0, best, 1),
    ]  # fmt: skip


@check("Proposition 9(iii), Figure S2(b): nesting decides who holds a slot")
def slots() -> list[Row]:
    def targets(first: str, second: str) -> list[str]:
        graph = LadderGraph.from_similarity(np.array([[Fraction(first)], [Fraction(second)]], object), AP)
        return sorted(levels_text(AP.level_of(d)) for d in enumerate_chains(graph))

    return [
        equal("IoU 0.99 and 0.61", ["(1, 0)"], targets("0.99", "0.61")),
        equal("IoU 0.63 and 0.61", ["(0, 0.3)", "(0.3, 0)"], targets("0.63", "0.61")),
    ]


@check("Proposition 9(i), (ii): what the reference set fixes")
def reference_set() -> list[Row]:
    rng = np.random.default_rng(12)
    four = Profile.of([1, 2, 3, 4])
    moved = missing = exclusive = 0
    for _ in range(300):
        primary, second = random_ladder(rng, 5, 4, 4, 0.35), random_ladder(rng, 3, 4, 4, 0.35)
        joint = np.vstack([primary.depth, second.depth])
        joint[5:] = rng.permuted(joint[5:], axis=0)  # other second hypotheses, same primaries
        z = rng.normal(0, 1, 5)
        first = reference_chain(primary, four, z)
        again = reference_chain(LadderGraph(joint, 4).subgraph(np.arange(5)), four, z)
        moved += not (np.array_equal(first.partner, again.partner) and np.array_equal(first.free, again.free))
        enlarged = LadderGraph(np.vstack([primary.depth, second.depth]), 4)
        for j in range(1, 5):
            reaches = np.flatnonzero(((second.depth >= j) & first.free[j - 1]).any(1))
            if reaches.size == 1:
                exclusive += 1
                missing += any(depth[5 + reaches[0]] < j for depth in enumerate_chains(enlarged))
    return [
        equal("reference chains that change with the second hypotheses", 0, moved),
        equal("valid targets that deny an exclusive second hypothesis its level", 0, missing),
        ("exclusive cases met", "-", str(exclusive), exclusive > 0),
    ]


@check("Proposition 15, Figure S3(a), (b): free sets, unassigned objects and gains outside the free set")
def routing() -> list[Row]:
    half = Profile.ap50()
    interval = lambda a: scenes.rational(a, 0, Fraction(a) + 1, 1)  # noqa: E731
    g, h, j = interval(0), interval("0.3"), interval("-0.3")
    pair = np.array([[exact_iou(j, g), exact_iou(j, h)]] * 2, object)
    graph = LadderGraph.from_similarity(pair, half)
    near = LadderGraph.from_similarity(np.array([[exact_iou(a, b) for b in (g, h)] for a in (g, h)], object), half).depth
    tight, _ = tight_set(graph, 1)
    # one matching can leave an object unassigned that lies outside the gate, while the free set holds the gated one
    first = LadderGraph(np.array([[0, 0], [1, 1]]), 1, np.array([[0.33, 0.2], [0.68, 0.67]]))
    chain = reference_chain(first, half, np.array([-1.0, 1.0]))
    similarity = first.similarity
    return [
        equal("IoU of the primaries with g and h", "7/13 and 1/4", f"{pair[0, 0]} and {pair[0, 1]}"),
        equal("IoU(g, h)", "7/13", str(exact_iou(g, h))), equal("rank of the primaries", 1, int(ranks(graph)[0])),
        equal("free set", [1], tight.tolist()),
        equal("gain of a box placed on g", 1.0, float(placement_gains(graph, half, near, [])[0])),
        equal("free rule in panel (a) picks g", 0, int(destinations(chain, similarity, 0.3, "free")[0])),
        equal("unassigned rule in panel (a) finds", -1, int(destinations(chain, similarity, 0.3, "unassigned")[0])),
    ]  # fmt: skip


@check("Proposition 20, Figure S4(a): zeroing, pair-by-pair repair and class-exclusive repair")
def repairs() -> list[Row]:
    two = Profile.of([1, 2])
    lists = ClassLists(
        [LadderGraph(np.array([[0, 1], [0, 2], [1, 2]]), 2), LadderGraph(np.array([[0, 2], [2, 1], [0, 0]]), 2)],
        [np.array([1.9, 0.82, -0.2]), np.array([-1.2, 0.8, -1.6])], two,
    )  # fmt: skip
    everyone = [np.ones(3, bool)] * 2
    levels = lists.targets(everyone)
    strict = ClassLists([LadderGraph(np.array([[2], [1]]), 2), LadderGraph(np.array([[1], [0]]), 2)], [np.zeros(2)] * 2, two)
    return [
        equal("projection of class 0", "(0.5, 0, 1)", levels_text(levels[0])),
        equal("projection of class 1", "(1, 1, 0)", levels_text(levels[1])),
        same("mass kept by zeroing", 3.0, zeroing(levels, np.stack(lists.logits)).sum(), 1),
        same("pair-by-pair repair", 2.5, pairwise_repair(lists).sum(), 1),
        same("class-exclusive repair", 3.0, class_exclusive_repair(lists).sum(), 1),
        same("class-agnostic bound", 3.0, agnostic_bound(lists), 1),
        same("one class per anchor, best", 1.0, best_assignment(strict)[1], 1),
        same("one class per anchor, bound", 1.5, agnostic_bound(strict), 1),
    ]


# -- enumerations -----------------------------------------------------------------------------------------------------
def random_ladder(rng: np.random.Generator, h: int, g: int, k: int, density: float) -> LadderGraph:
    return LadderGraph(np.where(rng.random((h, g)) < density, rng.integers(1, k + 1, (h, g)), 0), k)


@check("Proposition 1, Theorem 2(ii): every nested family with 3 hypotheses, 2 objects, 3 thresholds")
def small_families() -> list[Row]:
    third = Profile.of([1, 2, 3])
    families = chains = 0
    optimal = exact = True
    subsets = [list(s) for size in range(4) for s in combinations(range(3), size)]
    for values in product(range(4), repeat=6):
        graph = LadderGraph(np.array(values).reshape(3, 2), 3)
        families += 1
        total = ranks(graph)
        value = {tuple(s): coverage(graph, third.omega, s) for s in subsets}
        found = set()
        for order in permutations(range(3)):
            result = run_oracle(graph, third, order)
            found.add(tuple(result.depth))
            for t in range(1, 4):
                best = max(v for s, v in value.items() if len(s) <= t)
                prefix = tuple(sorted(result.executed[:t]))
                optimal &= abs(value[prefix] - best) < 1e-12 and abs(best_value(graph, third, t) - best) < 1e-12
                optimal &= bool((ranks(graph, list(prefix)) == np.minimum(t, total)).all())
        valid = {tuple(int(v) for v in d) for d in enumerate_chains(graph)}
        chains += len(valid)
        exact &= {tuple(int(v) for v in d) for d in found} == valid
    return [
        equal("nested families", 4096, families), equal("chains of bases", 6727, chains),
        equal("greedy prefixes attain V_K at every budget and threshold", True, optimal),
        equal("static targets are exactly the chains of bases", True, exact),
    ]  # fmt: skip


@check("Theorem 1: executed gains maximize pooled AP over all rankings")
def pooled_optimality() -> list[Row]:
    rng = np.random.default_rng(3)
    ladder = Profile.of([0.5, 0.7, 0.9])
    worst = 0.0
    for _ in range(12):
        images = []
        for _ in range(2):
            h, g = int(rng.integers(2, 4)), int(rng.integers(1, 3))
            similarity = np.where(rng.random((h, g)) < 0.7, rng.uniform(0.4, 1.0, (h, g)), 0.0)
            images.append(single_class(rng.random(h), similarity))
        gains = [run_oracle(image.ladder(ladder).dense(), ladder).levels for image in images]
        oracle = evaluate([image.with_scores(s) for image, s in zip(images, gains)], ladder, None, exact=True).ap
        sizes = [image.score.size for image in images]
        best = 0.0
        for order in permutations(range(sum(sizes))):
            score = -np.argsort(np.array(order)).astype(float)
            parts = np.split(score, np.cumsum(sizes)[:-1])
            best = max(best, evaluate([im.with_scores(s) for im, s in zip(images, parts)], ladder, None, exact=True).ap)
        worst = max(worst, best - oracle)
    return [equal("largest gain of any ranking over the oracle (AP)", 0.0, round(worst, 9))]


@check("Proposition 4, Theorem 2: the projection against exhaustive enumeration")
def projection_enumeration() -> list[Row]:
    rng = np.random.default_rng(0)
    five = Profile.of([1, 2, 3, 4, 5])
    wrong = invalid = rejected = suboptimal = rounding = deviation = 0
    count = 2000
    for t in range(count):
        graph = random_ladder(rng, int(rng.integers(2, 8)), int(rng.integers(1, 5)), 5, 0.45)
        z = np.round(rng.normal(0, 2, graph.n_hypotheses), 3)
        if not ranks(graph)[0]:
            continue
        best = max(objective(d, z, five.levels) for d in enumerate_chains(graph))
        keep = t % 10 == 0
        result = project_component(graph, five, z, options=SolverOptions(time_cap=float("inf"), keep_certificate=keep))
        wrong += abs(objective(result.depth, z, five.levels) - best) > 1e-7
        invalid += not is_chain_of_bases(graph, result.depth)
        if keep:
            verdict = check_certificate(result.certificate)
            rejected += not verdict.accepted or verdict.gap > Fraction(1, 10**7)
        suboptimal += objective(run_oracle(graph, five, convention(z)).depth, z, five.levels) < best - 1e-7
        rounding += objective(lp_order_rounding(graph, five, z).depth, z, five.levels) < best - 1e-7
        deviation += objective(step_deviation(graph, five, z).depth, z, five.levels) < best - 1e-7
    return [
        equal("components with a value below the optimum", 0, wrong), equal("invalid outputs", 0, invalid),
        equal("rejected certificates", 0, rejected),
        ("greedy target suboptimal", "-", f"{suboptimal} of {count}", suboptimal > 0),
        ("LP-order rounding suboptimal", "-", f"{rounding} of {count}", rounding <= suboptimal),
        ("step-deviation search suboptimal", "-", f"{deviation} of {count}", deviation <= suboptimal),
    ]  # fmt: skip


@check("Proposition 12: with two thresholds the component program is integral")
def two_thresholds() -> list[Row]:
    rng = np.random.default_rng(13)
    two = Profile.of([1, 2], [0.3, 0.7])
    fractional = wrong = 0
    for _ in range(600):
        graph = random_ladder(rng, int(rng.integers(2, 8)), int(rng.integers(1, 5)), 2, 0.5)
        z = rng.normal(0, 2, graph.n_hypotheses)
        if not ranks(graph)[0]:
            continue
        program = ComponentProgram(graph, two, store_logits(z, 9))
        root = program.solve()
        fractional += bool(program.fractional(root.x))
        best = max(objective(d, z, two.levels) for d in enumerate_chains(graph))
        wrong += abs(program.to_float(root.bound) - best) > 1e-7
    return [equal("fractional root solutions", 0, fractional), equal("root bounds above the optimum", 0, wrong)]


@check("Proposition 21: logits stored on a grid")
def stored_logits() -> list[Row]:
    rng = np.random.default_rng(14)
    beyond = far = 0
    for _ in range(240):
        graph = random_ladder(rng, int(rng.integers(3, 8)), int(rng.integers(2, 5)), 5, 0.45)
        if not ranks(graph)[0]:
            continue
        five = Profile.of([1, 2, 3, 4, 5])
        z = rng.normal(0, 2, graph.n_hypotheses)
        stored, epsilon = np.round(z, 3), 5e-4
        mass = float(np.dot(five.omega, ranks(graph)))
        values = [(objective(d, z, five.levels), objective(d, stored, five.levels)) for d in enumerate_chains(graph)]
        beyond += any(abs(a - b) > epsilon * mass + 1e-12 for a, b in values)
        chosen = max(values, key=lambda pair: pair[1])
        far += max(a for a, _ in values) - chosen[0] > 2 * epsilon * mass + 1e-12
    return [
        equal("targets whose value moves by more than the grid step times the level mass", 0, beyond),
        equal("stored optima farther than twice that from the projection", 0, far),
    ]


@check("Lemma 1: a step on a certified target does not raise the objective by more than its gap")
def inexact_descent() -> list[Row]:
    rng = np.random.default_rng(15)
    broken = 0
    loss = lambda z, target: float((np.logaddexp(0, z) - target * z).sum())  # noqa: E731
    for _ in range(300):
        graph = random_ladder(rng, 6, 3, 4, 0.5)
        four = Profile.of([1, 2, 3, 4])
        targets = [four.level_of(d) for d in enumerate_chains(graph)]
        z = rng.normal(0, 2, 6)
        nearest = min(loss(z, t) for t in targets)
        used = targets[int(rng.integers(len(targets)))]
        after = z - 0.3 * (1 / (1 + np.exp(-z)) - used)
        decrease, excess = loss(z, used) - loss(after, used), loss(z, used) - nearest
        broken += min(loss(after, t) for t in targets) > nearest + excess - decrease + 1e-9
    return [equal("steps that break the inequality", 0, broken)]


@check("Proposition 11: a better valid target differs from the greedy one on at least three hypotheses")
def local_optimality() -> list[Row]:
    rng = np.random.default_rng(1)
    four = Profile.of([1, 2, 3, 4])
    fewest, improving = 99, 0
    for _ in range(3000):
        graph = random_ladder(rng, int(rng.integers(3, 7)), int(rng.integers(2, 4)), 4, 0.55)
        z = rng.normal(0, 2, graph.n_hypotheses)
        greedy = run_oracle(graph, four, convention(z)).depth
        base = objective(greedy, z, four.levels)
        for depth in enumerate_chains(graph):
            if objective(depth, z, four.levels) > base + 1e-9:
                improving += 1
                fewest = min(fewest, int((depth != greedy).sum()))
    return [
        equal("fewest changed hypotheses among improvements", 3, fewest),
        ("improving targets met", "-", str(improving), improving > 0),
    ]


@check("Proposition 10: scores within half a level reproduce the target and rank optimally")
def stability() -> list[Row]:
    rng = np.random.default_rng(2)
    broken = 0
    for _ in range(400):
        similarity = np.where(rng.random((8, 4)) < 0.5, rng.uniform(0.4, 1, (8, 4)), 0)
        graph = LadderGraph.from_similarity(similarity, AP)
        result = run_oracle(graph, AP, rng.permutation(8))
        noisy = result.levels + rng.uniform(-0.0499, 0.0499, 8)
        again = run_oracle(graph, AP, convention(noisy))
        broken += not np.array_equal(again.depth, result.depth)
        order = np.argsort(-noisy, kind="stable")
        broken += any(coverage(graph, AP.omega, order[:t]) < best_value(graph, AP, t) - 1e-9 for t in range(1, 9))
    return [equal("targets or rankings changed", 0, broken)]


@check("Proposition 2: official true positives never exceed the exact ones without ignore regions")
def official_below_exact() -> list[Row]:
    rng = np.random.default_rng(4)
    broken = 0
    for _ in range(3000):
        h, g = int(rng.integers(1, 9)), int(rng.integers(1, 6))
        image = single_class(rng.random(h), np.where(rng.random((h, g)) < 0.6, rng.uniform(0.4, 1, (h, g)), 0))
        order = np.argsort(-image.score)
        ladder = image.ladder(AP)
        official, exact = (np.cumsum(hits(ladder, order, e)[:, order], 1) for e in (False, True))
        broken += bool((official > exact).any())
    return [equal("prefixes above the exact count", 0, broken)]


@check("Proposition 3, Corollaries 1 and 2: fit bound and drift certificate")
def drift() -> list[Row]:
    rng = np.random.default_rng(5)
    loose = bound = 0
    for _ in range(300):
        before = np.where(rng.random((7, 3)) < 0.5, rng.uniform(0.4, 1, (7, 3)), 0)
        after = np.clip(before + rng.normal(0, 0.06, before.shape) * (before > 0), 0, 1)
        first, second = (LadderGraph.from_similarity(s, AP) for s in (before, after))
        budget = 3
        certificate = drift_certificate(first, second, AP, budget)
        change = max(
            abs(coverage(second, AP.omega, s) - coverage(first, AP.omega, s))
            for size in range(budget + 1) for s in combinations(range(7), size)
        )  # fmt: skip
        loose += change > certificate + 1e-9
        p = rng.uniform(0.02, 0.98, 7)
        target = run_oracle(first, AP, convention(p)).levels
        bound += not regret_bound(first, second, target, p, AP, budget).holds
    return [equal("subsets that move more than the certificate", 0, loose), equal("violations of the regret bound", 0, bound)]


@check("Corollary 3: one list under two similarities")
def two_representations() -> list[Row]:
    rng = np.random.default_rng(16)
    broken = 0
    for _ in range(200):
        base = np.where(rng.random((7, 3)) < 0.5, rng.uniform(0.4, 1, (7, 3)), 0)
        other = np.clip(base + rng.normal(0, 0.05, base.shape) * (base > 0), 0, 1)
        trained, evaluated = (LadderGraph.from_similarity(v, AP) for v in (base, other))
        order = run_oracle(trained, AP).executed
        for budget in range(1, 5):
            slack = drift_certificate(trained, evaluated, AP, budget)
            best = [best_value(g, AP, budget) for g in (trained, evaluated)]
            broken += abs(best[0] - best[1]) > slack + 1e-9
            broken += coverage(evaluated, AP.omega, order[:budget]) < best[1] - 2 * slack - 1e-9
    return [equal("budgets at which a bound fails", 0, broken)]


@check("Proposition 7(ii), Corollary 4: the deficit splits exactly, and what admission changes")
def deficit_split() -> list[Row]:
    rng = np.random.default_rng(6)
    broken = steps = grew = wrong = 0
    for _ in range(300):
        graph = random_ladder(rng, 8, 5, 4, 0.3)
        for j in range(1, 5):
            reach = (graph.depth >= j).any(0)
            defect = max(
                len(x) - int((graph.depth[:, list(x)] >= j).any(1).sum())
                for size in range(6) for x in combinations(range(5), size)
            )  # fmt: skip
            missing = 5 - int(ranks(graph)[j - 1])
            _, excess = tight_set(graph, j)
            competition = int(reach.sum()) - int(ranks(graph)[j - 1])
            broken += not (defect == missing == excess == int((~reach).sum()) + competition)
            order = rng.permutation(8)
            for t in range(8):
                small, large = order[:t], order[: t + 1]
                r0, r1 = (int(ranks(graph, s)[j - 1]) for s in (small, large))
                n = sum(admission_split(graph, small, j)) - sum(admission_split(graph, large, j))
                c0, c1 = (int((graph.depth[s] >= j).any(0).sum()) - r for s, r in ((small, r0), (large, r1)))
                steps += 1
                grew += c1 > c0
                wrong += (c1 - c0) != n - (r1 - r0) or c1 - c0 > max(n - 1, 0)
    return [
        equal("thresholds where the split fails", 0, broken), equal("admission steps that break Corollary 4", 0, wrong),
        ("steps where competition grows", "-", f"{grew} of {steps}", grew > 0),
    ]  # fmt: skip


@check("Proposition 8(ii): the fewest moves against exhaustive search")
def move_enumeration() -> list[Row]:
    rng = np.random.default_rng(7)
    wrong = 0
    for _ in range(400):
        edges = rng.random((4, 4)) < 0.3
        reach = rng.random((4, 4)) < 0.3
        best = (-1, 0)
        for choice in product(range(-1, 4), repeat=4):
            if any(g >= 0 and not reach[i, g] for i, g in enumerate(choice)):
                continue
            moved = edges.copy()
            for i, g in enumerate(choice):
                if g >= 0:
                    moved[i] = False
                    moved[i, g] = True
            r = int(ranks(LadderGraph(moved.astype(int), 1))[0])
            best = max(best, (r, -sum(g >= 0 for g in choice)))
        wrong += fewest_moves(edges, reach) != (best[0], -best[1])
    return [equal("graphs that disagree", 0, wrong)]


@check("Proposition 16: greedy placement of second hypotheses")
def greedy_placement() -> list[Row]:
    rng = np.random.default_rng(11)
    below = 0
    recovered = {"free": 0.0, "greedy": 0.0, "best": 0.0, "deficit": 0.0}
    for t in range(60):
        scene = scenes.random_scene(rng, (4, 6, 8)[t % 3])
        similarity = scene.similarity()
        graph = LadderGraph.from_similarity(similarity, AP)
        near = AP.depth(scene.object_similarity())
        chain = reference_chain(graph, AP, scene.logits)
        base = coverage(graph, AP.omega)
        gate = gate_objects(similarity, chain.partner, 0.3)
        best = best_configuration(graph, AP, near, gate, "place").coverage - base
        gain = {}
        for rule in ("free", "greedy"):
            chosen = destinations(chain, similarity, 0.3, rule, object_depth=near)
            gain[rule] = configuration_coverage(graph, AP, near, chosen, "place") - base
        below += gain["greedy"] < best / 2 - 1e-9
        for name, value in (*gain.items(), ("best", best), ("deficit", graph.n_objects - base)):
            recovered[name] += value
    share = {k: 100 * v / recovered["best"] for k, v in recovered.items()}
    return [
        equal("scenes below half of the best", 0, below),
        (
            "greedy rule, share of the best (%), 60 scenes of this repository",
            "96 to 99",
            f"{share['greedy']:.0f}",
            share["greedy"] > 90,
        ),
        (
            "free rule, share of the best (%), 60 scenes of this repository",
            "78 to 92",
            f"{share['free']:.0f}",
            share["free"] > 70,
        ),
    ]


@check("Proposition 17: the mask sharing threshold in closed form")
def masks() -> list[Row]:
    counts = np.array([bin(v).count("1") for v in range(512)])
    values = np.arange(512)
    wrong = pairs = 0
    # best min-IoU over all 512 masks, compared exactly as fractions through integer cross-multiplication
    table: dict[tuple[int, int, int], Fraction] = {}
    for a in range(1, 512):
        inter_a = counts[values & a]
        union_a = counts[values | a]
        for b in range(1, 512):
            pairs += 1
            key = (counts[a & ~b], counts[b & ~a], counts[a & b])
            if key in table:
                continue
            ratio = np.minimum(inter_a / union_a, counts[values & b] / counts[values | b])
            m = int(ratio.argmax())
            table[key] = min(Fraction(int(inter_a[m]), int(union_a[m])), Fraction(int(counts[m & b]), int(counts[m | b])))
    wrong = sum(mask_sharing_threshold(*map(int, key)) != value for key, value in table.items())
    triples = mismatch = 0
    for a, b, c in product(range(25), repeat=3):
        if a + c == 0 or b + c == 0:
            continue
        triples += 1
        best = max(
            min(Fraction(c + y, a + c + z), Fraction(c + z, b + c + y)) for y in range(a + 1) for z in {b, max(0, b - 1), 0}
        )
        mismatch += mask_sharing_threshold(a, b, c) < best
        if a == b:
            mismatch += mask_sharing_threshold(a, b, c) != Fraction(a + b + 2 * c, 2 * (a + b + c))
    return [
        equal("ordered pairs of non-empty 3x3 masks", 261121, pairs), equal("pixel-count patterns that disagree", 0, wrong),
        equal("count triples up to 24", 15576, triples), equal("triples that disagree", 0, mismatch),
        equal("two masks sharing 8 pixels, one distant pixel each", "9/10", str(mask_sharing_threshold(1, 1, 8))),
    ]  # fmt: skip


@check("Proposition 18: keypoint sharing bounds")
def keypoints() -> list[Row]:
    from .data.lists import COCO_SIGMAS

    rng = np.random.default_rng(8)
    gaps, crossed = [], 0
    for _ in range(40):
        a = rng.uniform(0, 100, (17, 2))
        b = a + rng.normal(0, rng.uniform(2, 25), (17, 2))
        va, vb = rng.random(17) < 0.8, rng.random(17) < 0.8
        va[0] = vb[1] = True
        area = rng.uniform(2000, 6000, 2)
        bounds = oks_sharing_bounds(a, b, va, vb, *area, COCO_SIGMAS, positions=801, lambdas=41, grid=21)
        gaps.append(bounds.upper - bounds.lower)
        crossed += bounds.lower > bounds.upper + 1e-9
    return [
        equal("lower bound above the upper bound", 0, crossed),
        ("largest gap between the bounds", "0.015", f"{max(gaps):.3f}", max(gaps) <= 0.03),
    ]


@check("Propositions 19 and 20(iii): what zeroing loses and what the repair keeps")
def conflicts() -> list[Row]:
    rng = np.random.default_rng(9)
    above = weaker = invalid = conflicted = 0
    for _ in range(120):
        graphs = [random_ladder(rng, 5, 2, 4, 0.45) for _ in range(3)]
        lists = ClassLists(graphs, [rng.normal(0, 1.5, 5) for _ in range(3)], Profile.of([1, 2, 3, 4]))
        everyone = [np.ones(5, bool)] * 3
        levels = lists.targets(everyone)
        kept = zeroing(levels, np.stack(lists.logits))
        if kept.sum() > levels.sum() - 1e-9:
            continue
        conflicted += 1
        for c, a in np.argwhere((levels > 0) & (kept == 0)):
            depth = np.searchsorted(lists.profile.levels, levels[c] - 1e-9)
            above += shortfall(graphs[c], lists.profile, depth, int(a)) > levels[c, a] + 1e-9
        repaired = class_exclusive_repair(lists)
        weaker += repaired.sum() < kept.sum() - 1e-9
        invalid += bool(((repaired > 0).sum(0) > 1).any())
        best, mass = best_assignment(lists)
        invalid += abs(assignment_mass(lists, best) - mass) > 1e-9 or repaired.sum() > mass + 1e-9
    return [
        equal("shortfalls above the zeroed level", 0, above), equal("repairs that keep less than zeroing", 0, weaker),
        equal("repairs with a conflict left", 0, invalid), ("images with a conflict", "-", str(conflicted), conflicted > 0),
    ]  # fmt: skip


@check("Tables S10, S16 and S24: statistics recomputed from the reported per-seed values")
def reported_statistics() -> list[Row]:
    reported = json.loads(REPORTED.read_text())
    seeds = reported["seeds"]["values"]
    off = 0
    for data, treatment, control, mean, low, high in reported["contrasts"]["rows"]:
        found = paired_interval(seeds[data][treatment], seeds[data][control])
        off += any(abs(round(a, 2) - b) > 5e-3 for a, b in ((found.mean, mean), (found.low, low), (found.high, high)))
    rows = [equal(f"paired 95% intervals that differ, of {len(reported['contrasts']['rows'])}", 0, off)]
    for data in ("crowdhuman", "coco"):
        d = {k: np.array(v) for k, v in seeds[data].items()}
        two_by_two = d["Y-n MOCS-2"] - d["Y-n MOCS"] - (d["Y-n A*full-2"] - d["Y-n A*full"])
        found = paired_interval(two_by_two, np.zeros(5))
        mean, low, high = reported["interaction"][data]
        rows.append(equal(f"family by count interaction, {data}", f"{mean:+.2f} [{low:.2f}, {high:.2f}]", str(found)))
    table = {frozenset(k): v for k, v in reported["factorial"]["cells"].items()}
    values = shapley(table)
    rows += [
        (f"Shapley value of {f}", f"{v:.2f}", f"{values[f]:.3f}", abs(values[f] - v) < 0.0051)
        for f, v in reported["factorial"]["shapley"].items()
    ]
    rows.append(same("interaction index of F and S", reported["factorial"]["interaction_FS"], interaction(table, ("F", "S")), 2))
    raw = {c: r[5] for c, r in ((r[0], r) for r in reported["primary_family"]["rows"])}
    pairs = {
        "CrowdHuman, recipe": ("crowdhuman", "Y-n control"), "CrowdHuman, family": ("crowdhuman", "Y-n A#full"),
        "COCO, recipe": ("coco", "Y-n control"), "COCO, family": ("coco", "Y-n A#full"),
    }  # fmt: skip
    p = [paired_p_value(seeds[data]["Y-n MOCS"], seeds[data][control]) for data, control in pairs.values()]
    p += [p_from_interval(*r[1:5]) for r in reported["primary_family"]["rows"][4:]]
    for (name, printed), value in zip(raw.items(), holm(np.array(p))):
        rows.append((f"Holm-adjusted p, {name}", f"{printed:.0e}", f"{value:.0e}", 0.6 < value / printed < 1.7))
    return rows


@check("Implementation: the compiled kernel against the reference")
def kernel_agreement() -> list[Row]:
    rng = np.random.default_rng(10)
    differ = 0
    for _ in range(400):
        h, g = int(rng.integers(1, 30)), int(rng.integers(1, 9))
        graph = LadderGraph.from_similarity(np.where(rng.random((h, g)) < 0.25, rng.uniform(0.4, 1, (h, g)), 0), AP)
        z = np.round(rng.normal(-1, 2, h), 2)
        slow = matching_target(graph, AP, z, options=EXACT)
        fast = label_image(SparseLadder.from_graph(graph), AP, z, options=EXACT)
        differ += not (
            np.array_equal(slow.depth, fast.depth) and np.array_equal(slow.partner, fast.partner)
            and np.array_equal(slow.support, fast.support) and np.array_equal(slow.free, fast.free)
        )  # fmt: skip
    return [equal("images with a different chain, partner, support pair or free set", 0, differ)]


# -- running -----------------------------------------------------------------------------------------------------------
def run(names: list[str] | None = None) -> list[Check]:
    """Run the registered checks (all, or those whose function name is listed)."""
    out = []
    for statement, function in REGISTRY:
        if names and function.__name__ not in names:
            continue
        out += [Check(statement, *row[:3], bool(row[3])) for row in function()]
    return out


def report(checks: list[Check], seconds: float) -> str:
    """Markdown table of a run."""
    passed = sum(c.passed for c in checks)
    lines = [
        "# Verification report", "",
        f"`python -m mocs verify` compared {len(checks)} quantities in {seconds:.0f} s; {passed} agree.", "",
        "The *expected* column is the value printed in the paper or, for an enumeration, the count its statement implies; a",
        "dash marks a count that is only reported. The *computed* column is the value of this package.", "",
    ]  # fmt: skip
    statement = None
    for c in checks:
        if c.statement != statement:
            statement = c.statement
            lines += ["", f"## {statement}", "", "| Quantity | Expected | Computed | Agrees |", "|---|---|---|---|"]
        lines.append(f"| {c.quantity} | {c.expected} | {c.computed} | {'yes' if c.passed else '**no**'} |".replace("<", "&lt;"))
    return "\n".join(lines).replace("\n\n\n", "\n\n") + "\n"


def main(output: str | None = None, names: list[str] | None = None) -> int:
    start = time.perf_counter()
    checks = run(names)
    seconds = time.perf_counter() - start
    for c in checks:
        print(f"{'ok  ' if c.passed else 'FAIL'} {c.statement} | {c.quantity}: expected {c.expected}, computed {c.computed}")
    failed = [c for c in checks if not c.passed]
    print(f"{len(checks) - len(failed)} of {len(checks)} agree in {seconds:.1f} s")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "REPORT.md").write_text(report(checks, seconds))
        (folder / "report.json").write_text(json.dumps([asdict(c) for c in checks], indent=1))
    return int(bool(failed))
