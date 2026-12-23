"""Oracle, chains, projection, certificates, partners, free sets and the compiled kernel."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from conftest import AP, random_graph, similarity_matrix

from mocs import native, scenes
from mocs.core.assignment import assign, assignment_target
from mocs.core.certificate import Certificate, check_certificate
from mocs.core.chains import carriers, coherent_matchings, enumerate_chains, is_chain_of_bases, objective
from mocs.core.effective import Pairs, admit, effective_target
from mocs.core.engine import Labeller, SparseLadder, label_image
from mocs.core.graph import LadderGraph
from mocs.core.matching import coverage, ranks
from mocs.core.oracle import best_value, conditional_gains, convention, run_oracle
from mocs.core.profile import Profile
from mocs.core.projection import (
    SolverOptions,
    exchange_presolve,
    lp_order_rounding,
    project_component,
    projection_value,
)  # fmt: skip
from mocs.core.second import anchor_destinations, destinations, reference_chain
from mocs.core.target import matching_target

EXACT = SolverOptions(time_cap=float("inf"))
FRACTIONAL = json.loads(Path(__file__).with_name("fractional_components.json").read_text())["components"]


# -- profiles and graphs -----------------------------------------------------------------------------------------------
def test_profile_is_exact():
    assert AP.k == 10 and AP.denominator == 10 and AP.omega_min == pytest.approx(0.1)
    assert AP.exact_levels[3] == Fraction(3, 10) and AP.levels[-1] == 1.0
    assert Profile.of([0.5, 0.6, 0.7], [1, 0, 3]).thresholds == (Fraction(1, 2), Fraction(7, 10))  # inactive ones drop out
    with pytest.raises(ValueError):
        Profile((Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 2)))
    with pytest.raises(ValueError):
        Profile.named("map")


def test_depth_compares_rationals_exactly():
    just_below = Fraction(7, 10) - Fraction(1, 10**30)
    values = np.array([[Fraction(7, 10), just_below, 0]], dtype=object)
    assert AP.depth(values).tolist() == [[5, 4, 0]]
    assert AP.depth(np.array([[0.7, 0.4999, 1.0]])).tolist() == [[5, 0, 10]]


def test_graph_ignores_other_classes_and_splits_components():
    similarity = np.array([[0.9, 0.9, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.8], [0.0, 0.0, 0.0]])
    graph = LadderGraph.from_similarity(similarity, AP, np.array([0, 0, 1, 1]), np.array([0, 1, 1]))
    assert graph.depth[0].tolist() == [9, 0, 0]
    parts = [(h.tolist(), o.tolist()) for h, o in graph.components()]
    assert parts == [([0, 1], [0]), ([2], [2])]


def test_neighbourhoods_must_be_nested():
    LadderGraph.from_neighbourhoods([[{0, 1}, {1}]], 2)
    with pytest.raises(ValueError):
        LadderGraph.from_neighbourhoods([[{0}, {0, 1}]], 2)


# -- oracle ------------------------------------------------------------------------------------------------------------
def test_oracle_is_optimal_at_every_budget(rng):
    for _ in range(100):
        graph = random_graph(rng, 9, 4, 0.4)
        result = run_oracle(graph, AP, rng.permutation(9))
        gains = [coverage(graph, AP.omega, result.executed[:t]) for t in range(len(result.executed) + 1)]
        assert np.allclose(gains, [best_value(graph, AP, t) for t in range(len(gains))])
        assert np.allclose(np.diff(gains), result.levels[result.executed])
        assert np.all(np.diff(result.levels[result.executed]) <= 1e-12)


def test_budget_mode_is_a_prefix_of_teacher_mode(rng):
    graph = random_graph(rng, 12, 5, 0.4)
    order = rng.permutation(12)
    assert run_oracle(graph, AP, order, budget=3).executed == run_oracle(graph, AP, order).executed[:3]


def test_conditional_gains_match_coverage(rng):
    for _ in range(50):
        graph = random_graph(rng, 8, 4, 0.4)
        chosen = rng.choice(8, 3, replace=False)
        base = coverage(graph, AP.omega, chosen)
        expected = [0.0 if i in chosen else coverage(graph, AP.omega, [*chosen, i]) - base for i in range(8)]
        assert np.allclose(conditional_gains(graph, AP, chosen), expected)


def test_convention_breaks_ties_by_native_score_then_index():
    assert convention(np.array([1.0, 2.0, 1.0, 1.0]), np.array([0.0, 0.0, 5.0, 0.0])).tolist() == [1, 2, 0, 3]


# -- chains ------------------------------------------------------------------------------------------------------------
def test_coherent_matchings_saturate_every_basis(rng):
    for _ in range(100):
        graph = random_graph(rng, 10, 4, 0.4)
        depth = run_oracle(graph, AP, rng.permutation(10)).depth
        family = coherent_matchings(graph, depth)
        for j, matching in enumerate(family, start=1):
            assert set(np.flatnonzero(matching.of_hyp >= 0)) == set(np.flatnonzero(depth >= j))
            assert all(graph.depth[i, g] >= j for i, g in matching.pairs())
            assert len({g for _, g in matching.pairs()}) == matching.size
        read = carriers(depth, family)
        for i, j, g in read.support:
            assert j < depth[i] and family[j - 1].of_hyp[i] == g != read.partner[i]


def test_coherent_matchings_reject_a_set_that_is_no_chain():
    graph = LadderGraph(np.array([[2], [2]]), 2)
    with pytest.raises(ValueError):
        coherent_matchings(graph, np.array([2, 1]))


# -- projection ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", FRACTIONAL, ids=range(len(FRACTIONAL)))
def test_fractional_components(case):
    """Components with a fractional root vertex. Branching closes the ones with an integrality gap, the bound the others."""
    graph, profile = LadderGraph(np.array(case["depth"]), case["k"]), Profile.of(range(1, case["k"] + 1))
    logits = np.array(case["logits"])
    target = project_component(graph, profile, logits, options=replace(EXACT, keep_certificate=True))
    best, _ = projection_value(graph, profile, logits)
    assert target.gap == 0.0 and target.root_bound == pytest.approx(case["root"], abs=1e-6)
    assert target.how == ("branched" if case["root"] > case["value"] + 1e-6 else "root")
    assert objective(target.depth, logits, profile.levels) == pytest.approx(best, abs=1e-9)
    assert best == pytest.approx(case["value"], abs=1e-6)
    verdict = check_certificate(target.certificate)
    assert verdict.accepted and verdict.gap <= Fraction(1, 10**8)
    assert project_component(graph, profile, logits, options=EXACT).gap == 0.0  # the presolved search closes as well


def test_node_cap_returns_a_valid_target_with_a_certified_gap():
    met = 0
    for case in FRACTIONAL:
        graph, profile = LadderGraph(np.array(case["depth"]), case["k"]), Profile.of(range(1, case["k"] + 1))
        logits = np.array(case["logits"])
        options = SolverOptions(node_cap=1, time_cap=float("inf"), keep_certificate=True)
        target = project_component(graph, profile, logits, options=options)
        best, _ = projection_value(graph, profile, logits)
        value = objective(target.depth, logits, profile.levels)
        assert is_chain_of_bases(graph, target.depth)
        assert value <= best + 1e-9 <= value + target.gap + 1e-8
        verdict = check_certificate(target.certificate)
        assert verdict.accepted and float(verdict.gap) == pytest.approx(target.gap, abs=1e-8)
        met += target.gap > 0
    assert met  # some of the stored components leave a gap after one node


def test_checker_rejects_tampered_certificates(tmp_path):
    example = scenes.greedy_misses()
    options = SolverOptions(time_cap=float("inf"), keep_certificate=True)
    stored = project_component(example.graph(AP), AP, example.logits, options=options).certificate
    path = tmp_path / "certificate.json"
    stored.save(path)
    assert check_certificate(Certificate.load(path)).accepted

    wrong_chain = Certificate.load(path)
    wrong_chain.chain = [10, 10, 10]
    assert not check_certificate(wrong_chain).accepted
    missing_leaf = Certificate.load(path)
    missing_leaf.leaves = []
    assert not check_certificate(missing_leaf).accepted
    weaker = Certificate.load(path)
    weaker.leaves[0].dual = [0] * len(weaker.leaves[0].dual)
    assert check_certificate(weaker).gap > check_certificate(stored).gap  # any dual is sound, a poor one proves less


def test_presolve_keeps_one_projection(rng):
    for _ in range(300):
        graph = random_graph(rng, 9, 3, 0.45)
        logits = np.round(rng.normal(0, 2, 9), 1)
        if not ranks(graph)[0]:
            continue
        kept = exchange_presolve(graph, convention(logits))
        full = max(objective(d, logits, AP.levels) for d in enumerate_chains(graph))
        inside = max(objective(d, logits[kept], AP.levels) for d in enumerate_chains(graph.subgraph(kept)))
        assert inside == pytest.approx(full, abs=1e-9)


def test_lp_order_rounding_never_loses_to_the_greedy(rng):
    for _ in range(60):
        graph = random_graph(rng, 8, 3, 0.5)
        logits = rng.normal(0, 2, 8)
        if not ranks(graph)[0]:
            continue
        target = lp_order_rounding(graph, AP, logits)
        greedy = run_oracle(graph, AP, convention(logits)).depth
        best, _ = projection_value(graph, AP, logits)
        value = objective(target.depth, logits, AP.levels)
        assert value >= objective(greedy, logits, AP.levels) - 1e-12
        assert best <= value + target.gap + 1e-8


# -- the compiled kernel -------------------------------------------------------------------------------------------------
def test_kernel_is_available():
    assert native.available(), "the test suite covers the compiled kernel; install a C++ compiler"


@pytest.mark.parametrize("generator", ["projection", "greedy", "native", "lp_order"])
def test_label_image_equals_the_reference(rng, generator):
    for _ in range(150):
        graph = random_graph(rng, int(rng.integers(1, 25)), int(rng.integers(1, 8)), 0.25)
        n = graph.n_hypotheses
        logits, native_scores = np.round(rng.normal(-1, 2, n), 2), np.round(rng.random(n), 1)
        slow = matching_target(graph, AP, logits, native_scores, generator, EXACT)
        fast = label_image(SparseLadder.from_graph(graph), AP, logits, native_scores, generator, EXACT)
        assert np.array_equal(slow.depth, fast.depth) and np.array_equal(slow.partner, fast.partner)
        assert np.array_equal(slow.free, fast.free)
        # the engine skips the root program where a structural test already proves the greedy chain optimal
        assert slow.how == fast.how or generator == "lp_order"
        assert np.array_equal(slow.support, fast.support)
        assert is_chain_of_bases(graph, fast.depth)


def test_label_image_without_the_kernel(rng, monkeypatch):
    images = [(SparseLadder.from_graph(random_graph(rng, 15, 6, 0.2)), rng.normal(0, 1, 15)) for _ in range(60)]
    expected = [label_image(ladder, AP, logits) for ladder, logits in images]
    monkeypatch.setattr(native, "_library", None)
    monkeypatch.setattr(native, "_tried", True)
    for (ladder, logits), compiled in zip(images, expected):
        found = label_image(ladder, AP, logits)
        for name in ("depth", "partner", "support", "free"):
            assert np.array_equal(getattr(found, name), getattr(compiled, name)), name


def test_sparse_ladder_round_trip(rng):
    similarity = similarity_matrix(rng, 12, 5)
    hyp, obj = np.nonzero(similarity)
    shuffled = rng.permutation(hyp.size)
    ladder = SparseLadder.from_edges(12, 5, AP, hyp[shuffled], obj[shuffled], similarity[hyp, obj][shuffled])
    assert np.array_equal(ladder.dense().depth, LadderGraph.from_similarity(similarity, AP).depth)


def test_labeller_keeps_the_input_order():
    labeller = Labeller(workers=3)
    assert labeller.map(lambda v: v * v, range(20), cost=float) == [v * v for v in range(20)]
    assert labeller.map(lambda v: v, [], cost=float) == []


def test_images_without_objects_or_hypotheses():
    empty = SparseLadder.from_edges(0, 3, AP, *(np.zeros(0, int),) * 2, np.zeros(0))
    target = label_image(empty, AP, np.zeros(0))
    assert target.depth.size == 0 and target.free.all()  # every object is free
    background = SparseLadder.from_edges(4, 0, AP, *(np.zeros(0, int),) * 2, np.zeros(0))
    assert not label_image(background, AP, np.zeros(4)).levels.any()


# -- assignment controls ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rule", ["astar", "asharp"])
def test_assignment_rules_against_enumeration(rng, rule):
    from mocs.diagnostics.headroom import partial_matchings

    for _ in range(80):
        graph = random_graph(rng, 5, 3, 0.6)
        logits = rng.normal(0, 2, 5)
        ladder = AP.level_of(graph.depth)
        second = (lambda i, g: 1 / (1 + np.exp(-logits[i]))) if rule == "astar" else (lambda i, g: ladder[i, g] * logits[i])
        key = lambda pairs: (round(sum(ladder[i, g] for i, g in pairs), 9), sum(second(i, g) for i, g in pairs))
        best = max(key(m) for m in partial_matchings(graph))
        found = key(assign(graph, AP, logits, rule))
        assert found[0] == best[0] and found[1] == pytest.approx(best[1], abs=1e-6)


def test_single_threshold_makes_the_families_coincide(rng):
    half = Profile.ap50()
    for _ in range(100):
        similarity = similarity_matrix(rng, 8, 4, 0.4)
        graph = LadderGraph.from_similarity(similarity, half)
        logits = rng.normal(0, 2, 8)
        matching = matching_target(graph, half, logits).depth
        for rule in ("astar", "asharp"):
            assert np.array_equal(assignment_target(graph, half, assign(graph, half, logits, rule)).depth, matching)


# -- effective target and second hypotheses --------------------------------------------------------------------------------
def test_admission_keeps_the_best_pairs_and_the_host_positives():
    logits = np.array([[3.0, -9.0], [1.0, 2.0], [-8.0, 0.0]])
    host = np.array([[False, False], [False, False], [True, False]])
    assert admit(logits, host, cap=2).tolist() == [0, 3, 4]
    assert admit(logits, host, cap=2, union=False).tolist() == [0, 3]


def test_strict_target_drops_only_the_first_exception():
    graph = LadderGraph(np.array([[8], [6]]), 10)
    logits = np.array([1.0, -1.0])
    pairs = Pairs(
        np.arange(2), np.zeros(2, int), np.zeros(2, int), logits, np.array([False, True]), np.array([0.0, 0.55]),
        np.array([-1, 0]),
    )  # fmt: skip
    oracle = matching_target(graph, AP, logits)
    assert effective_target(pairs, oracle).target.tolist() == pytest.approx([0.8, 0.55])
    assert effective_target(pairs, oracle).regress.tolist() == [[0, 0], [1, 0]]
    assert effective_target(pairs, oracle, strict=True).target.tolist() == pytest.approx([0.8, 0.0])


def test_pooled_destinations_equal_the_per_primary_rule(rng):
    for _ in range(60):
        scene = scenes.random_scene(rng, 6)
        similarity = scene.similarity()
        chain = reference_chain(LadderGraph.from_similarity(similarity, AP), AP, scene.logits)
        anchors = rng.permutation(len(similarity))
        for rule in ("free", "unassigned", "nearest"):
            ids, chosen = anchor_destinations(chain, similarity, anchors, 0.3, rule)
            assert np.array_equal(chosen[anchors], destinations(chain, similarity, 0.3, rule))
            assert np.array_equal(ids, np.arange(len(similarity)))
