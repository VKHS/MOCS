"""Census, wedge share, accounting, headroom, deficit and edits on cases that can be checked directly."""

from fractions import Fraction

import numpy as np
import pytest
from conftest import AP

from mocs import scenes, stats
from mocs.core.graph import LadderGraph
from mocs.core.second import gate_objects, reference_chain
from mocs.data.lists import COCO_SIGMAS, oks_matrix
from mocs.diagnostics.accounting import account
from mocs.diagnostics.census import box_iou, exact_iou, oks_sharing_bounds, shareable_mass, sharing_depth
from mocs.diagnostics.deficit import candidate_deficit, projection_statistics
from mocs.diagnostics.edits import best_configuration, per_threshold_bound
from mocs.diagnostics.headroom import headroom
from mocs.diagnostics.wedge import wedge_share
from mocs.evaluation.ap import ImageResult, evaluate


def crowd_lists(rng, count=12, n=6):
    out = []
    for _ in range(count):
        scene = scenes.random_scene(rng, n)
        k = len(scene.hypotheses)
        out.append((scene, ImageResult(scene.scores, np.zeros(k, int), scene.similarity(), np.zeros(n, int))))
    return out


# -- census ------------------------------------------------------------------------------------------------------------
def test_exact_overlap_is_rational_for_whole_numbers():
    """24 of 40 pixels are exactly 3/5, so the pair is feasible at 0.60; a float corner is refused, not rounded."""
    assert exact_iou([0, 0, 24, 1], [0, 0, 40, 1]) == Fraction(3, 5)
    assert AP.depth(np.array([[exact_iou([0, 0, 20 + 2 * n, 1], [0, 0, 40, 1]) for n in range(10)]])).tolist() == [
        [*range(1, 11)]
    ]
    with pytest.raises(TypeError):
        exact_iou([0.0, 0, 24, 1], [0, 0, 40, 1])


def test_sharing_depth_brackets_a_dense_search(rng):
    corner = rng.uniform(0, 1, (40, 2))
    a = np.concatenate([corner, corner + rng.uniform(0.3, 1, (40, 2))], 1)
    b = a + np.concatenate([rng.normal(0, 0.12, (40, 2))] * 2, 1) + rng.normal(0, 0.03, (40, 4))
    found = sharing_depth(a, b, AP)
    assert np.array_equal(found.certified, found.possible)
    t = rng.random((40, 20000, 4))
    low, high = np.minimum(a, b)[:, None], np.maximum(a, b)[:, None]
    pool = low + t * (high - low)
    best = np.minimum(box_iou(pool, a[:, None]), box_iou(pool, b[:, None])).max(1)
    assert np.all(np.searchsorted(AP.u, best, side="right") <= found.possible)  # no sampled box beats the certificate


def test_shifted_boxes_share_up_to_a_known_threshold():
    # equal boxes shifted by s along one axis: the best shared box is the one halfway, with IoU (1 - s/2) / (1 + s/2)
    shift = np.array([0.1, 0.3, 0.5, 0.8])
    a = np.tile([0.0, 0.0, 1.0, 1.0], (4, 1))
    b = a + shift[:, None] * np.array([1, 0, 1, 0])
    limit = (1 - shift / 2) / (1 + shift / 2)
    assert np.all(sharing_depth(a, b, AP).certified >= np.searchsorted(AP.u, limit, side="right"))
    assert np.all(sharing_depth(a, b, AP).possible <= np.searchsorted(AP.u, (1 + (1 - shift) / (1 + shift)) / 2, side="right"))


def test_shareable_mass_counts_objects_with_a_partner():
    together, apart = np.array([[0, 0, 1, 1], [0.1, 0, 1.1, 1]]), np.array([[0, 0, 1, 1], [5, 5, 6, 6]])
    mass = shareable_mass([together, apart], [np.zeros(2, int), np.zeros(2, int)], AP)
    assert mass.lower == mass.upper and 0.4 < mass.lower <= 0.5
    assert shareable_mass([together], [np.array([0, 1])], AP).upper == 0.0  # different classes never share


def test_keypoint_bounds_enclose_sampled_poses(rng):
    for _ in range(2):
        a = rng.uniform(0, 40, (17, 2))
        b = a + rng.normal(0, 3, (17, 2))
        seen, area = np.full(17, 2), np.array([900.0, 1200.0])
        found = oks_sharing_bounds(a, b, seen, seen, *area, COCO_SIGMAS)
        t = rng.random((4000, 17, 1))
        truth = np.stack([np.column_stack([v, seen]) for v in (a, b)])
        sampled = oks_matrix(a * (1 - t) + b * t, truth, area, COCO_SIGMAS).min(1).max()
        assert oks_matrix(found.witness[None], truth, area, COCO_SIGMAS).min() == pytest.approx(found.lower, abs=1e-6)
        assert max(sampled, found.lower) <= found.upper + 1e-9 and found.upper - found.lower <= 0.015


# -- lists ---------------------------------------------------------------------------------------------------------------
def test_wedge_share_by_hand():
    # the middle box overlaps both neighbours at 0.6, which overlap each other at 0.4: one centre at 0.50, 0.55 and 0.60
    s = np.array([[1, 0.6, 0.4], [0.6, 1, 0.6], [0.4, 0.6, 1]])
    assert wedge_share([s], [np.zeros(3, int)], AP) == pytest.approx(100 * 0.3 / 3)
    assert wedge_share([s], [np.arange(3)], AP) == 0.0


def test_accounting_adds_up(rng):
    lists = [image for _, image in crowd_lists(rng)]
    books = account(lists, AP, None)
    assert books.native == pytest.approx(evaluate(lists, AP, None).ap)
    assert sum(books.shares.values()) == pytest.approx(books.oracle - books.native, abs=1e-9)


def test_headroom_references_never_beat_the_oracle(rng):
    lists = [image for _, image in crowd_lists(rng, 8)]
    found = headroom(lists, AP, None, exact=True)
    assert found.bound >= 0 and found.references["R3"] >= max(found.references["R1"], found.references["R2"]) - 1e-9
    assert 0 <= found.non_expressible <= 100


def test_deficit_of_a_budget_adds_the_cut(rng):
    ladders = [image.ladder(AP) for _, image in crowd_lists(rng)]
    whole = candidate_deficit(ladders, AP)
    assert whole.total == pytest.approx(whole.geometric + whole.competition)
    totals = [candidate_deficit(ladders, AP, k).total for k in (1, 2, 4, 100)]
    assert totals == sorted(totals, reverse=True) and totals[-1] == pytest.approx(whole.total)


def test_projection_statistics_cover_every_component(rng):
    crowd = crowd_lists(rng)
    out = projection_statistics([image.ladder(AP) for _, image in crowd], [scene.logits for scene, _ in crowd], AP)
    shares = [v for k, v in out.items() if k.startswith("components_")]
    assert sum(shares) == pytest.approx(100.0) and out["largest_gap"] == 0.0


def test_best_configuration_stays_below_the_per_threshold_bound(rng):
    for scene, _ in crowd_lists(rng, 10):
        similarity = scene.similarity()
        graph, near = LadderGraph.from_similarity(similarity, AP), AP.depth(scene.object_similarity())
        gate = gate_objects(similarity, reference_chain(graph, AP, scene.logits).partner, 0.3)
        for mode, allowed in (("move", similarity >= 0.3), ("place", gate)):
            best = best_configuration(graph, AP, near, allowed, mode).coverage
            assert best <= per_threshold_bound(graph, AP, near, allowed, mode) + 1e-9


# -- statistics ------------------------------------------------------------------------------------------------------------
def test_equivalence_and_holm():
    base = np.array([40.0, 40.1, 39.9, 40.05, 39.95])
    noise = np.array([0.0, 0.01, 0.0, 0.01, 0.0])
    assert stats.equivalence(base + noise, base, 0.1) < 0.01 < 0.99 < stats.equivalence(base + 0.2 + noise, base, 0.1)
    assert stats.holm(np.array([0.01, 0.04, 0.03])).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_crossed_bootstrap_covers_a_constant_effect(rng):
    seeds, images = 5, 60
    effect = 0.5 + rng.normal(0, 0.1, (seeds, 1)) + rng.normal(0, 0.8, (1, images))

    def statistic(w, v):
        return float(w @ effect @ v / (w.sum() * v.sum()))

    found = stats.crossed_bootstrap(statistic, seeds, images, replicates=400, rng=rng)
    assert found.low < effect.mean() < found.high and found.mean == pytest.approx(effect.mean())


def test_shapley_values_share_the_total():
    table = {frozenset(): 0.0, frozenset("A"): 1.0, frozenset("B"): 2.0, frozenset("AB"): 4.0}
    assert stats.shapley(table) == {"A": 1.5, "B": 2.5}
    assert stats.interaction(table, ("A", "B")) == pytest.approx(1.0)
