"""The device side of the target construction: admission, sparse feasibility, partners, second hypotheses."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import AP

from mocs import scenes
from mocs.config import MOCSConfig
from mocs.core.graph import LadderGraph
from mocs.core.oracle import convention, run_oracle
from mocs.core.projection import SolverOptions
from mocs.core.second import destinations, reference_chain
from mocs.core.target import matching_target
from mocs.data.lists import oks_matrix
from mocs.hosts.builder import HostAssignment, Objects, TargetBuilder
from mocs.hosts.similarity import BoxSimilarity, KeypointSimilarity, MaskSimilarity
from mocs.scenes import iou_matrix

EXACT = dict(time_cap=float("inf"), workers=1)


def nothing_assigned(batch: int, anchors: int, classes: int) -> HostAssignment:
    return HostAssignment(
        torch.zeros(batch, anchors, dtype=torch.bool), torch.zeros(batch, anchors, dtype=torch.long),
        torch.zeros(batch, anchors, classes),
    )  # fmt: skip


def scene_batch(rng, sizes, classes=1):
    """Synthetic crowds padded to one batch, coordinates in pixels."""
    crowd = [scenes.random_scene(rng, n) for n in sizes]
    anchors = max(len(s.hypotheses) for s in crowd) + 2
    most = max(sizes)
    logits = torch.full((len(crowd), anchors, classes), -12.0, dtype=torch.float64)
    boxes = torch.zeros(len(crowd), anchors, 4, dtype=torch.float64)
    objects, valid = torch.zeros(len(crowd), most, 4, dtype=torch.float64), torch.zeros(len(crowd), most, dtype=torch.bool)
    for x, s in enumerate(crowd):
        n = len(s.hypotheses)
        logits[x, :n, 0] = torch.as_tensor(s.logits)
        boxes[x, :n] = torch.as_tensor(s.hypotheses)
        objects[x, : len(s.objects)], valid[x, : len(s.objects)] = torch.as_tensor(s.objects), True
    labels = torch.zeros(len(crowd), most, dtype=torch.long)
    return crowd, logits, boxes * 1000, labels, objects * 1000, valid


def test_batch_equals_the_reference_per_image(rng):
    crowd, logits, boxes, labels, objects, valid = scene_batch(rng, [5, 8, 3, 6])
    builder = TargetBuilder(MOCSConfig(floor=1e-4, **EXACT))
    out = builder(logits, nothing_assigned(4, *logits.shape[1:]), Objects(labels, valid), BoxSimilarity(boxes, objects))
    for x, scene in enumerate(crowd):
        n = len(scene.hypotheses)
        graph = LadderGraph.from_similarity(
            iou_matrix(boxes[x, :n].float().numpy(), objects[x, : len(scene.objects)].float().numpy()), AP
        )
        expected = matching_target(graph, AP, scene.logits, options=SolverOptions(time_cap=float("inf")))
        assert np.allclose(out.target[x, :n, 0].numpy(), expected.levels, atol=1e-6)
        assert not out.target[x, n:].any()
        mine = out.regress[out.regress[:, 0] == x][:, 1:].numpy()
        held = np.flatnonzero(expected.depth > 0)
        assert np.array_equal(mine[np.argsort(mine[:, 0])], np.column_stack([held, expected.partner[held]]))
        support = out.hinge[out.hinge[:, 0] == x][:, 1:].numpy()
        assert sorted(map(tuple, support)) == sorted(map(tuple, expected.support))
    assert out.mass.sum().item() == pytest.approx(out.level.sum().item(), rel=1e-6)


def test_threads_change_nothing(rng):
    _, logits, boxes, labels, objects, valid = scene_batch(rng, [5, 8, 3, 6, 7, 4])
    args = logits, nothing_assigned(6, *logits.shape[1:]), Objects(labels, valid), BoxSimilarity(boxes, objects)
    one, many = (TargetBuilder(MOCSConfig(workers=w, time_cap=float("inf")))(*args) for w in (1, 4))
    assert torch.equal(one.target, many.target) and torch.equal(one.regress, many.regress)


def test_images_without_objects(rng):
    _, logits, boxes, labels, objects, valid = scene_batch(rng, [5, 4])
    valid[1] = False
    host = nothing_assigned(2, *logits.shape[1:])
    out = TargetBuilder(MOCSConfig(**EXACT))(logits, host, Objects(labels, valid), BoxSimilarity(boxes, objects))
    assert out.target[0].any() and not out.target[1].any()
    empty = Objects(labels[:, :0], valid[:, :0])
    out = TargetBuilder(MOCSConfig(second="free", **EXACT))(
        logits, host, empty, BoxSimilarity(boxes, objects[:, :0]), logits, BoxSimilarity(boxes, objects[:, :0]),
    )  # fmt: skip
    assert not out.target.any() and out.regress2.shape == (0, 3)


def test_unexecuted_host_positive_keeps_its_target():
    boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 8.0]]])
    objects = torch.tensor([[[0.0, 0.0, 10.0, 10.0]]])
    logits = torch.tensor([[[2.0], [-1.0]]])
    host = HostAssignment(torch.tensor([[False, True]]), torch.zeros(1, 2, dtype=torch.long), torch.tensor([[[0.0], [0.77]]]))
    truth = Objects(torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
    kernel = BoxSimilarity(boxes, objects)
    loose = TargetBuilder(MOCSConfig(**EXACT))(logits, host, truth, kernel)
    assert loose.target[0, :, 0].tolist() == pytest.approx([1.0, 0.77])
    assert loose.regress.tolist() == [[0, 0, 0], [0, 1, 0]] and loose.stats["kept_host"] == 1
    assert (loose.stats["target_mass"], loose.stats["kept_mass"]) == (pytest.approx(1.77), pytest.approx(0.77))
    strict = TargetBuilder(MOCSConfig(strict=True, **EXACT))(logits, host, truth, kernel)
    assert strict.target[0, :, 0].tolist() == pytest.approx([1.0, 0.0])
    # below the floor the pair is admitted through the union only
    faint = torch.tensor([[[2.0], [-9.0]]])
    assert TargetBuilder(MOCSConfig(**EXACT))(faint, host, truth, kernel).pairs.shape[0] == 2
    alone = TargetBuilder(MOCSConfig(union=False, **EXACT))(faint, host, truth, kernel)
    assert alone.pairs.shape[0] == 1 and alone.target[0, 1, 0].item() == pytest.approx(0.77)  # off the list, the host's target


def test_second_hypotheses_follow_the_reference_set(rng):
    crowd, logits, boxes, labels, objects, valid = scene_batch(rng, [6, 9, 4])
    jitter = boxes + torch.as_tensor(rng.normal(0, 15, boxes.shape))
    logits2 = torch.where(logits > -10, torch.as_tensor(rng.normal(-1, 1, logits.shape)), logits)
    builder = TargetBuilder(MOCSConfig(second="free", floor=1e-4, **EXACT))
    args = (logits, nothing_assigned(3, *logits.shape[1:]), Objects(labels, valid), BoxSimilarity(boxes, objects))
    out = builder(*args, logits2, BoxSimilarity(jitter, objects))
    moved = builder(*args, logits2.flip(1), BoxSimilarity(jitter.flip(1), objects))
    assert torch.equal(out.regress2, moved.regress2)  # destinations read the primaries alone
    for x, scene in enumerate(crowd):
        n = len(scene.hypotheses)
        own, other = (
            iou_matrix(b[x, :n].float().numpy(), objects[x, : len(scene.objects)].float().numpy()) for b in (boxes, jitter)
        )
        chain = reference_chain(LadderGraph.from_similarity(own, AP), AP, scene.logits)
        chosen = destinations(chain, own, 0.3, "free")
        rows = out.regress2[out.regress2[:, 0] == x][:, 1:].tolist()
        assert sorted(rows) == [[int(a), int(chosen[a])] for a in np.flatnonzero(chosen >= 0)]
        joint = LadderGraph.from_similarity(np.vstack([own, other]), AP)
        z = np.concatenate([scene.logits, logits2[x, :n, 0].numpy()])
        levels = matching_target(joint, AP, z, options=SolverOptions(time_cap=float("inf"))).levels
        assert np.allclose(np.concatenate([out.target[x, :n, 0], out.target2[x, :n, 0]]), levels, atol=1e-6)


@pytest.mark.parametrize("target", ["ladder", "astar", "asharp", "greedy", "lp_order", "step_deviation"])
def test_other_targets_run_and_stay_below_the_ranks(rng, target):
    crowd, logits, boxes, labels, objects, valid = scene_batch(rng, [5, 7])
    iou = [iou_matrix(boxes[x].numpy(), objects[x].numpy()) for x in range(2)]
    positive, partner = torch.zeros(2, logits.shape[1], dtype=torch.bool), torch.zeros(2, logits.shape[1], dtype=torch.long)
    value = torch.zeros(*logits.shape)
    for x, scene in enumerate(crowd):
        for g in range(len(scene.objects)):
            a = int(iou[x][:, g].argmax())
            positive[x, a], partner[x, a], value[x, a, 0] = True, g, float(iou[x][a, g])
    config = MOCSConfig(target=target, **EXACT)
    out = TargetBuilder(config)(
        logits, HostAssignment(positive, partner, value), Objects(labels, valid), BoxSimilarity(boxes, objects)
    )
    for x, scene in enumerate(crowd):
        n = len(scene.hypotheses)
        graph = LadderGraph.from_similarity(iou[x][:n, : len(scene.objects)], AP)
        full = run_oracle(graph, AP, convention(scene.logits)).levels.sum()
        found = out.level[(out.pairs[:, 0] == x)].sum().item()
        kept = value[x][positive[x]].sum().item()
        assert found <= full + kept + 1e-5
        if config.matching_family:
            assert found >= full - 1e-5
    assert out.hinge.shape[0] == 0 or config.matching_family


# -- similarity kernels --------------------------------------------------------------------------------------------------
def test_keypoint_similarity_is_the_evaluators(rng):
    predicted = torch.as_tensor(rng.uniform(0, 50, (1, 6, 5, 2)))
    truth = torch.as_tensor(np.concatenate([rng.uniform(0, 50, (1, 3, 5, 2)), rng.integers(0, 3, (1, 3, 5, 1))], -1))
    truth[0, 2, :, 2] = 0  # a person without labelled joints reaches nothing
    area, sigmas = torch.tensor([[900.0, 400.0, 500.0]]), torch.tensor([0.026, 0.025, 0.035, 0.079, 0.107])
    kernel = KeypointSimilarity(predicted, truth, area, sigmas)
    b, a = torch.zeros(6, dtype=torch.long), torch.arange(6)
    expected = oks_matrix(predicted[0].numpy(), truth[0].numpy(), area[0].numpy(), sigmas.numpy())
    expected[:, 2] = 0
    assert np.allclose(kernel.matrix(b, a).numpy(), expected, atol=1e-5)
    g = torch.tensor([0, 1, 0, 1, 0, 1])
    assert torch.allclose(kernel.paired(b, a, g).double(), kernel.matrix(b, a)[a, g], atol=1e-6)


def test_an_overlap_on_a_threshold_is_feasible_there():
    """Overlaps of exactly 0.50, 0.55, ..., 0.95 reach 1, 2, ..., 10 thresholds, for boxes and for masks."""
    b, a = torch.zeros(10, dtype=torch.long), torch.arange(10)
    objects = torch.tensor([[[60.0 * n, 0, 60 * n + 40, 80] for n in range(10)]])
    boxes = torch.tensor([[[60.0 * n, 0, 60 * n + 20 + 2 * n, 80] for n in range(10)]])
    assert AP.depth(BoxSimilarity(boxes, objects).matrix(b, a).numpy()).diagonal().tolist() == list(range(1, 11))
    truth, prototypes = torch.zeros(1, 1, 2, 20), torch.zeros(1, 10, 2, 20)
    truth[0, 0, 0] = 1.0  # an object of 20 pixels and masks of 10 to 19 of them
    for n in range(10):
        prototypes[0, n, 0, : 10 + n] = 1.0
    kernel = MaskSimilarity(torch.eye(10)[None], prototypes, torch.tensor([[[0.0, 0, 20, 2]] * 10]), torch.ones(1), truth)
    assert AP.depth(kernel.matrix(b, a).numpy())[:, 0].tolist() == list(range(1, 11))


def test_mask_similarity_uses_hard_masks_for_feasibility():
    prototypes = torch.zeros(1, 2, 8, 8)
    prototypes[0, 0, 2:6, 2:6] = 1.0
    prototypes[0, 1] = 1.0
    coefficients = torch.tensor([[[20.0, -10.0], [0.0, 5.0]]], requires_grad=True)
    boxes = torch.tensor([[[0.0, 0.0, 32.0, 32.0], [8.0, 8.0, 24.0, 16.0]]])
    objects = torch.zeros(1, 1, 8, 8)
    objects[0, 0, 2:6, 2:6] = 1.0
    kernel = MaskSimilarity(coefficients, prototypes, boxes, torch.tensor([0.25]), objects)
    b, a = torch.zeros(2, dtype=torch.long), torch.arange(2)
    assert kernel.matrix(b, a)[:, 0].tolist() == pytest.approx([1.0, 0.5])  # the second mask is cropped to its box
    soft = kernel.paired(b, a, torch.zeros(2, dtype=torch.long))
    assert soft[0].item() == pytest.approx(1.0, abs=1e-2) and torch.autograd.grad(soft.sum(), coefficients)[0].abs().sum() > 0
