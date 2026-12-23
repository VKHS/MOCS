"""The adapter for decoder-based detectors, on queries with known boxes."""

import pytest

torch = pytest.importorskip("torch")

from mocs.config import MOCSConfig
from mocs.hosts.decoder import DecoderCriterion, to_corners
from mocs.losses import paired_iou

SETTINGS = dict(workers=1, time_cap=float("inf"))


def example():
    """Two images: two overlapping persons with three queries around them, and an image without objects."""
    objects = torch.tensor([[0.40, 0.5, 0.20, 0.6], [0.46, 0.5, 0.20, 0.6]])
    queries = torch.tensor([[0.40, 0.5, 0.20, 0.6], [0.44, 0.5, 0.20, 0.6], [0.36, 0.5, 0.20, 0.6], [0.80, 0.2, 0.10, 0.1]])
    boxes = torch.stack([queries, queries]).requires_grad_(True)
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0]).view(1, 4, 1).repeat(2, 1, 1).requires_grad_(True)
    targets = [
        {"labels": torch.zeros(2, dtype=torch.long), "boxes": objects},
        {"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)},
    ]
    nothing = torch.zeros(0, dtype=torch.long)
    hungarian = [(torch.tensor([0, 1]), torch.tensor([0, 1])), (nothing, nothing)]
    return logits, boxes, targets, hungarian


def test_final_layer_loss():
    logits, boxes, targets, hungarian = example()
    criterion = DecoderCriterion(MOCSConfig(**SETTINGS))
    out = criterion(logits, boxes, targets, hungarian)
    iou = paired_iou(to_corners(boxes[0, :3])[:, None], to_corners(targets[0]["boxes"])[None])
    depth = (iou[..., None] >= torch.arange(50, 100, 5) / 100).sum(-1)
    level = out.targets.target[0, :, 0]
    assert level[0].item() == pytest.approx(1.0) and level[3] == 0 and not out.targets.target[1].any()
    assert level.sum().item() == pytest.approx(out.normalizer.item())
    # partners of the carriers are feasible at their levels, and both lists have one entry per image
    queries, partners = out.indices[0]
    assert (depth[queries, partners] / 10 >= level[queries] - 1e-6).all() and out.indices[1][0].numel() == 0
    assert out.second_indices is None and len(out.weight) == 2
    (out.classification + out.hinge).backward()
    assert logits.grad.abs().sum() > 0


def test_target_substitution_keeps_the_hungarian_pairs():
    logits, boxes, targets, hungarian = example()
    out = DecoderCriterion(MOCSConfig(regress_carriers=False, sorting="none", hinge_weight=0.0, **SETTINGS))(
        logits, boxes, targets, hungarian
    )
    assert out.indices is hungarian and out.hinge == 0


def test_second_queries_get_a_free_object():
    logits, boxes, targets, _ = example()
    keep = [0, 3]  # one query on the first person, none on the second
    logits, boxes = logits[:, keep].detach().requires_grad_(True), boxes[:, keep].detach().requires_grad_(True)
    nothing = torch.zeros(0, dtype=torch.long)
    pairs = [(torch.tensor([0]), torch.tensor([0])), (nothing, nothing)]
    second = boxes.detach().clone().requires_grad_(True), (logits.detach() - 1).requires_grad_(True)
    out = DecoderCriterion(MOCSConfig(second="free", **SETTINGS))(
        logits, boxes, targets, pairs, logits2=second[1], boxes2=second[0]
    )
    assert [v.tolist() for v in out.second_indices[0]] == [[0], [1]]
    assert out.targets.target2[0, 0, 0] > 0  # the copy executes where the first query leaves an object free
    out.classification.backward()
    assert second[1].grad.abs().sum() > 0


def test_quality_of_the_host_is_kept_for_its_unexecuted_positives():
    logits, boxes, targets, _ = example()
    pairs = [(torch.tensor([0, 3]), torch.tensor([0, 1])), example()[3][1]]  # query 3 reaches nothing
    quality = torch.full((2, 4), 0.42)
    out = DecoderCriterion(MOCSConfig(**SETTINGS))(logits, boxes, targets, pairs, quality=quality)
    assert out.targets.target[0, 3, 0].item() == pytest.approx(0.42)
    strict = DecoderCriterion(MOCSConfig(strict=True, **SETTINGS))(logits, boxes, targets, pairs, quality=quality)
    assert strict.targets.target[0, 3, 0] == 0
