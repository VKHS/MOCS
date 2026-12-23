"""Average precision against the reference evaluator, and the pedestrian metrics on lists worked out by hand."""

import contextlib
import io

import numpy as np
import pytest
from conftest import AP

from mocs import native
from mocs.core.profile import Profile
from mocs.data.lists import overlap_with_regions
from mocs.evaluation import ImageResult, evaluate, jaccard_index, miss_rate
from mocs.evaluation.ap import hits
from mocs.scenes import iou_matrix


def random_dataset(rng, images: int, classes: int):
    """Annotations with crowd regions and noisy detections, once as COCO records and once as image results."""
    records, annotations, detections, results = [], [], [], []
    for x in range(images):
        n, m = int(rng.integers(0, 8)), int(rng.integers(0, 25))
        corner = rng.uniform(0, 60, (n, 2))
        truth, truth_cls = np.concatenate([corner, corner + rng.uniform(15, 40, (n, 2))], 1), rng.integers(0, classes, n)
        if n:
            source = rng.integers(0, n, m)
            found = truth[source] + rng.normal(0, 4, (m, 4))
            found[:, 2:] = np.maximum(found[:, 2:], found[:, :2] + 2)
            cls = np.where(rng.random(m) < 0.85, truth_cls[source], rng.integers(0, classes, m))
        else:
            corner = rng.uniform(0, 60, (m, 2))
            found, cls = np.concatenate([corner, corner + rng.uniform(10, 30, (m, 2))], 1), rng.integers(0, classes, m)
        score, crowd = np.round(rng.random(m), 3), rng.random(n) < 0.12
        records.append({"id": x})
        size = lambda b: [float(v) for v in (*b[:2], *(b[2:] - b[:2]))]
        for g in range(n):
            box = size(truth[g])
            annotations.append({"id": len(annotations) + 1, "image_id": x, "category_id": int(truth_cls[g]), "bbox": box,
                                "area": box[2] * box[3], "iscrowd": int(crowd[g])})  # fmt: skip
        detections += [
            {"image_id": x, "category_id": int(cls[i]), "bbox": size(found[i]), "score": float(score[i])} for i in range(m)
        ]
        cover = overlap_with_regions(found, truth[crowd]) * (cls[:, None] == truth_cls[crowd][None])
        results.append(ImageResult(score, cls, iou_matrix(found, truth[~crowd]), truth_cls[~crowd], cover.max(1, initial=0)))
    return records, annotations, detections, results


def test_official_ap_equals_pycocotools():
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)
    for _ in range(4):
        records, annotations, detections, results = random_dataset(rng, 50, 3)
        with contextlib.redirect_stdout(io.StringIO()):
            truth = COCO()
            truth.dataset = {"images": records, "annotations": annotations, "categories": [{"id": c} for c in range(3)]}
            truth.createIndex()
            judge = COCOeval(truth, truth.loadRes(detections), "bbox")
            judge.evaluate(), judge.accumulate(), judge.summarize()
        ours = evaluate(results, AP, 100, per_category=True)
        assert ours.ap == pytest.approx(100 * judge.stats[0], abs=1e-8)
        assert evaluate(results, Profile.ap50(), 100, per_category=True).ap == pytest.approx(100 * judge.stats[1], abs=1e-8)


@pytest.mark.parametrize("exact", [False, True])
def test_compiled_hits_equal_the_reference(rng, monkeypatch, exact):
    _, _, _, results = random_dataset(rng, 25, 2)
    ladders = [(r.ladder(AP), np.argsort(-r.score, kind="stable")) for r in results]
    fast = [hits(ladder, order, exact) for ladder, order in ladders]
    monkeypatch.setattr(native, "_library", None)
    monkeypatch.setattr(native, "_tried", True)
    for (ladder, order), found in zip(ladders, fast):
        assert np.array_equal(hits(ladder, order, exact), found)


def one_class(score, similarity, ignore=None) -> ImageResult:
    similarity = np.asarray(similarity, dtype=float)
    return ImageResult(
        np.asarray(score, float), np.zeros(len(score), int), similarity, np.zeros(similarity.shape[1], int), ignore
    )


def test_budget_is_per_image_across_classes():
    image = ImageResult(np.array([0.9, 0.8]), np.array([0, 1]), np.eye(2), np.array([0, 1]))
    assert evaluate([image], AP, 1).by_category == {0: pytest.approx(100.0), 1: 0.0}
    assert evaluate([image], AP, 1, per_category=True).ap == pytest.approx(100.0)


def test_miss_rate_by_hand():
    # one image, two objects: hit, false positive, hit; the miss rate is 0.5 until one false positive per image is allowed
    image = one_class([0.9, 0.8, 0.7], [[1, 0], [0, 0], [0, 1]])
    assert miss_rate([image]) == pytest.approx(100 * (0.5**8 * 1e-10) ** (1 / 9), rel=1e-6)
    assert miss_rate([one_class([], np.zeros((0, 2)))]) == 100.0


def test_jaccard_index_by_hand():
    image = one_class([0.9, 0.6, 0.3], [[1, 0], [0, 1], [0, 0]])
    value, threshold = jaccard_index([image])
    assert value == pytest.approx(100.0) and 0.3 <= threshold < 0.6
    covered = one_class([0.9, 0.6, 0.55], [[1, 0], [0, 1], [0, 0]], np.array([0, 0, 0.9]))
    assert jaccard_index([covered])[0] == pytest.approx(100.0)  # the box on the ignore region is dropped
