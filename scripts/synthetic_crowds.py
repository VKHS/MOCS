"""Measurements on synthetic crowds that the documentation figures plot: edits of the list, routing rules, solver times.

python scripts/synthetic_crowds.py            # writes validation/synthetic_crowds.json, a few minutes on one core
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocs import scenes  # noqa: E402
from mocs.core.engine import SparseLadder, kernel_label, label_image  # noqa: E402
from mocs.core.graph import LadderGraph  # noqa: E402
from mocs.core.matching import coverage  # noqa: E402
from mocs.core.oracle import convention  # noqa: E402
from mocs.core.profile import Profile  # noqa: E402
from mocs.core.second import destinations, gate_objects, reference_chain  # noqa: E402
from mocs.diagnostics.deficit import candidate_deficit  # noqa: E402
from mocs.diagnostics.edits import best_configuration, configuration_coverage, per_threshold_bound  # noqa: E402

AP = Profile.ap()
RULES = ("free", "greedy", "unassigned", "nearest", "neighbourhood", "lone_gain")


def edits(sizes=(4, 6, 8, 10, 12), count: int = 150, gate: float = 0.3, seed: int = 11) -> list[dict]:
    """Deficit per scene and what moves, second hypotheses and each routing rule recover of it, in object units."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        total = dict.fromkeys(("deficit", "geometric", "competition", "move", "move_bound", "place", "place_bound", *RULES), 0.0)
        differs = met = 0
        for _ in range(count):
            scene = scenes.random_scene(rng, n)
            similarity = scene.similarity()
            graph, near = LadderGraph.from_similarity(similarity, AP), AP.depth(scene.object_similarity())
            base = coverage(graph, AP.omega)
            split = candidate_deficit([SparseLadder.from_graph(graph)], AP)
            total["deficit"] += n - base
            total["geometric"] += n * split.geometric / 100
            total["competition"] += n * split.competition / 100
            chain = reference_chain(graph, AP, scene.logits)
            onto, inside = similarity >= gate, gate_objects(similarity, chain.partner, gate)
            for mode, allowed in (("move", onto), ("place", inside)):
                best = best_configuration(graph, AP, near, allowed, mode).coverage
                bound = per_threshold_bound(graph, AP, near, allowed, mode)
                total[mode] += best - base
                total[f"{mode}_bound"] += bound - base
                met += bound - best < 1e-9
            chosen = {rule: destinations(chain, similarity, gate, rule, object_depth=near) for rule in RULES}
            for rule, choice in chosen.items():
                total[rule] += configuration_coverage(graph, AP, near, choice, "place") - base
            differs += not np.array_equal(chosen["free"], chosen["nearest"])
        out.append({"objects": n, "scenes": count, **{k: v / count for k, v in total.items()},
                    "bound_attained": met, "free_differs_from_nearest": differs})  # fmt: skip
        print(out[-1], flush=True)
    return out


def crowd(rng: np.random.Generator, objects: int, hypotheses: int) -> tuple[SparseLadder, np.ndarray]:
    """A row of objects of density three with many jittered hypotheses, about the statistics of a crowded image."""
    x, w = np.sort(rng.uniform(0, objects / 3, objects)), rng.uniform(0.8, 1.2, objects)
    source = rng.integers(0, objects, hypotheses)
    centre, width = x[source] + rng.normal(0, 0.12, hypotheses), w[source] * np.exp(rng.normal(0, 0.08, hypotheses))
    lift = np.abs(rng.normal(0, 0.06, hypotheses))
    boxes = np.column_stack([centre - width / 2, lift, centre + width / 2, 1 + lift])
    truth = np.column_stack([x - w / 2, np.zeros(objects), x + w / 2, np.ones(objects)])
    iou = scenes.iou_matrix(boxes, truth)
    i, g = np.nonzero(iou >= 0.5)
    # scores follow the best overlap with noise, as those of a trained detector do
    logits = 8 * (iou.max(1) - 0.75) + rng.normal(0, 1.0, hypotheses)
    return SparseLadder.from_edges(hypotheses, objects, AP, i, g, iou[i, g]), logits


SHAPES = ((5, 100), (10, 300), (20, 600), (40, 1000), (80, 1000), (150, 1000))
"""Objects and hypotheses of the timed crowds."""


def times(shapes=SHAPES, repeats: int = 20, seed: int = 5) -> list[dict]:
    """Milliseconds per image on one core: the compiled kernel alone and the complete projection."""
    rng = np.random.default_rng(seed)
    out = []
    for objects, hypotheses in shapes:
        kernel, whole, how, gap, changed, executed = [], [], {}, 0.0, 0, 0
        for _ in range(repeats):
            ladder, z = crowd(rng, objects, hypotheses)
            start = time.perf_counter()
            greedy = kernel_label(ladder, convention(z))
            middle = time.perf_counter()
            target = label_image(ladder, AP, z)
            kernel.append(1e3 * (middle - start))
            whole.append(1e3 * (time.perf_counter() - middle))
            for name, number in target.how.items():
                how[name] = how.get(name, 0) + number
            gap = max(gap, target.gap)
            changed += int((greedy.depth != target.depth).sum())
            executed += int((target.depth > 0).sum())
        out.append({"objects": objects, "hypotheses": hypotheses, "images": repeats, "edges": int(ladder.col.size),
                    "kernel_ms": float(np.median(kernel)), "target_ms": float(np.median(whole)),
                    "target_ms_max": float(np.max(whole)), "closed_by": how, "largest_gap": gap,
                    "changed_percent": 100 * changed / max(executed, 1)})  # fmt: skip
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    result = {
        "note": "Computed by scripts/synthetic_crowds.py on scenes of mocs.scenes.random_scene; not a detector's lists.",
        "edits": edits(), "times": times(),
    }  # fmt: skip
    path = ROOT / "validation" / "synthetic_crowds.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(path)
