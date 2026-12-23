"""Write the synthetic artifact: invented scenes, and what the package computes on them.

    python validation/synthetic/generate.py                 rewrite the files of this folder
    python validation/synthetic/generate.py --output DIR    write them to another folder

Boxes have whole-pixel corners and logits have one or two decimals, so every overlap and every objective value is a
rational number that a reader can recompute by hand. ``verify.py`` checks the files without using this package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mocs.config import MOCSConfig  # noqa: E402
from mocs.core.assignment import assign  # noqa: E402
from mocs.core.chains import coherent_matchings, enumerate_chains  # noqa: E402
from mocs.core.effective import admit  # noqa: E402
from mocs.core.graph import LadderGraph  # noqa: E402
from mocs.core.oracle import convention, run_oracle  # noqa: E402
from mocs.core.profile import Profile  # noqa: E402
from mocs.core.projection import SolverOptions, project_component  # noqa: E402
from mocs.core.second import reference_chain  # noqa: E402
from mocs.core.target import matching_target  # noqa: E402
from mocs.diagnostics.accounting import account  # noqa: E402
from mocs.diagnostics.census import exact_iou  # noqa: E402
from mocs.diagnostics.deficit import admission_split, candidate_deficit, rank_and_reach  # noqa: E402
from mocs.diagnostics.wedge import wedge_share  # noqa: E402
from mocs.evaluation.ap import ImageResult, evaluate, hits  # noqa: E402
from mocs.hosts.builder import HostAssignment, Objects, TargetBuilder  # noqa: E402
from mocs.hosts.similarity import BoxSimilarity  # noqa: E402
from mocs.losses import LevelMemory, level_cross_entropy, pooled_level_sorting, support_hinge  # noqa: E402
from mocs.scenes import iou_matrix  # noqa: E402

AP = Profile.ap()
STEPS = [f"{float(u):.2f}" for u in AP.thresholds]
EXACT = SolverOptions(time_cap=float("inf"))
CLASSES = ("person", "horse")


# -- scenes --------------------------------------------------------------------------------------------------------------
def scene(name: str, shows: str, objects: dict, hypotheses: list, similarity: dict | None = None) -> dict:
    """One scene. Objects are ``box`` or ``(class, box)``; a hypothesis is ``(name, anchor, box, logit, options)``."""
    out = {"scene": name, "shows": shows, "objects": {}, "hypotheses": {}}
    for g, value in objects.items():
        kind, box = value if isinstance(value, tuple) else ("person", value)
        out["objects"][g] = {"class": kind, "box": box}
    for h, anchor, box, logit, *options in hypotheses:
        extra = options[0] if options else {}
        out["hypotheses"][h] = {
            "anchor": anchor, "hypothesis": extra.get("hypothesis", 1), "class": extra.get("class", "person"), "box": box,
            "logit": logit, "host": extra.get("host"),
        }  # fmt: skip
    if similarity is not None:  # given as a table, the way keypoint similarities arrive
        out["similarity"] = similarity
        for part in (out["objects"], out["hypotheses"]):
            for item in part.values():
                del item["box"]
    return out


def host(g: str, target: float) -> dict:
    """The host's own assignment makes the pair positive for object ``g`` with a quality target."""
    return {"host": {"object": g, "target": target}}


def span(x0: int, x1: int, y0: int = 100, y1: int = 300) -> list[int]:
    return [x0, y0, x1, y1]


def written_scenes() -> list[dict]:
    """Fourteen scenes, each made for one behaviour."""
    second, horse = {"hypothesis": 2}, {"class": "horse"}
    letters = "ABCDEFGHIJ"
    logits = (0.31, -0.62, 1.13, 0.05, -1.44, 0.77, -0.27, 1.64, -0.95, 0.48)
    return [
        scene(
            "01-one-object",
            "Duplicates of one object. The best placed box carries the level, not the best scored one. The host's positive is "
            "another box and keeps the host's target (exception 1).",
            {"A": span(200, 300)},
            [("a", 0, span(204, 304), 0.21), ("b", 1, span(193, 293), 1.51, host("A", 0.869)),
             ("c", 2, span(225, 325), -0.81), ("d", 3, [500, 120, 560, 280], -1.21)],
        ),
        scene(
            "02-on-the-thresholds",
            "Ten objects whose boxes overlap them by exactly 0.50, 0.55, ..., 0.95. A pair on a threshold is feasible there.",
            {g: [60 * n + 20, 100, 60 * n + 60, 180] for n, g in enumerate(letters)},
            [(g.lower(), n, [60 * n + 20, 100, 60 * n + 40 + 2 * n, 180], logits[n], host(g, round(0.5 + 0.05 * n, 2)))
             for n, g in enumerate(letters)],
        ),
        scene(
            "03-two-people",
            "Two overlapping persons and two boxes. Up to 0.60 box p has to take B so that q can have A; above, p holds A. "
            "The two objects of p become one regression partner and three support pairs.",
            {"A": span(160, 260), "B": span(186, 286)},
            [("p", 0, span(164, 260), 2.21, host("A", 0.96)), ("q", 1, span(151, 231), 0.11)],
        ),
        scene(
            "04-three-in-a-row",
            "Three overlapping persons. When b enters at 0.55, c moves from B to C. No assignment of one object per box "
            "reaches the same level mass.",
            {"A": span(150, 250), "B": span(180, 280), "C": span(212, 312)},
            [("a", 0, span(147, 247), 0.86, host("A", 0.942)), ("b", 1, span(168, 268), 1.39),
             ("c", 2, span(186, 286), 0.41, host("B", 0.887)), ("d", 3, span(155, 255), 2.25),
             ("e", 4, span(340, 390), -0.84)],
        ),
        scene(
            "05-confident-miss",
            "The oracle in the order of the scores leaves the most confident box d without a level. The valid target nearest "
            "the predictions gives d a level and takes it from a.",
            {"A": span(150, 250), "B": span(183, 283)},
            [("a", 0, span(145, 245), 0.42, host("A", 0.905)), ("b", 1, span(155, 255), 0.19, host("B", 0.563)),
             ("d", 2, span(130, 230), 4.61)],
        ),
        scene(
            "06-identical-boxes",
            "Three identical boxes between two persons. Two of them are true positives at every threshold up to 0.70, so two "
            "carry a level; the third adds nothing.",
            {"A": span(150, 250), "B": span(180, 280)},
            [("s", 0, span(165, 265), 1.17, host("A", 0.739)), ("t", 1, span(165, 265), 0.72), ("u", 2, span(165, 265), -0.33)],
        ),
        scene(
            "07-two-classes",
            "The box of anchor 2 executes as a person and as a horse. It keeps the larger level (exception 2); k, which lost "
            "the horse to it, does not get the level back.",
            {"A": span(150, 250), "B": span(183, 283), "H": ("horse", [140, 130, 262, 300])},
            [("d", 0, span(130, 230), 4.55), ("a", 1, span(145, 245), 0.43, host("A", 0.905)),
             ("b", 2, span(155, 255), 0.22, host("B", 0.563)), ("b.horse", 2, span(155, 255), -0.22, horse),
             ("k", 3, [170, 130, 290, 300], -0.43, horse)],
        ),
        scene(
            "08-false-alarms",
            "One horse and four false alarms. The sorting term takes four background boxes per positive, the highest scored ones "
            "of the category in the whole batch: b and c, and both horse boxes of scene 07. It leaves d and e out.",
            {"A": ("horse", [100, 130, 230, 280])},
            [("a", 0, [108, 128, 238, 282], 1.06, {**horse, **host("A", 0.864)}), ("b", 1, [160, 130, 290, 280], 1.87, horse),
             ("c", 2, [330, 120, 450, 270], 0.64, horse), ("d", 3, [470, 140, 600, 280], -0.71, horse),
             ("e", 4, [500, 60, 620, 190], -1.15, horse)],
        ),
        scene(
            "09-no-objects",
            "An image without objects. No box has a level, both count as errors in the evaluation, and the pooled sorting term "
            "ranks the levels of the other images above them.",
            {},
            [("a", 0, span(140, 240), 0.35), ("b", 1, span(380, 470), -0.58)],
        ),
        scene(
            "10-below-the-floor",
            "Boxes a and c score below 0.001. Box a is a positive of the host, so the union admits it and it gets the level. "
            "Box c is not and stays out, which leaves B unreached. Box d scores 0.003 and is listed.",
            {"A": span(100, 200), "B": span(400, 500), "C": span(540, 630)},
            [("a", 0, span(102, 202), -7.92, host("A", 0.961)), ("b", 1, span(122, 222), 0.56), ("c", 2, span(404, 504), -7.21),
             ("d", 3, span(546, 636), -5.84)],
        ),
        scene(
            "11-branching",
            "Overlaps given as a table, like keypoint similarities. The linear program of this component has a fractional "
            "optimum 0.035 nats above the best valid target, so the solver branches and the proof has two leaves.",
            dict.fromkeys("ABCD", None),
            [("a", 0, None, 0.7), ("b", 1, None, 0.5, host("D", 0.87)), ("c", 2, None, -0.5, host("B", 0.92)),
             ("d", 3, None, -0.9), ("e", 4, None, 0.6, host("C", 0.77)), ("f", 5, None, 1.4)],
            {"a": {"B": 0.67, "C": 0.78}, "b": {"D": 0.87}, "c": {"B": 0.92, "D": 0.72},
             "d": {"A": 0.73, "B": 0.89, "C": 0.76, "D": 0.86}, "e": {"B": 0.52, "C": 0.77},
             "f": {"B": 0.62, "C": 0.71, "D": 0.79}},
        ),
        scene(
            "12-one-valid-target",
            "Box c scores highest, and b with c is the best pair of boxes up to 0.75. Above, only a is feasible, so a valid "
            "target holds a at every threshold, and a leaves no object for c: there is one valid target.",
            {"A": span(150, 250), "B": span(185, 285)},
            [("a", 0, span(146, 246), 0.29), ("b", 1, span(172, 272), -0.17), ("c", 2, span(138, 238), 1.97, host("A", 0.786))],
        ),
        scene(
            "13-second-boxes",
            "Second hypotheses. The primaries d and c compete for three persons, so d2 is sent to B and c2 to C. The gate of f "
            "holds only its own object, so f2 has no destination and level 0. Nobody reaches E.",
            {"A": span(100, 200), "B": span(130, 230), "C": span(162, 262), "D": span(400, 500), "E": span(540, 620)},
            [("d", 0, span(105, 205), 2.31, host("A", 0.905)), ("c", 1, span(136, 236), 0.93, host("B", 0.887)),
             ("f", 2, span(403, 503), 1.92, host("D", 0.942)), ("d2", 0, span(124, 224), 0.36, second),
             ("c2", 1, span(157, 257), -0.36, second), ("f2", 2, span(408, 508), -1.12, second)],
        ),
        scene(
            "14-free-though-matched",
            "Primary p holds B at every threshold, so a rule that reads one matching would call B taken. Up to 0.60 p could take "
            "C instead, which makes B a free object, and q2 is sent there.",
            {"A": span(100, 200), "B": span(140, 240), "C": span(165, 265)},
            [("q", 0, span(104, 204), 1.78, host("A", 0.923)), ("p", 1, span(141, 241), 2.04, host("B", 0.98)),
             ("q2", 0, span(150, 250), 0.15, second)],
        ),
    ]  # fmt: skip


def drawn_scene(name: str, shows: str, seed: int, kinds: str, anchors: int, taken: set, both=(), seconds=()) -> dict:
    """A row of persons and horses with jittered boxes. ``kinds`` has one letter per object, ``both`` lists anchors that
    predict two classes, and ``seconds`` anchors with a second box. No logit of ``taken`` is drawn again."""
    draw = random.Random(seed).random
    between = lambda low, high: low + (high - low) * draw()  # noqa: E731
    objects, x = {}, 40.0
    for n, kind in enumerate(kinds):
        wide, high = (between(80, 110), between(170, 220)) if kind == "p" else (between(120, 160), between(120, 160))
        y = between(90, 120) + (0 if kind == "p" else 50)
        objects["ABCDEFGH"[n]] = (CLASSES[kind == "h"], [round(v) for v in (x, y, x + wide, y + high)])
        x += between(0.18, 0.42) * wide
    corners = [box for _, box in objects.values()]

    def near(strength: float) -> list[int]:
        """A box on one object, or between two neighbours, with jittered edges."""
        g = int(draw() * len(corners))
        other = corners[min(g + 1, len(corners) - 1)] if draw() < 0.45 else corners[g]
        return [round((a + b) / 2 + between(-strength, strength)) for a, b in zip(corners[g], other)]

    rows = []

    def logit(low: float, high: float) -> float:
        while (value := round(between(low, high), 2)) in taken:
            pass
        taken.add(value)
        return value

    boxes = [near(11) for _ in range(anchors)]
    for i, box in enumerate(boxes):
        nearest = max(objects, key=lambda g: exact_iou(box, objects[g][1]))
        first = objects[nearest][0]
        rows.append([f"{'abcdefghijk'[i]}", i, box, logit(-1.6, 2.6), {"class": first}])
        if i in both:
            other = CLASSES[first == "person"]
            rows.append([f"{'abcdefghijk'[i]}.{other}", i, box, logit(-1.9, 1.2), {"class": other}])
    # the host gives every object its best aligned anchor; an anchor wanted twice goes to the object it overlaps more
    wanted: dict[int, tuple[Fraction, str, int]] = {}
    for g, (kind, box) in objects.items():
        ranked = [(exact_iou(r[2], box), r[3], n) for n, r in enumerate(rows) if r[4]["class"] == kind]
        overlap, _, n = max(ranked, key=lambda t: float(t[0]) ** 6 / (1 + np.exp(-t[1])) ** 0.5)
        if overlap > Fraction(1, 4) and overlap > wanted.get(rows[n][1], (0,))[0]:
            wanted[rows[n][1]] = (overlap, g, n)
    for overlap, g, n in wanted.values():
        rows[n][4] |= host(g, round(float(overlap), 3))
    for i in seconds:
        for n, r in enumerate([r for r in rows if r[1] == i]):
            box = near(14) if n == 0 else box
            rows.append([f"{r[0].partition('.')[0]}2{'.' * (n > 0)}{r[0].partition('.')[2]}", i, box, logit(-2.2, 1.4),
                         {"hypothesis": 2, "class": r[4]["class"]}])  # fmt: skip
    return scene(name, shows, objects, rows)


def all_scenes() -> list[dict]:
    """The written scenes and three drawn ones. Every logit occurs once, so no ranking depends on a tie.

    The seeds were picked among 1200 for crowds that ask much of the method: many valid targets, a greedy target that is not
    the nearest one, support pairs, competition for boxes.
    """
    written = written_scenes()
    taken = {h["logit"] for raw in written for h in raw["hypotheses"].values()}
    return [
        *written,
        drawn_scene(
            "15-crowd",
            "Five persons and nine boxes, drawn at random. They form one component with fourteen valid targets, and the greedy "
            "one is not the nearest.",
            964, "ppppp", 9, taken,
        ),
        drawn_scene(
            "16-crowd-with-second-boxes",
            "Five persons and five anchors with two boxes each, drawn at random. All ten boxes are labelled together.",
            550, "ppppp", 5, taken, seconds=(0, 1, 2, 3, 4),
        ),
        drawn_scene(
            "17-crowd-of-two-classes",
            "Three persons and two horses, drawn at random. Two anchors predict both classes, one of them also with its second "
            "box, and there are too few boxes for the objects they reach.",
            130, "phpph", 5, taken, both=(1, 3), seconds=(0, 1, 4),
        ),
    ]  # fmt: skip


# -- one scene -----------------------------------------------------------------------------------------------------------
class Row(dict):
    """A table row, written on one line."""


def by_step(**columns: list) -> dict[str, Row]:
    """A table with one row per threshold, keyed ``"0.50"`` to ``"0.95"``."""
    return {u: Row(zip(columns, row)) for u, row in zip(STEPS, zip(*columns.values()))}


def matchings(family: list, names: list[str], objects: list[str]) -> list[dict]:
    return [{names[i]: objects[g] for i, g in m.pairs()} for m in family]


def inside(rows: np.ndarray, objects: list[str]) -> list[list[str]]:
    return [[g for g, member in zip(objects, row) if member] for row in rows]


class Listed:
    """The admitted hypotheses of a scene as arrays: probability of at least 0.001, or a positive of the host."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.objects = list(raw["objects"])
        self.object_cls = np.array([CLASSES.index(o["class"]) for o in raw["objects"].values()])
        given = list(raw["hypotheses"].values())
        everyone = list(raw["hypotheses"])
        chosen = admit(np.array([v["logit"] for v in given]), np.array([v["host"] is not None for v in given]))
        self.names = [everyone[i] for i in chosen]
        self.left_out = [h for h in everyone if h not in self.names]
        rows = [given[i] for i in chosen]
        self.cls = np.array([CLASSES.index(r["class"]) for r in rows])
        self.logit = np.array([r["logit"] for r in rows])
        self.slot = np.array([r["hypothesis"] - 1 for r in rows])
        self.similarity = similarity(raw, self.names)
        self.graph = LadderGraph.from_similarity(self.similarity, AP, self.cls, self.object_cls)
        self.order = convention(self.logit)
        self.image = ImageResult(1 / (1 + np.exp(-self.logit)), self.cls, self.similarity.astype(float), self.object_cls)

    def levels(self, depth: np.ndarray) -> list[float]:
        return [round(float(v), 6) for v in AP.level_of(depth)]

    def ladder(self, names: list[str]) -> dict[str, Row]:
        """Overlap with every object, and the number of thresholds it reaches where the class fits."""
        overlap = similarity(self.raw, names)
        kinds = np.array([CLASSES.index(self.raw["hypotheses"][h]["class"]) for h in names], dtype=np.int64)
        depth = LadderGraph.from_similarity(overlap, AP, kinds, self.object_cls).depth
        return {
            h: Row(
                overlap={g: round(float(s), 6) for g, s in zip(self.objects, overlap[i]) if s},
                depth={g: int(d) for g, d in zip(self.objects, depth[i]) if d},
            )
            for i, h in enumerate(names)
        }

    def filtered(self) -> list[int]:
        """Per threshold, objects that only boxes left out of the list would reach."""
        names = [*self.names, *self.left_out]
        kinds = np.array([CLASSES.index(self.raw["hypotheses"][h]["class"]) for h in names])
        decoded = LadderGraph.from_similarity(similarity(self.raw, names), AP, kinds, self.object_cls)
        return [admission_split(decoded, np.arange(len(self.names)), j)[0] for j in range(1, AP.k + 1)]


def similarity(raw: dict, names: list[str]) -> np.ndarray:
    """Exact overlaps: the IoU of whole-pixel boxes, or the table of the scene."""
    if "similarity" in raw:
        table = [[Fraction(str(raw["similarity"].get(h, {}).get(g, 0))) for g in raw["objects"]] for h in names]
    else:
        table = [[exact_iou(raw["hypotheses"][h]["box"], o["box"]) for o in raw["objects"].values()] for h in names]
    return np.array(table, dtype=object).reshape(len(names), len(raw["objects"]))


def certificate(part: LadderGraph, solved, names: list[str], objects: list[str]) -> list[dict]:
    """The leaves of the search with their nonzero dual values, in units of 1e-10 nats and grouped by constraint."""
    depth, k = part.depth, part.k
    reach = depth.max(axis=1)
    rows = {
        "member": [(names[i], STEPS[j]) for i in range(len(names)) for j in range(reach[i])],
        "rank": [("", STEPS[j]) for j in range(k) if (depth > j).any()],
        "object": [(objects[g], STEPS[j]) for j in range(k) for g in range(len(objects)) if (depth[:, g] > j).any()],
        "nested": [(names[i], STEPS[j]) for i in range(len(names)) for j in range(reach[i] - 1)],
    }
    out = []
    for leaf in solved.certificate.leaves:
        values, dual = iter(leaf.dual), {}
        for title, keys in rows.items():
            dual[title] = {}
            for (owner, u), value in zip(keys, values):
                if value:
                    dual[title].setdefault(owner, Row())[u] = value
        dual["rank"] = dual["rank"].get("", Row())
        fixed = [[names[i], STEPS[j - 1], bool(v)] for i, j, v in leaf.path]
        out.append({"fixed": fixed, "proves": leaf.kind, "dual": dual})
    return out


def record(listed: Listed, trained: dict) -> dict:
    """Everything the package computes on one scene; ``trained`` holds what the batched target builder returned."""
    names, objects, graph, z = listed.names, listed.objects, listed.graph, listed.logit
    target = matching_target(graph, AP, z, options=EXACT)
    greedy = run_oracle(graph, AP, listed.order)
    chosen = {name: assign(graph, AP, z, rule) for name, rule in (("assigned", "astar"), ("assigned_nearest", "asharp"))}
    levels = {"released": trained["released"]}
    for name, pairs in chosen.items():
        depth = np.zeros(len(names), dtype=np.int64)
        for i, g in pairs:
            depth[i] = graph.depth[i, g]
        levels[name] = listed.levels(depth)
    levels |= {"greedy": listed.levels(greedy.depth), "projected": listed.levels(target.depth)}
    levels |= {name: trained[name] for name in ("effective", "strict")}

    components = []
    for hyps, objs in graph.components():
        part, own, reached = graph.subgraph(hyps, objs), [names[i] for i in hyps], [objects[g] for g in objs]
        solved = project_component(part, AP, z[hyps], options=SolverOptions(time_cap=float("inf"), keep_certificate=True))
        components.append({
            "hypotheses": own, "objects": reached, "valid_targets": sum(1 for _ in enumerate_chains(part)),
            "closed_by": solved.how, "gap": solved.gap, "certificate": certificate(part, solved, own, reached),
        })  # fmt: skip

    ladder = listed.image.ladder(AP)
    rank, reached = rank_and_reach(ladder, AP)
    found = [[[names[i] for i in listed.order if row[i]] for row in hits(ladder, listed.order, exact)] for exact in (False, True)]
    primary = np.flatnonzero(listed.slot == 0)
    first, kept = graph.subgraph(primary), [names[i] for i in primary]
    chain = reference_chain(first, AP, z[primary])
    first_family = coherent_matchings(first, chain.depth, chain.order)
    value = lambda depth: float(sum(AP.exact_levels[d] * Fraction(str(v)) for d, v in zip(depth, z)))  # noqa: E731
    return {
        "scene": listed.raw["scene"],
        "ladder": listed.ladder(names),
        "left_out": listed.ladder(listed.left_out),
        "level": {h: Row(zip(levels, row)) for h, row in zip(names, zip(*levels.values()))},
        "partner": {names[i]: objects[g] for i, g in enumerate(target.partner) if g >= 0},
        "support": [[names[i], STEPS[j - 1], objects[g]] for i, j, g in target.support],
        "executed": [names[i] for i in greedy.executed],
        "objective": {"greedy": value(greedy.depth), "projected": value(target.depth)},
        "assignment": {name: {names[i]: objects[g] for i, g in pairs} for name, pairs in chosen.items()},
        "thresholds": by_step(
            rank=greedy.ranks.tolist(), matching=matchings(coherent_matchings(graph, target.depth, listed.order), names, objects),
            free=inside(target.free, objects), unreached=(len(objects) - reached).tolist(), filtered=listed.filtered(),
            competition=(reached - rank).tolist(),
            official=found[0], maximum=found[1],
        ),
        "components": components,
        "training": {"box_loss": trained["box_loss"], "hinge": trained["hinge"]},
        "second_boxes": {
            "destination": trained["destination"],
            "partner": {kept[i]: objects[g] for i, g in enumerate(chain.partner) if g >= 0},
            "thresholds": by_step(matching=matchings(first_family, kept, objects), free=inside(chain.free, objects)),
        },
    }  # fmt: skip


# -- all scenes together --------------------------------------------------------------------------------------------------
class Table:
    """Similarity of a batch read from a table; box scenes are filled in by the package's own kernel."""

    def __init__(self, values: torch.Tensor) -> None:
        self.values = values

    def matrix(self, b, a):
        return self.values[b, a]

    def paired(self, b, a, g):
        return self.values[b, a, g]


def train(batch: list[dict], memory: LevelMemory) -> tuple[dict, dict[str, dict]]:
    """One training iteration on a list of scenes: batched targets, loss terms, and the gradient of the logits."""
    anchors = 1 + max(h["anchor"] for raw in batch for h in raw["hypotheses"].values())
    most, size = max(len(raw["objects"]) for raw in batch), len(batch)
    shape = (size, anchors, len(CLASSES))
    logits = [torch.full(shape, -30.0, dtype=torch.double) for _ in range(2)]
    overlap = [torch.zeros(size, anchors, most, dtype=torch.double) for _ in range(2)]
    label, valid = torch.zeros(size, most, dtype=torch.long), torch.zeros(size, most, dtype=torch.bool)
    positive, partner = torch.zeros(size, anchors, dtype=torch.bool), torch.zeros(size, anchors, dtype=torch.long)
    quality, where = torch.zeros(shape, dtype=torch.double), {}
    for b, raw in enumerate(batch):
        objects = list(raw["objects"])
        label[b, : len(objects)] = torch.tensor([CLASSES.index(o["class"]) for o in raw["objects"].values()])
        valid[b, : len(objects)] = True
        for h, v in raw["hypotheses"].items():
            slot, a, c = v["hypothesis"] - 1, v["anchor"], CLASSES.index(v["class"])
            where[b, a, c, slot] = h
            logits[slot][b, a, c] = v["logit"]
            if "similarity" in raw:
                row = torch.tensor([raw["similarity"].get(h, {}).get(g, 0.0) for g in objects], dtype=torch.double)
            else:
                box, goal = torch.tensor([[v["box"]]]), torch.tensor([o["box"] for o in raw["objects"].values()])
                row = BoxSimilarity(box, goal.reshape(1, -1, 4)).matrix(torch.tensor([0]), torch.tensor([0]))[0]
            overlap[slot][b, a, : len(objects)] = row
            if v["host"]:
                positive[b, a], partner[b, a] = True, objects.index(v["host"]["object"])
                quality[b, a, c] = v["host"]["target"]
    logits = [z.requires_grad_() for z in logits]
    kernels = [Table(s) for s in overlap]
    truth, assigned = Objects(label, valid), HostAssignment(positive, partner, quality)
    settings = MOCSConfig(second="free", time_cap=float("inf"), workers=2)
    built = TargetBuilder(settings)(logits[0], assigned, truth, kernels[0], logits[1], kernels[1])
    strict = TargetBuilder(settings.with_(strict=True))(logits[0], assigned, truth, kernels[0], logits[1], kernels[1])

    normalizer = built.mass.sum().clamp(min=1.0)
    goals = (built.target, built.target2)
    entropy = sum(level_cross_entropy(z, t, normalizer) for z, t in zip(logits, goals))
    b, a, c, slot = built.pairs.unbind(1)
    listed = torch.where(slot == 0, logits[0][b, a, c], logits[1][b, a, c])
    sorting = pooled_level_sorting(listed, built.level, c, memory, settings.sort_width, settings.background_ratio)
    x, i, j, g = built.hinge.unbind(1)
    u, omega = torch.tensor(AP.u), torch.tensor(AP.omega)
    hinge = support_hinge(kernels[0].paired(x, i, g), u[j - 1], omega[j - 1], settings.hinge_margin) / normalizer
    gradient = torch.autograd.grad(entropy + settings.sort_weight * sorting, logits)

    significant = lambda v: float(f"{float(v):.7g}")  # noqa: E731  (the losses run in single precision)
    slopes, trained = {raw["scene"]: {} for raw in batch}, {}
    for x, raw in enumerate(batch):
        objects = list(raw["objects"])
        listed = sorted((tuple(row) for row in built.pairs.tolist() if row[0] == x), key=lambda key: list(where).index(key))
        name = lambda a, g, x=x: where[x, a, int(label[x, g]), 0]  # noqa: E731
        level = lambda result: [significant((result.target, result.target2)[s][x, a, c]) for _, a, c, s in listed]  # noqa: B023, E731
        given = [raw["hypotheses"][where[key]]["host"] for key in listed]
        trained[raw["scene"]] = {
            "released": [float(h["target"]) if h else 0.0 for h in given], "effective": level(built), "strict": level(strict),
            "box_loss": sorted([name(a, g), objects[g], significant(built.target[x, a, label[x, g]])]
                               for b, a, g in built.regress.tolist() if b == x),
            "hinge": [[name(a, g), STEPS[j - 1], objects[g]] for b, a, j, g in built.hinge.tolist() if b == x],
            "destination": {str(a): objects[g] for b, a, g in built.regress2.tolist() if b == x},
        }  # fmt: skip
    for (b, a, c, s), h in where.items():
        slopes[batch[b]["scene"]][h] = significant(gradient[s][b, a, c])
    step = {
        "scenes": [raw["scene"] for raw in batch], "normalizer": significant(normalizer),
        "cross_entropy": significant(entropy.detach()), "level_sorting": significant(sorting.detach()),
        "support_hinge": significant(hinge), "gradient": slopes,
    }  # fmt: skip
    return step, trained


def evaluation(listed: list[Listed]) -> dict:
    """Average precision of the scenes as one split, and the diagnostics of the list."""
    images = [s.image for s in listed]
    levels = [matching_target(s.graph, AP, s.logit, options=EXACT).levels for s in listed]
    ranked = {"scores": images, "levels": [i.with_scores(v) for i, v in zip(images, levels)]}
    table = {}
    for name, split in ranked.items():
        for matcher, exact in (("official", False), ("maximum_matching", True)):
            for budget in (2, 100):
                found = evaluate(split, AP, budget, exact)
                table[f"{name}, {matcher}, {budget} per image"] = {
                    "AP": round(found.ap, 8), "by_threshold": {u: round(float(v), 8) for u, v in zip(STEPS, found.by_threshold)},
                }  # fmt: skip
    books = account(images, AP, 100)
    ladders = [i.ladder(AP) for i in images]
    lost = candidate_deficit(ladders, AP)
    boxed = [s for s in listed if "similarity" not in s.raw]
    boxes = [np.array([s.raw["hypotheses"][h]["box"] for h in s.names], dtype=float) for s in boxed]
    return {
        "average_precision": table,
        "gap_accounting": {"scores": round(books.native, 8), **{k: round(v, 8) for k, v in books.shares.items()},
                           "oracle": round(books.oracle, 8)},
        "candidate_deficit": {"total": round(lost.total, 8), "unreached": round(lost.geometric, 8),
                              "competition": round(lost.competition, 8)},
        "wedge_share": round(wedge_share([iou_matrix(b, b) for b in boxes], [s.cls for s in boxed], AP), 8),
    }  # fmt: skip


# -- files ---------------------------------------------------------------------------------------------------------------
def dump(value, indent: int = 0, width: int = 120) -> str:
    """JSON with short values and table rows on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if isinstance(value, Row) or not isinstance(value, (dict, list)) or not value or len(flat) + indent <= width:
        return flat
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        body = [f"{pad}{json.dumps(k)}: {dump(v, indent + 1, width - len(k) - 4)}" for k, v in value.items()]
        return "{\n" + ",\n".join(body) + "\n" + " " * indent + "}"
    return "[\n" + ",\n".join(pad + dump(v, indent + 1, width) for v in value) + "\n" + " " * indent + "]"


def build() -> dict[str, object]:
    """Every file of the artifact by name."""
    scenes = all_scenes()
    memory, steps, trained = LevelMemory(8), [], {}
    for batch in (scenes[:9], scenes[9:]):
        step, targets = train(batch, memory)
        steps.append(step)
        trained |= targets
    listed = [Listed(raw) for raw in scenes]
    files: dict[str, object] = {"scenes.json": scenes}
    for s in listed:
        files[f"records/{s.raw['scene']}.json"] = record(s, trained[s.raw["scene"]])
    files["together.json"] = {"evaluation": evaluation(listed), "training": steps}
    return files


def write(folder: Path) -> int:
    """Write every file and the list of their hashes; returns the number of files."""
    (folder / "records").mkdir(parents=True, exist_ok=True)
    lines = []
    for name, content in build().items():
        data = (dump(content) + "\n").encode()
        (folder / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--output", type=Path, default=HERE)
    folder = parser.parse_args().output
    print(f"{write(folder)} files in {folder}")


if __name__ == "__main__":
    main()
