"""The synthetic artifact: its files, the checker that shares no code with the package, and what the checker notices."""

import ast
import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mocs import native
from mocs.config import MOCSConfig
from mocs.core import effective, projection, target
from mocs.core.matching import maximum_matching
from mocs.core.profile import Profile
from mocs.evaluation import ap
from mocs.hosts.similarity import BoxSimilarity
from mocs.losses import LevelMemory

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "validation" / "synthetic"


def module(name: str):
    spec = importlib.util.spec_from_file_location(f"synthetic_{name}", FOLDER / f"{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


verify, generate = module("verify"), module("generate")


@cache
def solved() -> list:
    """The scenes with the checker's own solutions, which every test below reuses."""
    return [verify.Scene(raw) for raw in verify.load(FOLDER / "scenes.json")]


def stored(name: str):
    return verify.load(FOLDER / name)


def leaves(node, path=()):
    """Paths and values of everything stored in a JSON tree."""
    if isinstance(node, (dict, list)):
        for key, value in node.items() if isinstance(node, dict) else enumerate(node):
            yield from leaves(value, (*path, key))
    else:
        yield path, node


def replaced(tree, path: tuple, value) -> None:
    for key in path[:-1]:
        tree = tree[key]
    tree[path[-1]] = value


# -- the stored files ----------------------------------------------------------------------------------------------------
def test_the_checker_accepts_the_files():
    """In isolated mode and without site-packages, so nothing but the standard library is in reach."""
    done = subprocess.run([sys.executable, "-I", "-S", str(FOLDER / "verify.py")], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "compared values agree" in done.stdout and "FAILS" not in done.stdout


def test_the_checker_shares_no_code_with_the_package():
    tree = ast.parse((FOLDER / "verify.py").read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert {n.partition(".")[0] for n in names} <= sys.stdlib_module_names


@pytest.mark.parametrize("kernel", ["compiled", "reference"])
def test_the_package_writes_the_same_files(tmp_path, monkeypatch, kernel):
    """The solver may choose other prices for the same proof, and losses may differ in the last digit; the rest is equal."""
    if kernel == "reference":
        monkeypatch.setattr(native, "_library", None)
        monkeypatch.setattr(native, "_tried", True)
    generate.write(tmp_path)
    assert (tmp_path / "scenes.json").read_bytes() == (FOLDER / "scenes.json").read_bytes()
    found, *_ = verify.check(tmp_path)
    assert not found
    for scene in solved():
        new, old = (json.loads((folder / "records" / f"{scene.name}.json").read_text()) for folder in (tmp_path, FOLDER))
        for part in (*new["components"], *old["components"]):
            del part["certificate"]
        assert new == old, scene.name
    differences = verify.same("", verify.load(tmp_path / "together.json"), stored("together.json"), Counter(), verify.single)
    assert not list(differences)


def test_the_pages_state_the_right_counts():
    """Scenes, compared values and planted faults are counted in the documentation."""
    pages = {name: (ROOT / name).read_text() for name in ("README.md", "docs/verification.md", "validation/synthetic/README.md")}
    values = f"{sum(verify.check(FOLDER)[1].values()):,}"
    assert f"compares {values} values" in pages["README.md"]
    words = {17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty"}
    assert f"{words[len(solved())]} stored scenes" in pages["docs/verification.md"]
    for name in ("README.md", "validation/synthetic/README.md"):
        assert re.search(rf"\b{len(solved())} (invented|small) scenes", pages[name]), name
    assert f"{len(FAULTS)} deliberate mistakes" in pages["validation/synthetic/README.md"]
    assert f"{len(FAULTS)} places in the package" in pages["docs/verification.md"]


def test_scenes_leave_no_ties_in_the_scores():
    """Every logit occurs once, so no stored value depends on how a tie is broken."""
    logits = Counter(h["logit"] for scene in solved() for h in scene.raw["hypotheses"].values())
    assert max(logits.values()) == 1


def test_the_records_show_what_the_texts_say():
    """Each scene states in words what happens in it (``shows`` in scenes.json)."""
    record = {scene.name[:2]: stored(f"records/{scene.name}.json") for scene in solved()}
    given = {scene.name[:2]: scene.raw["hypotheses"] for scene in solved()}
    level = lambda n, column: {h: float(row[column]) for h, row in record[n]["level"].items() if row[column]}
    rows = lambda n, column: [row[column] for row in record[n]["thresholds"].values()]
    best_scored = lambda n: max(given[n], key=lambda h: given[n][h]["logit"])

    assert level("01", "projected") == {"a": 0.9} and level("01", "effective") == {"a": 0.9, "b": 0.869}
    assert best_scored("01") == "b"
    assert list(level("02", "projected").values()) == [round(0.1 * n, 1) for n in range(1, 11)]
    assert rows("03", "matching") == [{"p": "B", "q": "A"}] * 3 + [{"p": "A"}] * 7
    assert record["03"]["partner"]["p"] == "A" and record["03"]["support"] == [["p", u, "B"] for u in ("0.50", "0.55", "0.60")]
    assert [m.get("c") for m in rows("04", "matching")[1:3]] == ["C", "B"] and "b" not in rows("04", "matching")[2]
    assert sum(level("04", "assigned").values()) < sum(level("04", "projected").values()) - 0.1
    assert best_scored("05") == "d" and "d" not in level("05", "greedy") and "a" not in level("05", "projected")
    assert level("05", "projected")["d"] > 0 and level("05", "greedy")["a"] > 0
    assert level("06", "projected") == {"s": 0.5, "t": 0.5} and rows("06", "rank") == [2] * 5 + [0] * 5
    assert level("07", "projected")["b"] > level("07", "projected")["b.horse"] > 0
    assert not {"b.horse", "k"} & level("07", "effective").keys()

    step = stored("together.json")["training"][0]  # a box outside the sorting term has the slope of the cross-entropy alone
    lonely = lambda n, h: verify.sigmoid(float(given[n][h]["logit"])) / float(step["normalizer"])
    slope = {**{("07", h): v for h, v in step["gradient"]["07-two-classes"].items()},
             **{("08", h): v for h, v in step["gradient"]["08-false-alarms"].items()}}  # fmt: skip
    horses = [("08", "b"), ("08", "c"), ("07", "b.horse"), ("07", "k"), ("08", "d"), ("08", "e")]
    assert [float(slope[key]) > 1.001 * lonely(*key) for key in horses] == [True] * 4 + [False] * 2

    assert not level("09", "effective") and set(rows("09", "rank")) == {0}
    assert all(float(v) > lonely("09", h) for h, v in step["gradient"]["09-no-objects"].items())
    assert list(record["10"]["left_out"]) == ["c"] and level("10", "projected") == {"a": 1.0, "d": 0.8}
    assert all("B" in free for free in rows("10", "free"))
    assert best_scored("12") == "c" and level("12", "projected") == {"a": 0.9, "b": 0.6}
    assert record["12"]["components"][0]["valid_targets"] == 1 and record["12"]["components"][0]["closed_by"] == "forced"
    assert record["13"]["second_boxes"]["destination"] == {"0": "B", "1": "C"} and "f2" not in level("13", "effective")
    assert all("E" in free for free in rows("13", "free"))
    alone = record["14"]["second_boxes"]["thresholds"].values()
    assert all(row["matching"]["p"] == "B" for row in alone) and ["B" in row["free"] for row in alone] == [True] * 3 + [False] * 7
    assert record["14"]["second_boxes"]["destination"]["0"] == "B"
    assert [(len(c["hypotheses"]), c["valid_targets"]) for c in record["15"]["components"]] == [(9, 14)]
    assert level("15", "greedy") != level("15", "projected")
    assert [len(c["hypotheses"]) for c in record["16"]["components"]] == [10]
    assert sum(h.endswith((".person", ".horse")) for h in given["17"]) == 3 and max(rows("17", "competition")) > 0


def test_the_program_of_scene_11_is_fractional():
    """The linear program of the paper, written out and solved directly: 0.035 nats above every valid target."""
    from scipy.optimize import linprog

    scene = next(s for s in solved() if s.name == "11-branching")
    held = [(i, j) for i, row in enumerate(scene.depth) for j in range(max(row))]
    pairs = [(i, g, j) for i, row in enumerate(scene.depth) for g, d in enumerate(row) for j in range(d)]
    column = {key: n for n, key in enumerate([*held, *pairs])}

    def line(**terms) -> np.ndarray:
        out = np.zeros(len(column))
        for sign, keys in terms.items():
            out[[column[k] for k in keys]] = 1 if sign == "plus" else -1
        return out

    equal = [(line(plus=[(i, j)], minus=[p for p in pairs if (p[0], p[2]) == (i, j)]), 0) for i, j in held]
    equal += [(line(plus=[key for key in held if key[1] == j]), scene.family.total[j]) for j in range(10)]
    upper = [(line(plus=[p for p in pairs if p[1:] == (g, j)]), 1) for g in range(scene.m) for j in range(10)]
    upper += [(line(plus=[(i, j)], minus=[(i, j - 1)]), 0) for i, j in held if j]
    gain = np.zeros(len(column))
    gain[: len(held)] = [float(scene.z[i]) / 10 for i, _ in held]
    (a, b), (c, d) = (map(np.array, zip(*rows)) for rows in (equal, upper))
    solution = linprog(-gain, A_eq=a, b_eq=b, A_ub=c, b_ub=d, bounds=(0, 1))
    assert -solution.fun - float(scene.valid[0][1]) == pytest.approx(0.035, abs=1e-9)
    part = stored("records/11-branching.json")["components"][0]
    assert part["closed_by"] == "branched" and len(part["certificate"]) == 2


@pytest.mark.parametrize("ranking", ["scores", "levels"])
def test_the_official_evaluator_gives_the_stored_average_precision(ranking):
    """A third opinion on the official matcher: the COCO tool computes its own overlaps from the boxes."""
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    class Judge(COCOeval):
        def computeIoU(self, image, category):
            scene = solved()[image]
            if "similarity" not in scene.raw:
                return super().computeIoU(image, category)
            given = scene.raw["similarity"]  # one scene is a table and has no boxes
            ranked = sorted(self._dts[image, category], key=lambda d: -d["score"])
            return np.array([[float(given[d["name"]].get(o["name"], 0)) for o in self._gts[image, category]] for d in ranked])

    def entry(x: int, name: str, item: dict) -> dict:
        x0, y0, x1, y1 = item.get("box", (0, 0, 1, 1))
        size = {"bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0)}
        return {"image_id": x, "category_id": verify.CLASSES.index(item["class"]), "name": name, **size}

    objects, found = [], []
    for x, scene in enumerate(solved()):
        level = {h: row["projected"] for h, row in stored(f"records/{scene.name}.json")["level"].items()}
        objects += [{**entry(x, g, o), "iscrowd": 0} for g, o in scene.raw["objects"].items()]
        for h, row in zip(scene.names, scene.rows):
            found.append({**entry(x, h, row), "score": float(row["logit"] if ranking == "scores" else level[h])})
    truth = COCO()
    truth.dataset = {
        "images": [{"id": x} for x in range(len(solved()))], "categories": [{"id": 0}, {"id": 1}],
        "annotations": [{**o, "id": n} for n, o in enumerate(objects, start=1)],
    }  # fmt: skip
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        judge = Judge(truth, truth.loadRes(found), "bbox")
        judge.evaluate(), judge.accumulate()
    own = 100 * judge.eval["precision"][:, :, :, 0, -1].mean(axis=(1, 2))
    table = stored("together.json")["evaluation"]["average_precision"][f"{ranking}, official, 100 per image"]
    assert own == pytest.approx([float(v) for v in table["by_threshold"].values()], abs=1e-7)


def test_hashes_cover_every_file(tmp_path):
    for name in ("scenes.json", "together.json", "SHA256SUMS", *(f"records/{s.name}.json" for s in solved())):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((FOLDER / name).read_bytes())
    assert not list(verify.check_hashes(tmp_path))
    record = tmp_path / "records" / "03-two-people.json"
    record.write_text(record.read_text().replace("0.606557", "0.606558"))
    assert "differs from its hash" in next(verify.check_hashes(tmp_path))
    record.unlink()
    assert "03-two-people" in next(verify.check_hashes(tmp_path))


# -- changed values ------------------------------------------------------------------------------------------------------
def other(value, scene):
    """A wrong value of the same kind."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, Fraction):
        return value + Fraction(1, 1000)
    if isinstance(value, int):
        return value + 1
    for known in (verify.STEPS, scene.objects, scene.names):
        if value in known and len(known) > 1:
            return known[known.index(value) - 1]
    return value + "?"


def test_every_stored_value_is_compared():
    """Each value of each record is changed in turn, and the checker must object every time. Prices are tested below."""
    changed = 0
    for scene in solved():
        record = stored(f"records/{scene.name}.json")
        assert not list(verify.problems(scene, record, Counter()))
        for path, value in list(leaves(record)):
            if "dual" in path:
                continue
            replaced(record, path, other(value, scene))
            assert next(verify.problems(scene, record, Counter()), None), (scene.name, path)
            replaced(record, path, value)
            changed += 1
    assert changed > 4000


def test_every_pooled_value_is_compared():
    pooled, names = stored("together.json"), [s.name for s in solved()]
    records = {name: stored(f"records/{name}.json") for name in names}
    own = verify.together(solved(), records, [step["scenes"] for step in pooled["training"]])
    assert not list(verify.pooled_problems(pooled, own, names, Counter()))
    for path, value in list(leaves(pooled)):
        wrong = value + "?" if isinstance(value, str) else value * Fraction(1001, 1000) + Fraction(1, 10**5)
        replaced(pooled, path, wrong)
        assert next(verify.pooled_problems(pooled, own, names, Counter()), None), path
        replaced(pooled, path, value)


def test_a_wrong_price_cannot_fake_a_proof():
    """Any prices bound the objective, so a changed one loosens the bound or is refused, but never drops below the optimum."""
    loosened = 0
    for scene in solved():
        parts = {tuple(scene.names[i] for i in verify.bits(hyps)): n for n, (hyps, _) in enumerate(scene.family.components)}
        for part in stored(f"records/{scene.name}.json")["components"]:
            n = parts[tuple(part["hypotheses"])]
            best, tree = scene.valid[n][1], part["certificate"]
            assert verify.certified_bound(scene, *scene.family.components[n], tree) == best
            for path, value in list(leaves(tree)):
                if "dual" not in path:
                    continue
                for wrong in (value + 5 * 10**8, value - 5 * 10**8, -value):
                    replaced(tree, path, wrong)
                    try:
                        bound = verify.certified_bound(scene, *scene.family.components[n], tree)
                    except ValueError:
                        bound = None
                    assert bound is None or bound >= best, (scene.name, path)
                    loosened += bound is None or bound > best
                replaced(tree, path, value)
    assert loosened > 500


def test_an_incomplete_search_is_no_proof():
    scene = next(s for s in solved() if s.name == "11-branching")
    record = stored(f"records/{scene.name}.json")
    leaves_of = record["components"][0]["certificate"]
    assert len(leaves_of) == 2
    del leaves_of[0]
    assert any("do not cover all cases" in p for p in verify.problems(scene, record, Counter()))


def test_a_changed_input_contradicts_its_record():
    """Logits, the corners of boxes that overlap something, and the entries of a similarity table."""
    pooled, names = stored("together.json"), [s.name for s in solved()]
    split = [step["scenes"] for step in pooled["training"]]
    records = {name: stored(f"records/{name}.json") for name in names}
    for n, scene in enumerate(solved()):
        overlap = scene.ladder(scene.all)[0]
        touched = {h for h, row in zip(scene.all, overlap) if any(row)}
        for path, value in list(leaves(scene.raw)):
            corner = path[0] == "hypotheses" and path[2] == "box" and path[1] in touched
            if not (path[-1] == "logit" or corner or path[0] == "similarity"):
                continue
            replaced(scene.raw, path, value + (1 if corner else Fraction(1, 100)))
            trial = verify.Scene(scene.raw)
            noticed = next(verify.problems(trial, records[scene.name], Counter()), None)
            if noticed is None:
                scenes = [*solved()[:n], trial, *solved()[n + 1 :]]
                noticed = next(verify.pooled_problems(pooled, verify.together(scenes, records, split), names, Counter()), None)
            replaced(scene.raw, path, value)
            assert noticed, (scene.name, path)


# -- faults in the package -----------------------------------------------------------------------------------------------
def setting(**changes):
    """The recipe of the generator with another value."""
    return lambda patch: patch.setattr(generate, "MOCSConfig", lambda **given: MOCSConfig(**{**given, **changes}))


def swap(where, name: str, value):
    return lambda patch: patch.setattr(where, name, value)


ORIGINAL = {name: getattr(generate, name) for name in ("matching_target", "assign", "hits", "convention", "evaluate")}


def unconnected(graph, depth, order=None):
    """A maximum matching of its own at every threshold."""
    return [maximum_matching(graph, j, np.flatnonzero(depth >= j)[::-1]) for j in range(1, graph.k + 1)]


def in_single_precision(self, b, a):
    """Box overlaps the way 32-bit arithmetic rounds them."""
    boxes, objects = self.boxes[b, a][:, None].float(), self.objects[b].float()
    corner = (torch.minimum(boxes[..., 2:], objects[..., 2:]) - torch.maximum(boxes[..., :2], objects[..., :2])).clamp(min=0)
    area = lambda t: (t[..., 2:] - t[..., :2]).prod(-1)
    return corner.prod(-1) / (area(boxes) + area(objects) - corner.prod(-1) + 1e-9)


def smallest_level(hypothesis, level, logit, cls):
    """Exception 2 the wrong way round: a box keeps the class with the smallest level."""
    positive = np.flatnonzero(level > 0)
    order = positive[np.lexsort((level[positive], hypothesis[positive]))]
    return np.sort(order[1:][hypothesis[order][1:] == hypothesis[order][:-1]])


def one_too_many(graph, order):
    """A presolve that keeps the best scored hypotheses only, whatever they reach."""
    return np.sort(np.asarray(order)[: max(1, graph.n_hypotheses - 1)])


FAULTS = {
    # the target
    "greedy target in place of the projection": swap(
        generate, "matching_target", lambda g, p, z, options: ORIGINAL["matching_target"](g, p, z, generator="greedy")
    ),
    "greedy target in the batched builder": setting(target="greedy"),
    "assignment target in the batched builder": setting(target="asharp"),
    "solver without its rounding step": swap(projection, "_primal", lambda program, profile, x, logits: []),
    "solver that is out of time at once": setting(time_cap=0.0),
    "presolve that drops one box too many": swap(projection, "exchange_presolve", one_too_many),
    "matchings that do not hang together": lambda patch: [
        patch.setattr(where, "coherent_matchings", unconnected) for where in (generate, target)
    ],
    "oracle that starts with the lowest score": swap(generate, "convention", lambda z: ORIGINAL["convention"](-z)),
    "assignment that prefers low scores": swap(generate, "assign", lambda g, p, z, rule: ORIGINAL["assign"](g, p, -z, rule)),
    # feasibility and the list
    "pair on a threshold left out": swap(
        Profile, "depth", lambda self, s: np.searchsorted(self.u, s.astype(float)).astype(np.int16)
    ),
    "overlaps in single precision": swap(BoxSimilarity, "matrix", in_single_precision),
    "no union with the host's positives": setting(union=False),
    "probability floor of 0.01": setting(floor=0.01),
    "list of three boxes per image": setting(cap=3),
    # the exceptions
    "exception 1 left out": setting(strict=True),
    "exception 2 keeps the smaller level": swap(effective, "resolve_classes", smallest_level),
    # second boxes
    "second boxes sent to the nearest object": setting(second="nearest"),
    "second boxes sent by one fixed matching": setting(second="unassigned"),
    "gate of 0.5 for second boxes": setting(gate=0.5),
    # losses
    "no memory in the sorting term": swap(generate, "LevelMemory", lambda size: LevelMemory(0)),
    "three background boxes per positive": setting(background_ratio=3),
    "five background boxes per positive": setting(background_ratio=5),
    "wider step in the sorting term": setting(sort_width=0.6),
    "no sorting term": swap(generate, "pooled_level_sorting", lambda z, *_: z.sum() * 0.0),
    "hinge without its margin": setting(hinge_margin=0.0),
    # evaluation
    "official matcher in place of the maximum matching": swap(
        generate, "hits", lambda ladder, order, exact: ORIGINAL["hits"](ladder, order, False)
    ),
    "average precision on eleven recall points": swap(ap, "RECALL_POINTS", np.linspace(0, 1, 11)),
    "budget of two boxes ignored": swap(
        generate, "evaluate", lambda images, p, budget, exact: ORIGINAL["evaluate"](images, p, 100, exact)
    ),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_in_the_package_is_noticed(tmp_path, monkeypatch, fault):
    """The generator runs with one deliberate mistake; the checker, which knows nothing of it, must find the result wrong."""
    FAULTS[fault](monkeypatch)
    generate.write(tmp_path)
    found, *_ = verify.check(tmp_path)
    assert found, fault
