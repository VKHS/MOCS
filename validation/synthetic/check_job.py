"""Check the files of a synthetic job without the package that wrote them.

    python validation/synthetic/check_job.py                                    the job of this repository
    python validation/synthetic/check_job.py FOLDER                             a job that ran elsewhere
    python validation/synthetic/check_job.py --recipes control mocs --seeds 0   a job with fewer runs

The job is ``SYNTHETIC=1 bash scripts/run_all.sh``: rendered crowds, a base detector trained from random weights, and every
recipe fine-tuned from it. This program reads the annotation files and the predictions and computes every metric, every
diagnostic and the summary table again. It needs the Python standard library alone and shares no code with ``mocs``; the
matching functions are those of ``verify.py`` beside it.

It does not judge the numbers. They describe a detector of drawings, trained for a few minutes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import sys
import zipfile
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import (  # noqa: E402
    CLASSES,
    Family,
    accounting,
    average_precision,
    bits,
    listing,
    maximum_hits,
    numbered,
    official_hits,
    same,
    subsets,
    wedge_share,
)

RECIPES, SEEDS = ["control", "astar_full", "mocs", "mocs2"], [0, 1]
REFERENCES = ("control", "astar_full", "asharp_full")
U = [(50 + 5 * j) / 100 for j in range(10)]
BUDGET, LISTED, FLOOR = 100, 300, 0.001
UNREADABLE = (OSError, LookupError, ValueError, TypeError, AttributeError, AssertionError, struct.error, zipfile.BadZipFile)
RUN_FILES = ("args.yaml", "mocs.yaml", "mocs_targets.csv", "results.csv", "weights/best.pt", "weights/last.pt",
             "predictions.json", "diagnostics.json", "metrics.json")  # fmt: skip


# -- small tools ---------------------------------------------------------------------------------------------------------
def settings(path: Path, section: str = "") -> dict[str, str]:
    """The ``key: value`` lines of a flat YAML file, or of one section of it."""
    out, inside = {}, not section
    for line in path.read_text().splitlines():
        text = line.split(" #")[0].rstrip()
        if not text or text.startswith("#"):
            continue
        if section and not text.startswith(" "):
            inside = text == f"{section}:"
        elif inside and ":" in text and text.startswith(" ") == bool(section):
            key, _, value = text.strip().partition(":")
            out[key] = value.strip().strip("'\"")
    return out


def alike(a: str, b: str) -> bool:
    """Whether two YAML scalars mean the same."""
    try:
        return float(a) == float(b)
    except ValueError:
        return a.lower() == b.lower()


def corners(box: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return x, y, x + w, y + h


def shared(a, b) -> float:
    """Area that two boxes have in common."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a) -> float:
    return (a[2] - a[0]) * (a[3] - a[1])


def iou(a, b) -> float:
    common = shared(a, b)
    return common / (area(a) + area(b) - common) if common else 0.0


def student(quantile: float, freedom: int) -> float:
    """Quantile of Student's t distribution: bisection on Simpson's rule."""
    scale = math.exp(math.lgamma((freedom + 1) / 2) - math.lgamma(freedom / 2)) / math.sqrt(freedom * math.pi)
    # the substitution t = sqrt(freedom) tan(a) makes the integrand a power of a cosine on a finite interval
    density = lambda a: scale * math.sqrt(freedom) * math.cos(a) ** (freedom - 1)  # noqa: E731

    def below(t: float, steps: int = 2000) -> float:
        end = math.atan(t / math.sqrt(freedom))
        width = end / steps
        inner = sum((4 if n % 2 else 2) * density(n * width) for n in range(1, steps))
        return 0.5 + width / 3 * (density(0) + inner + density(end))

    low, high = 0.0, 1e4
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < quantile else (low, middle)
    return low


# -- the rendered dataset ------------------------------------------------------------------------------------------------
def dataset_problems(folder: Path, tally: Counter) -> Iterator[str]:
    """Images, label files and annotation files of both splits say the same."""
    fingerprints = Counter()
    for split in ("train", "val"):
        truth = json.loads((folder / "annotations" / f"{split}.json").read_text())
        names = [record["file_name"] for record in truth["images"]]
        for kind, suffix in (("images", ".png"), ("labels", ".txt")):
            present = sorted(p.stem for p in (folder / kind / split).glob(f"*{suffix}"))
            if present != sorted(Path(n).stem for n in names):
                yield f"dataset, {split}: {kind} and annotations name different pictures"
                return
        by_image: dict = {record["id"]: [] for record in truth["images"]}
        for a in truth["annotations"]:
            by_image[a["image_id"]].append(a)
        for record in truth["images"]:
            data = (folder / "images" / split / record["file_name"]).read_bytes()
            fingerprints[hashlib.sha256(data).hexdigest()] += 1
            size = record["width"], record["height"]
            yield from same("dataset", list(struct.unpack(">II", data[16:24])), list(size), tally)
            people = [a for a in by_image[record["id"]] if not a["iscrowd"]]
            lines = (folder / "labels" / split / record["file_name"]).with_suffix(".txt").read_text().splitlines()
            own = []
            for a in people:
                x, y, w, h = a["bbox"]
                own.append([0, (x + w / 2) / size[0], (y + h / 2) / size[1], w / size[0], h / size[1]])
            yield from same("dataset", [[float(v) for v in line.split()] for line in lines], own, tally, 1e-6)
            for a in by_image[record["id"]]:
                x1, y1, x2, y2 = corners(a["bbox"])
                whole = all(v == int(v) for v in (x1, y1, x2, y2))
                if not (whole and 0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1] and a["area"] == area((x1, y1, x2, y2))):
                    yield f"dataset, {split}: annotation {a['id']} has no whole-pixel box inside its picture"
    if max(fingerprints.values()) > 1:
        yield "dataset: a picture occurs twice"
    tally["dataset"] += len(fingerprints)


# -- one image with the list of a run ------------------------------------------------------------------------------------
class Photo:
    """One validation image under a prediction list, with the attributes that the functions of ``verify.py`` read.

    The lists are long, so every set is a set of objects here: a hypothesis raises the matching number exactly when it
    raises the smallest ``|objects outside X| + |hypotheses that reach X|`` over all sets ``X`` of objects.
    """

    def __init__(self, people: list, regions: list, found: list[dict]) -> None:
        found = sorted(found, key=lambda p: -p["score"])
        self.boxes = [corners(p["bbox"]) for p in found]
        self.z = [p["score"] for p in found]
        self.n, self.m = len(found), len(people)
        self.overlap = [[iou(b, g) for g in people] for b in self.boxes]
        self.depth = [[bisect_right(U, v) for v in row] for row in self.overlap]
        self.cover = [max((shared(b, r) / max(area(b), 1e-12) for r in regions), default=0.0) for b in self.boxes]
        self.family = Family(self.depth, self.m)
        self.order = list(range(self.n))
        self.rows, self.kinds = [{"class": CLASSES[0]}] * self.n, [CLASSES[0]] * self.m

    @cached_property
    def greedy(self) -> tuple[list[int], list[int]]:
        """Algorithm 1: from the strictest threshold down, whoever raises the matching number executes."""
        sets = list(subsets(self.family.all_objects))
        outside = [self.m - x.bit_count() for x in sets]
        done, depth = [], [0] * self.n
        for j in range(9, -1, -1):
            reach = self.family.reach[j]
            count = [sum(1 for i in done if reach[i] & x) for x in sets]
            size = min(a + c for a, c in zip(outside, count))
            for i in self.order:
                if size == self.m:
                    break
                if depth[i] or not reach[i]:
                    continue
                trial = [c + 1 if reach[i] & x else c for c, x in zip(count, sets)]
                larger = min(a + c for a, c in zip(outside, trial))
                if larger > size:
                    count, size, depth[i] = trial, larger, j + 1
                    done.append(i)
        return done, depth

    @cached_property
    def rank(self) -> list[int]:
        """Matching number per threshold, which the levels must reproduce."""
        out = [self.family._by_objects(j, self.family.all_objects) for j in range(10)]
        assert out == [sum(d > j for d in self.greedy[1]) for j in range(10)], "Algorithm 1 misses the matching number"
        return out

    @cached_property
    def reached(self) -> list[int]:
        return [sum(any(row[g] > j for row in self.depth) for g in range(self.m)) for j in range(10)]

    def inexpressible(self) -> int:
        """Objects of the components whose ranks no single matching attains at every threshold at once."""
        out = 0
        for hyps, objs in self.family.components:
            if objs.bit_count() < 2:
                continue
            # some best matching uses, for every object, one of the hypotheses that are deepest on it
            useful = {i for g in bits(objs) for i in sorted(bits(hyps), key=lambda i: -self.depth[i][g])[: objs.bit_count()]}
            best = {0: 0}
            for i in useful:
                for used, mass in list(best.items()):
                    for g in bits(objs & ~used):
                        if (d := self.depth[i][g]) and mass + d > best.get(used | 1 << g, -1):
                            best[used | 1 << g] = mass + d
            if max(best.values()) < sum(self.greedy[1][i] for i in bits(hyps)):
                out += objs.bit_count()
        return out


def photos(truth: dict, predictions: list[dict]) -> list[Photo]:
    out = []
    for record in truth["images"]:
        mine = [a for a in truth["annotations"] if a["image_id"] == record["id"]]
        people, regions = ([corners(a["bbox"]) for a in mine if a["iscrowd"] == kind] for kind in (0, 1))
        out.append(Photo(people, regions, [p for p in predictions if p["image_id"] == record["id"]]))
    return out


# -- metrics and diagnostics ---------------------------------------------------------------------------------------------
def miss_rate(lists: list[Photo]) -> float:
    """Geometric mean of the miss rate at nine numbers of false positives per image, from 0.01 to 1."""
    pooled = []
    for x, s in enumerate(lists):
        hit = set(official_hits(s.overlap, s.family, s.order, 0))
        pooled += [(-s.z[i], x, i, i in hit) for i in s.order if i in hit or s.cover[i] < 0.5]
    curve, hits, wrong, objects = [], 0, 0, sum(s.m for s in lists)
    for *_, hit in sorted(pooled):
        hits, wrong = hits + hit, wrong + (not hit)
        curve.append((wrong / len(lists), 1 - hits / objects))
    logs = []
    for n in range(9):
        reference = 10 ** (-2 + n / 4)
        allowed = [miss for rate, miss in curve if rate <= reference]
        logs.append(math.log(max(allowed[-1] if allowed else 1.0, 1e-10)))
    return 100 * math.exp(sum(logs) / 9)


def jaccard_index(lists: list[Photo]) -> tuple[float, float]:
    """Matched pairs over kept boxes and objects, averaged over images, at the best of twenty score thresholds."""
    best = (-1.0, 0.0)
    counted = [(s, set(maximum_hits(s.family, s.order, 0))) for s in lists if s.m]
    for step in range(20):
        level, total = step * 0.05, 0.0
        for s, hit in counted:
            kept = [i for i in s.order if s.z[i] > level]
            matched = sum(i in hit for i in kept)
            dropped = sum(i not in hit and s.cover[i] >= 0.5 for i in kept)
            total += matched / max(len(kept) - dropped + s.m - matched, 1)
        if 100 * total / len(counted) > best[0]:
            best = 100 * total / len(counted), level
    return best


def metrics(lists: list[Photo]) -> dict[str, float]:
    images, scores = [listing(s) for s in lists], [s.z for s in lists]
    official = average_precision(images, scores, BUDGET, False, CLASSES)
    index, at = jaccard_index(lists)
    return {
        "images": len(lists), "AP_COCO": sum(official) / 10, f"AP_glob_{BUDGET}": sum(official) / 10,
        f"AP_exact_{BUDGET}": sum(average_precision(images, scores, BUDGET, True, CLASSES)) / 10, "AP50": official[0],
        "MR^-2": miss_rate(lists), "JI": index, "JI_threshold": at,
    }  # fmt: skip


def diagnostics(lists: list[Photo]) -> dict:
    """The part of ``diagnostics.json`` that follows from definitions; the solver's own shares are only bounded."""
    objects = sum(s.m for s in lists)
    books = accounting(lists)
    levels = numbered([list(zip(s.greedy[1], s.z)) for s in lists])
    unreached = [100 * sum(s.m - s.reached[j] for s in lists) / objects for j in range(10)]
    short = [100 * sum(s.reached[j] - s.rank[j] for s in lists) / objects for j in range(10)]
    cut = lambda k: sum(max(s.rank[j] - k, 0) for s in lists for j in range(10)) * 10 / objects  # noqa: E731
    total = (sum(unreached) + sum(short)) / 10
    return {
        "images": len(lists), "objects": objects,
        "accounting": {"native": books["scores"], "oracle": books["oracle"], "shares": {k: books[k] for k in "BDQMRXC"}},
        "headroom": {
            "oracle": sum(average_precision([listing(s) for s in lists], levels, BUDGET, True, CLASSES)) / 10,
            "non_expressible_mass": 100 * sum(s.inexpressible() for s in lists) / objects,
        },
        "deficit": {
            "total": total, "geometric": sum(unreached) / 10, "competition": sum(short) / 10,
            "geometric_by_threshold": unreached, "competition_by_threshold": short,
            "by_budget": {str(k): total + cut(k) for k in (1, 3, 10, 30, 100, 300)},
        },
        "wedge_share": wedge_share([(s.boxes[:100], [CLASSES[0]] * min(s.n, 100)) for s in lists], iou, U),
        "projection": {
            "components": sum(len(s.family.components) for s in lists), "executed": sum(s.rank[0] for s in lists),
        },
    }  # fmt: skip


# -- one run -------------------------------------------------------------------------------------------------------------
def log_problems(folder: Path, recipe: dict[str, str], epochs: int, images: int, tally: Counter) -> Iterator[str]:
    """The training log holds one row per epoch, and its counts are consistent with the recipe."""
    with (folder / "results.csv").open(newline="") as handle:
        curves = list(csv.DictReader(handle))
    with (folder / "mocs_targets.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for table in (curves, rows):
        yield from same("training log", [int(float(r["epoch"])) for r in table], list(range(1, epochs + 1)), tally)
    if any(not math.isfinite(float(v)) for row in curves for v in row.values()):
        yield "training log: results.csv holds a number that is not finite"
    released = recipe.get("target") == "control"
    if released != all(set(row) == {"epoch"} for row in rows):
        yield "training log: only the released recipe builds no targets"
    if released:
        return
    second, matching = recipe.get("second", "none") != "none", recipe.get("target", "projection") not in ("astar", "asharp")
    for row in rows:
        v = {k: float(x) for k, x in row.items()}
        solved = sum(n for k, n in v.items() if k.startswith("component_"))
        levels = 10 * (v["target_mass"] - v["kept_mass"])  # tenths: every weight of the profile is 0.1
        for text, ok in {
            f"{v['images']:.0f} images in an epoch of {images}": v["images"] == images,
            "more kept host targets than host positives, or more positives than listed pairs":
                v["kept_host"] <= v["host_positives"] <= v["pairs"],
            "more second carriers than carriers": v["second_carriers"] <= v["carriers"] <= v["pairs"],
            "the levels of the carriers are not multiples of 0.1": abs(levels - round(levels)) < 1e-6,
            "a carrier or a kept target weighs more than one":
                levels <= 10 * v["carriers"] and v["kept_mass"] <= v["kept_host"],
            "second boxes without a second head, or none with one": (v["destinations"] > 0) == second
                and (second or not v["second_carriers"]),
            "matching targets come with solved components, assignments without": (solved > 0) == matching,
            "an assignment has no support pairs": matching or not v["support"],
            "a class conflict in a set of one class": not v["zeroed"],
            "a strict target keeps a host target": recipe.get("strict") != "true" or not v["kept_host"],
            "a gap although no component reached the time or node limit":
                abs(v["gap_nats"]) < 1e-6 or any(v.get(f"component_{limit}") for limit in ("time_cap", "node_cap")),
        }.items():  # fmt: skip
            tally["training log"] += 1
            if not ok:
                yield f"training log, epoch {row['epoch']}: {text}"


def prediction_problems(truth: dict, predictions: list[dict], tally: Counter) -> Iterator[str]:
    size = {record["id"]: (record["width"], record["height"]) for record in truth["images"]}
    last: dict[int, float] = {}
    count = Counter(p["image_id"] for p in predictions)
    if set(count) - set(size) or max(count.values(), default=0) > LISTED:
        yield f"predictions: unknown pictures, or more than {LISTED} boxes in one"
        return
    for n, p in enumerate(predictions):
        x1, y1, x2, y2 = corners(p["bbox"])
        wide, high = size[p["image_id"]]
        inside = -0.01 <= x1 <= x2 <= wide + 0.01 and -0.01 <= y1 <= y2 <= high + 0.01
        ranked = p["score"] <= last.get(p["image_id"], 1.0)
        if not (inside and ranked and FLOOR * 0.999 <= p["score"] <= 1 and p["category_id"] == 1):
            yield f"predictions, {n}: box outside its picture, score out of order or below the floor, or unknown category"
        last[p["image_id"]] = p["score"]
    tally["predictions"] += len(predictions)


def run_problems(job: Path, truth: dict, recipe: str, seed: int, tally: Counter) -> Iterator[str]:
    """One run folder: settings, training log, predictions, metrics and diagnostics."""
    folder = job / "runs" / "synthetic" / f"{recipe}_s{seed}"
    if missing := [name for name in RUN_FILES if not (folder / name).is_file()]:
        yield f"missing {', '.join(missing)}"
        return
    asked = settings(job / "configs" / "recipe" / f"{recipe}.yaml", "mocs")
    used, trainer = settings(folder / "mocs.yaml", "mocs"), settings(folder / "args.yaml")
    for key, value in asked.items():
        tally["settings"] += 1
        if not alike(used.get(key, ""), value):
            yield f"settings: {key} is {used.get(key)!r}, the recipe says {value!r}"
    for key, value in (("seed", str(seed)), ("name", folder.name), ("model", "base.pt")):
        tally["settings"] += 1
        if Path(trainer.get(key, "")).name != value:
            yield f"settings: {key} is {trainer.get(key)!r} in args.yaml"
    for name in ("best.pt", "last.pt"):
        if zipfile.ZipFile(folder / "weights" / name).testzip():
            yield f"weights/{name} is damaged"
    images = sum(1 for _ in (job / "datasets" / "synthetic" / "images" / "train").glob("*.png"))
    yield from log_problems(folder, used, int(trainer["epochs"]), images, tally)

    predictions = json.loads((folder / "predictions.json").read_text())
    if wrong := list(prediction_problems(truth, predictions, tally)):
        yield from wrong
        return
    lists = photos(truth, predictions)
    yield from same("metrics", json.loads((folder / "metrics.json").read_text()), metrics(lists), tally, 5.1e-5)
    stored, own = json.loads((folder / "diagnostics.json").read_text()), diagnostics(lists)
    bound, shares = stored["headroom"], stored["projection"]
    if abs(bound["upper_bound"] - bound["oracle"] + max(bound["R1"], bound["R2"])) > 1e-9 or bound["upper_bound"] < -1e-9:
        yield "diagnostics: a single assignment ranks better than the oracle, or its distance is wrong"
    if abs(sum(v for k, v in shares.items() if k.startswith("components_")) - 100) > 1e-6 or shares["largest_gap"] > 1e-7:
        yield "diagnostics: the shares of the components do not add up, or the projection is not certified"
    for part, entries in (("headroom", ("R1", "R2", "upper_bound")),
                          ("projection", [k for k in shares if k not in ("components", "executed")])):  # fmt: skip
        tally["diagnostics"] += len(entries)
        for entry in entries:
            del stored[part][entry]
    yield from same("diagnostics", stored, own, tally, 1e-7)


# -- the summary and the archives ----------------------------------------------------------------------------------------
def summary_problems(job: Path, recipes: list[str], seeds: list[int], tally: Counter) -> Iterator[str]:
    """Every cell of the table from the metric files: means over seeds and paired 95% intervals."""
    values: dict[str, list[dict]] = {}
    for recipe in recipes:
        for seed in seeds:
            folder = job / "runs" / "synthetic" / f"{recipe}_s{seed}"
            found = json.loads((folder / "metrics.json").read_text())
            deficit = json.loads((folder / "diagnostics.json").read_text())["deficit"]
            found |= {"deficit_geometric": deficit["geometric"], "deficit_competition": deficit["competition"]}
            values.setdefault(recipe, []).append(found)
    with (job / "outputs" / "summary.csv").open(newline="") as handle:
        rows = {(r.pop("dataset"), r.pop("recipe"), int(r.pop("seed"))): r for r in csv.DictReader(handle)}
    own = {("synthetic", recipe, seed): v for recipe, runs in values.items() for seed, v in zip(seeds, runs)}
    if set(rows) != set(own):
        yield "summary: summary.csv lists other runs"
        return
    for key, row in own.items():
        yield from same("summary", {k: float(v) for k, v in rows[key].items()}, row, tally, 1e-12)

    text = (job / "outputs" / "summary.md").read_text().splitlines()
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in text if line.startswith("|") and "---" not in line]
    names = [k for k in values[recipes[0]][0] if k != "images"]
    mean = lambda numbers: sum(numbers) / len(numbers)  # noqa: E731
    table = [["recipe", "seeds", *names]]
    table += [[r, str(len(seeds)), *(f"{mean([v[k] for v in values[r]]):.2f}" for k in names)] for r in sorted(values)]
    against = [r for r in REFERENCES if r in values]
    table.append(["recipe", *(f"minus {r}" for r in against)])
    for r in sorted(values):
        row = [r]
        for other in against:
            gaps = [a["AP_glob_100"] - b["AP_glob_100"] for a, b in zip(values[r], values[other])]
            centre = mean(gaps)
            if r == other:
                row.append("")
            elif len(gaps) == 1:
                row.append(f"{centre:+.2f}")
            else:
                spread = math.sqrt(sum((g - centre) ** 2 for g in gaps) / (len(gaps) - 1) / len(gaps))
                half = student(0.975, len(gaps) - 1) * spread
                row.append(f"{centre:+.2f} [{centre - half:.2f}, {centre + half:.2f}]")
        table.append(row)
    yield from same("summary", cells, table, tally)


def archive_problems(job: Path, tally: Counter) -> Iterator[str]:
    """The small archive holds the results, the full one everything, and every member equals its file."""
    files = {p.relative_to(job).as_posix() for p in (job / "runs" / "synthetic").rglob("*") if p.is_file()}
    tables = {"outputs/summary.md", "outputs/summary.csv"}
    logs = {p.relative_to(job).as_posix() for p in (job / "logs").glob("synthetic_*")}
    large = {f for f in files if f.endswith(".pt") or Path(f).name == "predictions.json"}
    for name, expected in (("mocs_minimal.zip", files - large | tables), ("mocs_full.zip", files | tables | logs)):
        with zipfile.ZipFile(job / "outputs" / name) as archive:
            held = {n for n in archive.namelist() if not n.startswith("logs/") or n in logs}
            if held != expected or len(held) < len(tables):
                yield f"archives: {name} lacks {sorted(expected - held)} and adds {sorted(held - expected)}"
                continue
            for member in sorted(held):
                tally["archives"] += 1
                if archive.read(member) != (job / member).read_bytes():
                    yield f"archives: {member} in {name} differs from the file"


# -- program -------------------------------------------------------------------------------------------------------------
METHODS = {
    "dataset": "pictures, label files and annotations against each other",
    "settings": "recipe, seed and starting weights of every run against its name",
    "training log": "one row per epoch, counts that agree with the recipe",
    "predictions": "known picture and category, inside the picture, ranked, above the floor",
    "metrics": "AP under both matchers, miss rate and Jaccard index from their definitions",
    "diagnostics": "gap accounting, oracle, deficit, wedge share over all sets of objects",
    "summary": "means over seeds, paired t-intervals",
    "archives": "members of both archives byte by byte",
}


def check(job: Path, recipes: list[str] = RECIPES, seeds: list[int] = SEEDS) -> tuple[list[str], Counter, dict[str, float]]:
    """All problems of a job, the number of values compared per topic, and the AP of every run."""
    tally: Counter = Counter()
    precision: dict[str, float] = {}
    prints: Counter = Counter()

    def guarded(topic: str, part: Iterator[str]) -> list[str]:
        try:
            return [f"{topic}{p}" for p in part]
        except UNREADABLE as error:
            return [f"{topic}cannot be read: {type(error).__name__} {error}"]

    data = job / "datasets" / "synthetic"
    found = guarded("", dataset_problems(data, tally))
    if found:
        return found, tally, precision
    truth = json.loads((data / "annotations" / "val.json").read_text())
    base, last = (job / "runs" / "synthetic" / name for name in ("base.pt", "base/weights/last.pt"))
    if not base.is_file() or not last.is_file() or base.read_bytes() != last.read_bytes():
        found.append("base.pt is not the last checkpoint of the base run")
    for recipe in recipes:
        for seed in seeds:
            name = f"{recipe}_s{seed}"
            wrong = guarded(f"{name}: ", run_problems(job, truth, recipe, seed, tally))
            if not wrong:
                folder = job / "runs" / "synthetic" / name
                precision[name] = json.loads((folder / "metrics.json").read_text())["AP_COCO"]
                prints[hashlib.sha256((folder / "predictions.json").read_bytes()).hexdigest()] += 1
            for suffix in ("out", "err"):
                log = job / "logs" / f"synthetic_{name}.{suffix}"
                if not log.is_file() or "Traceback" in log.read_text(errors="replace"):
                    wrong.append(f"{name}: {log.name} is missing or reports an error")
            found += wrong
    if max(prints.values(), default=1) > 1:
        found.append("two runs have the same predictions")
    if not found:
        found += guarded("", summary_problems(job, recipes, seeds, tally)) + guarded("", archive_problems(job, tally))
    return found, tally, precision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", nargs="?", type=Path, default=HERE.parents[1])
    parser.add_argument("--recipes", nargs="+", default=RECIPES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    found, tally, precision = check(args.job, args.recipes, args.seeds)
    print(f"{len(precision)} of {len(args.recipes) * len(args.seeds)} runs in order\n")
    for topic, method in METHODS.items():
        print(f"  {topic:13s}{tally[topic]:6d} values   {method}")
    if precision:
        print(f"\n  AP of the runs: {min(precision.values()):.1f} to {max(precision.values()):.1f}. "
              "It describes drawings and says nothing about the recipes.")  # fmt: skip
    if found:
        print(f"\n{len(found)} problems:")
        print("\n".join(f"  {p}" for p in found[:20]))
        return 1
    print(f"\nAll {sum(tally.values())} compared values agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
