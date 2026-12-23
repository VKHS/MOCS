"""Figures of the synthetic artifact test: how it works, and the stored scenes with the targets of their records."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from style import (
    ALARM,
    BODY,
    FIRST,
    GREY,
    INK,
    LOSS,
    MUTED,
    NETWORK,
    OBJECT_A,
    OBJECT_B,
    OBJECT_H,
    RELEASED,
    RULE,
    SECOND,
    SMALL,
    TARGET,
    TEAL,
    Canvas,
    tint,
)  # fmt: skip

from mocs.data.synthetic import synthesize

STORED = Path(__file__).resolve().parents[2] / "validation" / "synthetic"


def read(name: str):
    return json.loads((STORED / name).read_text())


def compared() -> int:
    """How many values the checker compares, counted by running it."""
    spec = importlib.util.spec_from_file_location("synthetic_verify", STORED / "verify.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    found, tally, *_ = checker.check(STORED)
    assert not found, found[:3]
    return sum(tally.values())


def _common(a: list[float], b: list[float]) -> float:
    """Area that two boxes ``x, y, width, height`` share."""
    across, down = (min(a[k] + a[k + 2], b[k] + b[k + 2]) - max(a[k], b[k]) for k in (0, 1))
    return max(across, 0) * max(down, 0)


def artifact() -> Canvas:
    """Two programs that share no code solve the same scenes; a second checker follows the complete chain."""
    c = Canvas(82)
    scenes = read("scenes.json")
    boxes, objects = sum(len(s["hypotheses"]) for s in scenes), sum(len(s["objects"]) for s in scenes)

    c.heading("a", "Stored scenes: two programs without common code solve them, value by value", 1.2, 2.2)
    c.box(1.2, 13.4, 16.8, 11.6, f"{len(scenes)} invented scenes", [
        f"{objects} objects, {boxes} hypotheses:", "whole-pixel boxes, classes,", "logits, host positives",
        ("scenes.json", {"color": INK, "gap": 0.4}),
    ], color=RELEASED)  # fmt: skip
    c.zone(21.6, 4.6, 55.4, 14.0, "The package (generate.py)", color="#FBF6F3", ink=TARGET)
    c.box(23.2, 8.2, 31.4, 8.8, "Its own code paths", [
        "compiled oracle, matchings, free sets", "certified projection (linear program)", "batched targets and losses on tensors",
    ], color=TARGET, fill="white")  # fmt: skip
    c.box(58.6, 8.2, 16.8, 8.8, "Records", ["one file per scene, one", "for all together, and", "the SHA-256 of each"],
          color=TARGET, fill="white")  # fmt: skip
    c.zone(21.6, 20.2, 55.4, 15.8, "The checker (verify.py, standard library alone)", color="#F0F8F7", ink=TEAL)
    c.box(23.2, 23.8, 31.4, 10.6, "Every case, looked at", [
        "overlaps as fractions", "all subsets of the hypotheses (Hall)", "all valid targets, all assignments",
        "loss formulas, central differences",
    ], color=TEAL, fill="white")  # fmt: skip
    c.box(58.6, 23.8, 16.8, 10.6, "Its own values", ["and the bound that", "each stored proof", "certifies, by weak", "duality alone"],
          color=TEAL, fill="white")  # fmt: skip
    c.arrow((18.0, 17.0), (19.8, 17.0), (19.8, 12.6), (23.2, 12.6), color=TARGET)
    c.arrow((18.0, 21.6), (19.8, 21.6), (19.8, 29.1), (23.2, 29.1), color=TEAL)
    c.arrow((54.6, 12.6), (58.6, 12.6), color=TARGET)
    c.arrow((54.6, 29.1), (58.6, 29.1), color=TEAL)
    c.box(81.0, 13.4, 17.8, 11.6, "Comparison", [
        f"{compared():,} values, exact where", "the package is exact;", "four statements of the", "paper, case by case",
    ], color=INK)  # fmt: skip
    c.arrow((75.4, 12.6), (79.2, 12.6), (79.2, 17.0), (81.0, 17.0), color=TARGET)
    c.arrow((75.4, 29.1), (79.2, 29.1), (79.2, 21.6), (81.0, 21.6), color=TEAL)
    c.text(81.0, 27.6, "The checker is tested too:", size=SMALL, weight="bold")
    c.lines(81.0, 29.6, ["it notices each changed value,", "each changed input that has", "an effect, and faults planted", "in the package"],
            size=SMALL)  # fmt: skip

    y = 40.6
    c.heading("b", "Synthetic job: the complete chain on rendered crowds, without a download", 1.2, y)
    with tempfile.TemporaryDirectory() as folder:
        synthesize(folder, train=1, val=24)
        pictures = [plt.imread(p) for p in sorted((Path(folder) / "images" / "val").glob("*.png"))]
        truth = json.loads((Path(folder) / "annotations" / "val.json").read_text())["annotations"]
    people = {n: [a["bbox"] for a in truth if a["image_id"] == n + 1 and not a["iscrowd"]] for n in range(len(pictures))}
    hidden = {a["image_id"] - 1: sum(_common(a["bbox"], b) for b in people[a["image_id"] - 1]) / a["area"]
              for a in truth if a["iscrowd"]}  # fmt: skip
    plain, empty = min(hidden, key=hidden.get), next(n for n in people if not people[n])
    shown = [1, 15, plain, empty]  # two groups of people, the far crowd that is hidden least, nobody
    for n, k in enumerate(shown):
        ax = c.inset(1.2 + n * 10.3, y + 2.6, 9.7, 9.7)
        ax.imshow(pictures[k], interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(RULE)
    c.lines(1.2 + len(shown) * 10.3 + 1.0, y + 4.2, [
        ("Drawn from a seed", {"weight": "bold", "color": INK, "size": BODY}), "People overlap in groups, some reach over the",
        "border, a far crowd is an ignore region, and some", "images show nobody. Every edge lies on a whole", "pixel. The base detector starts from random weights.",
    ], size=SMALL)  # fmt: skip

    top, bottom = y + 16.8, y + 28.2
    stages = (
        (1.2, 16.6, "Render", ["128 + 24 images,", "labels, annotations"], NETWORK, "Dataset", ["pictures, labels and", "annotations agree"]),
        (21.0, 16.6, "Base detector", ["YOLO26-n, 40 epochs,", "released recipe"], NETWORK, "Settings and log", ["recipe, seed, counts", "of every epoch"]),
        (40.8, 16.6, "Recipes", ["4 recipes × 2 seeds,", "6 epochs each"], TARGET, "Predictions", ["known picture, inside", "it, ranked"]),
        (60.6, 16.6, "Predict, evaluate", ["AP, MR⁻², JI, gap", "accounting, deficit"], LOSS, "Every number again", ["from annotations and", "predictions alone"]),
        (80.4, 18.4, "Collect", ["table with intervals,", "two archives"], RELEASED, "Table and archives", ["each cell; each member", "byte by byte"]),
    )  # fmt: skip
    c.zone(0.4, top - 3.4, 99.2, 11.4, "The chain (SYNTHETIC=1 scripts/run_all.sh)", color="#F6F7F9", ink=GREY)
    c.zone(0.4, bottom - 1.6, 99.2, 12.0, color="#F0F8F7")
    c.text(1.7, bottom + 8.7, "The checker (check_job.py, standard library alone)", size=SMALL, color=TEAL, weight="bold")
    for n, (x, w, title, body, color, check, detail) in enumerate(stages):
        c.box(x, top, w, 6.8, title, body, color=color, fill="white")
        c.box(x, bottom, w, 6.8, check, detail, color=TEAL, fill="white")
        c.arrow((x + w / 2, top + 6.8), (x + w / 2, bottom), color=TEAL, dash=True)
        if n:
            previous = stages[n - 1]
            c.arrow((previous[0] + previous[1], top + 3.4), (x, top + 3.4), color=GREY)
    return c


SHOWN = {
    "01": "one object, duplicates", "02": "on the thresholds", "03": "two people, two boxes", "04": "three in a row",
    "05": "a confident miss", "06": "identical boxes", "07": "two classes", "08": "false alarms", "09": "no objects",
    "10": "below the floor", "11": "branching", "12": "one valid target", "13": "second boxes", "14": "free though matched",
    "15": "a crowd", "16": "a crowd, second boxes", "17": "a crowd, two classes",
}  # fmt: skip


def artifact_scenes() -> Canvas:
    """The stored scenes: objects, hypotheses, and the effective target of each hypothesis."""
    c = Canvas(94)
    wide, high, picture = 19.6, 22.9, 14.4
    for n, scene in enumerate(read("scenes.json")):
        x, y = 0.8 + (n % 5) * 19.9, 1.0 + (n // 5) * (high + 0.4)
        number = scene["scene"][:2]
        level = read(f"records/{scene['scene']}.json")["level"]
        c.text(x + 0.2, y + 1.0, number, size=BODY, weight="bold")
        c.text(x + 2.9, y + 1.0, SHOWN[number], size=BODY)
        ax = c.inset(x + 0.2, y + 2.6, wide - 1.6, picture)
        if "similarity" in scene:
            _matrix(ax, scene)
        else:
            _boxes(ax, scene, level, ((wide - 1.6) * c.width_in / 100, picture * c.width_in / 100))
        _levels(c, x + 0.2, y + 2.6 + picture + 1.6, wide - 1.0, scene, level)
    x, y = 0.8 + 2 * 19.9 + 1.0, 1.0 + 3 * (high + 0.4)
    c.text(x, y + 1.0, "How to read them", size=BODY, weight="bold")
    rows = (
        (OBJECT_A, "object of the first class (person), with its capital letter"),
        (OBJECT_H, "object of the second class (horse)"),
        (FIRST, "hypothesis that carries a level; the number below is the level"),
        (OBJECT_B, "positive of the host without a level: it keeps the host's target*"),
        (SECOND, "second hypothesis of its anchor that carries a level"),
        (MUTED, "hypothesis with target zero, or left out of the list"),
    )
    for n, (color, text) in enumerate(rows):
        yy = y + 4.2 + 2.5 * n
        solid = n < 2
        c.ax.add_patch(Rectangle((x, yy - 0.75), 2.2, 1.5, facecolor=tint(color) if solid else "white", edgecolor=color, lw=1.4,
                                 linestyle="solid" if n != 5 else (0, (3, 2)), zorder=3))  # fmt: skip
        c.text(x + 3.2, yy, text, size=SMALL, color=INK)
    c.lines(
        x,
        y + 20.0,
        ["Scene 11 is a table of similarities between hypotheses (rows) and", "objects (columns), as keypoints would give it."],
        size=SMALL,
    )
    return c


def _color(h: dict, row: dict) -> str:
    """Colour of a hypothesis by what its effective target is."""
    if row["projected"] and row["effective"]:
        return SECOND if h["hypothesis"] == 2 else FIRST
    return OBJECT_B if row["effective"] else MUTED


def _rows(entries: list[tuple[float, str]], scale: float, size: float) -> dict[str, int]:
    """Row of every label ``(x, text)`` so that no two labels of a row collide; ``scale`` is points per data unit."""
    ends: list[float] = []
    out = {}
    for x, text in sorted(entries):
        width = (0.62 * len(text) + 0.35) * size / scale
        row = next((n for n, end in enumerate(ends) if x >= end), len(ends))
        ends[row : row + 1] = [x + width]
        out[text] = row
    return out


def _boxes(ax, scene: dict, level: dict, inches: tuple[float, float]) -> None:
    corners = [o["box"] for o in scene["objects"].values()] + [h["box"] for h in scene["hypotheses"].values()]
    x0, y0 = (min(b[k] for b in corners) for k in (0, 1))
    x1, y1 = (max(b[k] for b in corners) for k in (2, 3))
    single = {h: item for h, item in scene["hypotheses"].items() if "." not in h}  # a box in its other class is the same box
    named = len(single) <= 6
    room = 72 * (inches[1] - (0.42 if named else 0.08))
    scale = min(72 * inches[0] / (1.06 * (x1 - x0)), room / (y1 - y0))  # points per pixel of the scene
    line = 1.05 * SMALL / scale
    middle, half = (x0 + x1) / 2, 36 * inches[0] / scale
    ax.set_xlim(middle - half, middle + half)
    ax.set_ylim(y1 + 3 / scale, y1 + 3 / scale - 72 * inches[1] / scale)
    ax.axis("off")

    places = _rows([((o["box"][0] + o["box"][2]) / 2, g) for g, o in scene["objects"].items()], scale, SMALL)
    for g, o in scene["objects"].items():
        color = OBJECT_H if o["class"] == "horse" else OBJECT_A
        a, b, p, q = o["box"]
        ax.add_patch(Rectangle((a, b), p - a, q - b, facecolor=color, alpha=0.16, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((a, b), p - a, q - b, facecolor="none", edgecolor=color, lw=0.9, zorder=2))
        ax.text((a + p) / 2, q - 2 / scale - places[g] * line, g, fontsize=SMALL, color=color, ha="center", va="bottom", weight="bold",
                zorder=6)  # fmt: skip

    names: dict[tuple, list[str]] = {}
    for h, item in single.items():
        names.setdefault(tuple(item["box"]), []).append(h)
    label = {box: ", ".join(group) for box, group in names.items()}
    places = _rows([(box[0], text) for box, text in label.items()], scale, SMALL)
    highest = min(b[1] for b in corners)
    for h, item in single.items():
        row = level.get(h, {"projected": 0, "effective": 0})
        color = _color(item, row)
        a, b, p, q = box = tuple(item["box"])
        ax.add_patch(Rectangle((a, b), p - a, q - b, facecolor="none", edgecolor=color, lw=1.5 if row["effective"] else 1.0,
                               linestyle="solid" if row["effective"] else (0, (3, 2)), zorder=4 if row["effective"] else 3))  # fmt: skip
        if named and names[box][0] == h:
            above = b if len(places) == 1 or not places[label[box]] else highest
            ax.text(a, above - 2 / scale - places[label[box]] * line, label[box], fontsize=SMALL, color=GREY if color == MUTED else color,
                    ha="left", va="bottom", zorder=7)  # fmt: skip


def _matrix(ax, scene: dict) -> None:
    rows, columns = list(scene["hypotheses"]), list(scene["objects"])
    table = np.array([[scene["similarity"].get(h, {}).get(g, 0.0) for g in columns] for h in rows])
    ax.set_xlim(-0.9, len(columns))
    ax.set_ylim(len(rows), -0.8)
    ax.axis("off")
    for i, h in enumerate(rows):
        ax.text(-0.35, i + 0.5, h, fontsize=SMALL, ha="center", va="center", color=INK)
        for k in range(len(columns)):
            value = table[i, k]
            shade = 0.12 + 0.75 * (value - 0.5) / 0.5 if value else 0
            ax.add_patch(
                Rectangle((k + 0.03, i + 0.04), 0.94, 0.92, facecolor=OBJECT_A if value else "#EEF0F2", alpha=shade or 1, lw=0)
            )
            if value:
                ax.text(
                    k + 0.5,
                    i + 0.5,
                    f"{value:.2f}",
                    fontsize=SMALL - 1,
                    ha="center",
                    va="center",
                    color="white" if shade > 0.55 else INK,
                )
    for k, g in enumerate(columns):
        ax.text(k + 0.5, -0.4, g, fontsize=SMALL, ha="center", va="center", color=OBJECT_A, weight="bold")


def _levels(c: Canvas, x: float, y: float, wide: float, scene: dict, level: dict) -> None:
    """Hypotheses with a target, in the colours of their boxes, wrapped to the width of the panel."""
    at = x
    for h, item in scene["hypotheses"].items():
        row = level.get(h)
        if not row or not row["effective"]:
            continue
        text = f"{h} {row['effective']:.2f}".replace("0.", ".").replace("1.00", "1").rstrip("0") + "*" * (not row["projected"])
        step = 0.68 * len(text) + 0.9
        if at + step > x + wide:
            at, y = x, y + 1.9
        c.text(at, y, text, size=SMALL, color=_color(item, row), weight="bold")
        at += step
    if at == x:
        c.text(x, y, "no level", size=SMALL, color=ALARM if scene["objects"] else GREY)
