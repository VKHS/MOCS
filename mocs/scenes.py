"""Worked examples of the method and a generator of synthetic crowds.

The two-object instance shows why one assigned partner is not enough, the three-hypothesis instance shows why the
greedy target is not always the nearest valid one, and the two-class image walks through the effective target. The
generator draws persons in a row with jittered hypotheses and boxes that average two persons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .core.graph import LadderGraph
from .core.profile import Profile
from .diagnostics.census import exact_iou


def rational(*values: str | int) -> list[Fraction]:
    return [Fraction(v) for v in values]


@dataclass
class Example:
    """Named hypotheses and objects with exact coordinates."""

    hypotheses: dict[str, list[Fraction]]
    objects: dict[str, list[Fraction]]
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def similarity(self) -> np.ndarray:
        """Exact IoU matrix."""
        return np.array([[exact_iou(h, g) for g in self.objects.values()] for h in self.hypotheses.values()], dtype=object)

    def graph(self, profile: Profile) -> LadderGraph:
        return LadderGraph.from_similarity(self.similarity, profile)

    @property
    def logits(self) -> np.ndarray:
        p = np.array([self.scores[name] for name in self.hypotheses])
        return np.log(p / (1 - p))


def pair_and_ladder(with_third: bool = False) -> Example:
    """Two overlapping objects; ``p`` fits A at every threshold, ``q`` only up to 0.65, ``p2`` reaches B."""
    hypotheses = {"p": rational("0.04", 0, 1, 1), "q": rational("-0.09", 0, "0.71", 1)}
    if with_third:
        hypotheses["p2"] = rational("0.30", "0.02", "1.26", 1)
    objects = {"A": rational(0, 0, 1, 1), "B": rational("0.26", 0, "1.26", 1)}
    return Example(hypotheses, objects, {"p": 0.9, "q": 0.5, "p2": 0.7})


def greedy_misses() -> Example:
    """Three hypotheses on two objects whose greedy chain is not the valid chain nearest the predictions."""
    hypotheses = {
        "a": rational("-0.05", 0, "0.95", 1),
        "b": rational("0.05", 0, "1.05", 1),
        "d": rational("-0.2", 0, "0.8", 1),
    }
    objects = {"A": rational(0, 0, 1, 1), "B": rational("0.33", 0, "1.33", 1)}
    return Example(hypotheses, objects, {"a": 0.60, "b": 0.55, "d": 0.99})


def expressible_but_farther() -> Example:
    """An expressible component whose projection is nearer the predictions than its only maximum-weight assignment."""
    hypotheses = {
        "a": rational("-0.04", 0, "0.96", 1),
        "b": rational("0.05", 0, "1.05", 1),
        "d": rational("-0.2", 0, "0.8", 1),
    }
    objects = {"A": rational(0, 0, 1, 1), "B": rational("0.3", 0, "1.3", 1)}
    return Example(hypotheses, objects)


def three_in_a_row() -> Example:
    """Three overlapping objects and five hypotheses: two executions at high thresholds, one that needs a re-pairing, a
    dominated hypothesis and a background one. The figures of the documentation follow this example."""
    hypotheses = {
        "a": rational("-0.03", 0, "0.97", 1),
        "b": rational("0.18", 0, "1.18", 1),
        "c": rational("0.36", 0, "1.36", 1),
        "d": rational("0.05", 0, "1.05", 1),
        "e": rational("1.90", 0, "2.40", 1),
    }
    objects = {"A": rational(0, 0, 1, 1), "B": rational("0.30", 0, "1.30", 1), "C": rational("0.62", 0, "1.62", 1)}
    return Example(hypotheses, objects, {"a": 0.70, "b": 0.80, "c": 0.60, "d": 0.90, "e": 0.30})


# -- synthetic crowds ------------------------------------------------------------------------------------------------
@dataclass
class Scene:
    """A row of persons and a list of scored hypotheses."""

    objects: np.ndarray
    hypotheses: np.ndarray
    scores: np.ndarray

    def similarity(self) -> np.ndarray:
        return iou_matrix(self.hypotheses, self.objects)

    def object_similarity(self) -> np.ndarray:
        return iou_matrix(self.objects, self.objects)

    @property
    def logits(self) -> np.ndarray:
        p = np.clip(self.scores, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All-pairs IoU of two sets of boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    wh = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    overlap = np.clip(wh, 0, None).prod(-1)
    area = lambda t: (t[:, 2:] - t[:, :2]).prod(1)  # noqa: E731
    return overlap / np.maximum(area(a)[:, None] + area(b)[None, :] - overlap, 1e-12)


def random_scene(rng: np.random.Generator, n: int, spacing: tuple[float, float] = (0.25, 0.65), jitter: float = 0.08) -> Scene:
    """Persons in a row with 0, 1 or 2 jittered hypotheses each, plus up to two boxes that average two persons.

    Heights are uniform in [0.28, 0.42] with aspect ratio 0.41; a person gets no hypothesis with probability 0.12, one with
    0.76 and two with 0.12. Neighbours are ``spacing`` widths apart, hypothesis edges are jittered by ``jitter`` times the
    box size, and scores are uniform.
    """
    height = rng.uniform(0.28, 0.42, n)
    width = 0.41 * height
    x = np.cumsum(np.concatenate([[0.0], rng.uniform(*spacing, n - 1) * width[:-1]]))
    y = 0.5 + rng.normal(0, 0.02, n)
    objects = np.column_stack([x - width / 2, y - height / 2, x + width / 2, y + height / 2])
    boxes = []
    for g in range(n):
        for _ in range(rng.choice(3, p=[0.12, 0.76, 0.12])):
            size = np.tile([width[g], height[g]], 2)
            boxes.append(objects[g] + rng.normal(0, jitter, 4) * size)
    for _ in range(rng.integers(0, 3)):
        g = rng.integers(0, n - 1)
        boxes.append((objects[g] + objects[g + 1]) / 2)
    hypotheses = np.array(boxes).reshape(-1, 4)
    return Scene(objects, hypotheses, rng.uniform(0.02, 0.98, len(hypotheses)))
