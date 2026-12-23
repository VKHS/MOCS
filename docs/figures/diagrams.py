"""Block diagrams of the design. Shapes are those of YOLO26-n at 640 pixels with 80 classes unless a figure says otherwise."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from style import (
    BODY,
    FIRST,
    GREY,
    INK,
    LIGHT,
    LOSS,
    MUTED,
    NETWORK,
    OBJECT_A,
    OBJECT_B,
    OBJECT_H,
    OPTIONAL,
    RELEASED,
    RULE,
    SECOND,
    SMALL,
    TARGET,
    TEAL,
    Canvas,
    tint,
)

from mocs import scenes
from mocs.core.chains import coherent_matchings
from mocs.core.oracle import convention, run_oracle, singleton_values
from mocs.core.profile import Profile

AP = Profile.ap()
STEPS = [f".{50 + 5 * j}" for j in range(10)]


def ladder_row(c: Canvas, x, y, w, h, feasible, held, names=("A", "B"), colors=(OBJECT_A, OBJECT_B)):
    """Ten cells: the objects a hypothesis can match at each threshold, the matched one bold on its colour."""
    for j in range(10):
        here = [o for o in range(len(names)) if feasible[o] > j]
        match = held[j]
        c.cells(
            x + j * w,
            y,
            w,
            h,
            [tint(colors[match]) if match is not None else (LIGHT if here else None)],
            gap=0.12,
            edge=colors[match] if match is not None else "white",
            lw=1.5 if match is not None else 0.8,
        )
        for slot, o in enumerate(here):
            xx = x + (j + (slot + 1) / (len(here) + 1)) * w
            c.text(
                xx,
                y + h / 2,
                names[o],
                size=SMALL,
                ha="center",
                color=colors[o] if o == match else MUTED,
                weight="bold" if o == match else "normal",
                zorder=6,
            )


def diamond(c: Canvas, x, y, w, h, text, color=GREY) -> None:
    """Decision node centred at ``(x, y)``."""
    from matplotlib.patches import Polygon

    corners = [(x - w / 2, y), (x, y - h / 2), (x + w / 2, y), (x, y + h / 2)]
    c.ax.add_patch(Polygon(corners, closed=True, facecolor="white", edgecolor=color, lw=1.4, zorder=2, joinstyle="round"))
    c.text(x, y, text, size=SMALL, ha="center", zorder=3)


def person(c: Canvas, x, y, w, h, color, alpha=0.2):
    """Plain standing figure that fills a box."""
    r = 0.11 * h
    c.ax.add_patch(Circle((x + w / 2, y + r), r, facecolor=color, edgecolor="none", alpha=alpha, zorder=2))
    body = FancyBboxPatch(
        (x + 0.16 * w, y + 2.2 * r),
        0.68 * w,
        h - 2.2 * r,
        boxstyle=f"round,pad=0,rounding_size={0.16 * w}",
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        zorder=2,
    )
    c.ax.add_patch(body)


# -- overview --------------------------------------------------------------------------------------------------------
def overview() -> Canvas:
    """One score per box, a ladder of matchings, and the training loop that follows from it."""
    c = Canvas(51)
    example = scenes.pair_and_ladder()
    graph = example.graph(AP)
    result = run_oracle(graph, AP)
    family = coherent_matchings(graph, result.depth)

    c.heading("a", "Two people, two boxes", 1, 2.4)
    sx, sy, side = 3.6, 5.6, 15.5
    for name, color in (("A", OBJECT_A), ("B", OBJECT_B)):
        x0, _, x1, _ = map(float, example.objects[name])
        person(c, sx + x0 * side, sy, (x1 - x0) * side, side, color)
        c.ax.add_patch(Rectangle((sx + x0 * side, sy), (x1 - x0) * side, side, fill=False, edgecolor=color, lw=1.8, zorder=3))
    c.text(sx + 0.8, sy + 1.4, "A", color=OBJECT_A, weight="bold")
    c.text(sx + 1.26 * side - 0.8, sy + 1.4, "B", color=OBJECT_B, weight="bold", ha="right")
    for name, color, dy in (("p", FIRST, 0.5), ("q", TEAL, -0.5)):
        x0, _, x1, _ = map(float, example.hypotheses[name])
        c.ax.add_patch(
            Rectangle(
                (sx + x0 * side, sy + dy),
                (x1 - x0) * side,
                side - 2 * dy,
                fill=False,
                edgecolor=color,
                lw=2.0,
                linestyle=(0, (4, 2)),
                zorder=4,
            )
        )
    c.text(sx + 0.52 * side, sy + side - 1.9, "p", color=FIRST, weight="bold", ha="center")
    c.text(sx - 0.09 * side - 0.6, sy + side / 2, "q", color=TEAL, weight="bold", ha="right")
    s = example.similarity
    c.text(1.6, 24.0, f"IoU of p:  A {float(s[0, 0]):.2f}   B {float(s[0, 1]):.2f}", size=SMALL, color=FIRST)
    c.text(1.6, 25.9, f"IoU of q:  A {float(s[1, 0]):.2f}   B {float(s[1, 1]):.2f}", size=SMALL, color=TEAL)

    c.heading("b", "Ten thresholds, ten matchings", 28, 2.4)
    x, y, w, h = 32.0, 6.6, 3.05, 3.7
    for j in range(10):
        c.text(x + (j + 0.5) * w, y - 1.1, STEPS[j], size=SMALL, color=GREY, ha="center")
    for i, (name, color) in enumerate((("p", FIRST), ("q", TEAL))):
        held = [int(m.of_hyp[i]) if m.of_hyp[i] >= 0 else None for m in family]
        ladder_row(c, x, y + i * 4.1, w, h, graph.depth[i], held)
        c.text(x - 1.1, y + i * 4.1 + h / 2, name, color=color, weight="bold", ha="right")
    c.text(x - 1.1, 16.4, "$r_u$", color=GREY, ha="right")
    for j in range(10):
        c.text(
            x + (j + 0.5) * w, 16.4, str(int(result.ranks[j])), ha="center", weight="bold" if result.ranks[j] == 2 else "normal"
        )
    c.bracket(x + 0.2, x + 3 * w - 0.2, 18.7, drop=-0.8, color=GREY)
    c.text(x + 1.5 * w, 20.2, "p moves to B", size=SMALL, ha="center")
    c.text(x + 1.5 * w, 21.9, "so that q can take A", size=SMALL, ha="center", color=GREY)
    c.bracket(x + 3 * w + 0.2, x + 10 * w - 0.2, 18.7, drop=-0.8, color=GREY)
    c.text(x + 6.5 * w, 20.2, "p holds A; q adds nothing", size=SMALL, ha="center")
    c.text(28.2, 24.9, "q raises the matched count at exactly three thresholds.", size=SMALL, color=INK)
    c.text(28.2, 26.7, "Its value is 0.3, a number no single partner of q has.", size=SMALL, color=INK)

    c.heading("c", "One score per box", 67.5, 2.4)
    rows = [
        ("best overlap", singleton_values(graph, AP), GREY), ("one assigned partner", [1.0, 0.0], GREY),
        ("executed gain (MOCS)", result.levels, INK),
    ]  # fmt: skip
    c.text(87.2, 5.6, "p", color=FIRST, weight="bold", ha="center")
    c.text(94.6, 5.6, "q", color=TEAL, weight="bold", ha="center")
    for n, (name, value, ink) in enumerate(rows):
        yy = 7.4 + 4.4 * n
        if n == 2:
            c.rect(67.5, yy - 0.6, 31.7, 3.9, color=FIRST, fill=tint(FIRST), lw=1.2, z=0.5)
        c.text(68.4, yy + 1.35, name, size=BODY if n == 2 else SMALL + 0.5, weight="bold" if n == 2 else "normal", color=ink)
        for x0, v, color in ((85.6, float(value[0]), FIRST), (93.0, float(value[1]), TEAL)):
            c.ax.add_patch(Rectangle((x0, yy + 0.2), 3.2, 2.3, facecolor="#DFE2E6", edgecolor="none", zorder=2))
            c.ax.add_patch(Rectangle((x0, yy + 0.2), 3.2 * v, 2.3, facecolor=color, edgecolor="none", zorder=3))
            c.text(x0 + 3.6, yy + 1.35, f"{v:.1f}" if v else "0", size=SMALL + 0.5, weight="bold" if n == 2 else "normal")
    c.text(67.5, 23.1, "Sorting by executed gain puts every hit", size=SMALL)
    c.text(67.5, 24.9, "before every miss at all ten thresholds, in", size=SMALL)
    c.text(67.5, 26.7, "every image and at every budget (Theorem 1).", size=SMALL)

    c.line((1, 29.2), (99, 29.2))
    c.heading("d", "What changes in training, and nothing at inference", 1, 31.8)
    steps = [
        ("Admit", ["pairs above 0.001, at", "most 1000, and the", "host's positives"], RELEASED),
        ("Ladder graph", ["IoU, OKS or mask IoU", "against ten thresholds,", "sparse edges"], NETWORK),
        ("Project", ["valid target nearest", "the scores, coherent", "partners, certified gap"], TARGET),
        ("Effective target", ["one level per pair, one", "partner per box, two", "stated exceptions"], TARGET),
        ("Losses", ["cross-entropy to levels,", "sorting with memory,", "box loss and hinge"], LOSS),
        ("One-to-one head", ["the gradient reaches", "the neck as well,", "scaled by 0.1"], NETWORK),
    ]
    w = 14.6
    for n, (title, body, color) in enumerate(steps):
        x0 = 1 + n * 16.68
        c.box(x0, 34.6, w, 9.3, title, body, color=color)
        if n:
            c.arrow((x0 - 1.98, 39.2), (x0 - 0.15, 39.2))
    c.arrow((91.7, 44.1), (91.7, 48.4), (8.3, 48.4), (8.3, 44.2), dash=True, color=GREY)
    c.text(50, 47.0, "next iteration: new boxes, new scores, new target", size=SMALL, ha="center", color=GREY)
    return c


# -- mark ------------------------------------------------------------------------------------------------------------
def mark(c: Canvas, x, y, label, color) -> None:
    """Small disc that tells where an optional part touches the main path."""
    c.circle(x, y, 1.15, label, color=color, fill=color, ink="white", size=SMALL, z=7)


def architecture() -> Canvas:
    """The deployed graph, unchanged, and the training-only path beside it."""
    c = Canvas(66)
    c.zone(1, 1, 98, 22.4, "DEPLOYED GRAPH: AS RELEASED", color="#F1F5FB", ink=NETWORK)
    c.zone(1, 25.0, 98, 40.0, "TRAINING ONLY", color="#FBF6F3", ink=TARGET)

    # deployed graph
    c.box(2.4, 8.6, 9.6, 8.2, "Image", ["640 × 640 × 3"], color=RELEASED, align="center", top=2.9)
    c.arrow((12.2, 12.7), (14.6, 12.7))
    c.box(14.8, 8.6, 12.6, 8.2, "Backbone", ["and neck", "YOLO26-n"], color=NETWORK, align="center", top=2.2)
    c.arrow((27.6, 12.7), (30.2, 12.7), color=NETWORK)
    for (w, h, dx, dy), name in zip(((5.4, 6.2, 0, 0), (4.3, 4.8, 0.6, 7.3), (3.2, 3.3, 1.2, 13.2)), ("P3", "P4", "P5")):
        c.tensor(31.0 + dx, 4.6 + dy, w, h, depth=1.1, color=NETWORK, label=name)
    for y, text in ((7.4, "80 × 80 × 64"), (14.0, "40 × 40 × 128"), (19.2, "20 × 20 × 256")):
        c.text(38.2, y, text, size=SMALL, color=GREY)
        c.line((46.2, y), (47.0, y), color=NETWORK, lw=1.6, z=1.5)
    c.line((47.0, 7.4), (47.0, 19.2), color=NETWORK, lw=1.6, z=1.5)
    c.arrow((47.0, 7.4), (51.2, 7.4), color=NETWORK)
    c.arrow((47.0, 15.8), (51.2, 15.8), color=NETWORK)
    c.box(51.4, 4.2, 20.6, 6.4, "One-to-many head", ["and its losses, as released"], color=RELEASED)
    c.box(
        51.4,
        13.0,
        20.6,
        8.4,
        "One-to-one head",
        ["8400 anchors, each with a box", "$b_i$ and 80 class logits $z_{ic}$"],
        color=NETWORK,
        lw=2.0,
    )
    c.box(76.0, 13.0, 9.4, 8.4, "Top-$K$", ["by class", "probability"], color=RELEASED, align="center", top=2.0)
    c.arrow((72.2, 17.2), (75.8, 17.2))
    c.box(88.6, 13.0, 9.2, 8.4, "Boxes", ["no NMS"], color=RELEASED, align="center", top=2.7)
    c.arrow((85.6, 17.2), (88.4, 17.2))
    c.arrow((76.4, 5.6), (81.0, 5.6))
    c.text(82.0, 5.6, "forward", size=SMALL, color=GREY)
    c.arrow((76.4, 8.6), (81.0, 8.6), color=LOSS, dash=True)
    c.text(82.0, 8.6, "backward only", size=SMALL, color=LOSS)

    # training path
    c.arrow((63.4, 21.6), (63.4, 27.6), color=TARGET)
    c.label(63.4, 24.2, "detached boxes and scores", color=TARGET)
    c.box(
        51.4,
        27.8,
        20.6,
        8.6,
        "1  Admission",
        ["$E_t$: at most $M$ = 1000 pairs above", "0.001, and the host's positives $A_t$"],
        color=RELEASED,
    )
    c.box(
        76.0,
        27.8,
        21.8,
        8.6,
        "2  Feasibility, on the GPU",
        ["sim ≥ $u$ at ten thresholds, one", "batched kernel, sparse edges $E_u$"],
        color=NETWORK,
    )
    c.arrow((72.2, 32.1), (75.8, 32.1))
    c.arrow((86.9, 36.6), (86.9, 40.0), color=TARGET)
    c.box(
        62.6,
        40.2,
        35.2,
        11.2,
        "3  Matching target, on CPU threads",
        [
            "oracle under the current scores, then the nearest",
            "valid chain of bases with a certified gap $γ_C$;",
            "coherent matchings $µ_u$: level $T$, top partner $g^+$,",
            "support pairs $Σ$, free sets $Q_u$",
        ],
        color=TARGET,
        lw=2.0,
    )
    c.arrow((62.4, 45.8), (58.8, 45.8), color=TARGET)
    c.box(
        39.0,
        40.2,
        19.6,
        11.2,
        "4  Effective target",
        ["$T^{eff}$ on every pair: the", "projection, a kept host", "positive, or a resolved", "class conflict"],
        color=TARGET,
    )
    c.arrow((48.8, 51.6), (48.8, 55.0), color=LOSS)
    c.box(
        30.4,
        55.2,
        36.8,
        8.4,
        "5  Losses of the one-to-one head",
        [
            "cross-entropy to $T^{eff}$ and $λ$ · level sorting across images;",
            "box loss toward $g^+$ and a hinge on the support pairs $Σ$",
        ],
        color=LOSS,
        lw=2.0,
    )
    c.box(
        71.0,
        55.2,
        26.8,
        8.4,
        "Level memory",
        ["detached logits and levels of the", "last $Q$ = 8 iterations, per class"],
        color=LOSS,
        dash=True,
    )
    c.arrow((70.8, 59.4), (67.4, 59.4), color=LOSS)

    # backward path
    c.arrow((30.2, 59.4), (27.0, 59.4), (27.0, 36.8), (48.8, 36.8), (48.8, 19.4), (51.2, 19.4), color=LOSS, dash=True, lw=1.8)
    c.label(37.6, 36.8, "gradient into the head", color=LOSS)
    c.arrow((27.0, 37.6), (27.0, 33.4), color=LOSS, dash=True, lw=1.8)
    c.box(
        12.4,
        28.0,
        22.4,
        5.2,
        "",
        ["coupling: $\\tilde{x} = γx + (1−γ)\\,$sg$(x)$, $γ$ = 0.1"],
        color=LOSS,
        fill="white",
        dash=True,
        top=2.6,
        pad=0.8,
    )
    c.arrow((21.1, 27.8), (21.1, 17.0), color=LOSS, dash=True, lw=1.8)
    c.label(21.1, 24.2, "scaled by $γ$ into the neck", color=LOSS)

    # options
    c.box(
        2.4,
        38.0,
        21.4,
        11.2,
        "MOCS-2 (optional)",
        [
            "a second box and logit per",
            "anchor, regressed toward a",
            "free object of the primaries",
            "and scored on the joint list",
        ],
        color=SECOND,
    )
    c.box(
        2.4,
        52.4,
        21.4,
        11.2,
        "Stage D (optional)",
        ["a set scorer on RoI features", "teaches expected levels,", "mixed 1:1 with $T^{eff}$, then", "is discarded"],
        color=OPTIONAL,
    )
    mark(c, 23.8, 38.0, "2", SECOND)
    mark(c, 23.8, 52.4, "D", OPTIONAL)
    for x, y in ((72.0, 13.0), (97.8, 40.2), (67.2, 55.2)):
        mark(c, x, y, "2", SECOND)
    mark(c, 64.0, 55.2, "D", OPTIONAL)
    return c


# -- head ------------------------------------------------------------------------------------------------------------
def head() -> Canvas:
    """Layers of the one-to-one head, the coupling in front of it and the second hypothesis behind it."""
    c = Canvas(60)
    c.heading("a", "One level of the one-to-one head (P3 shown; P4 and P5 alike)", 1, 2.4)
    c.tensor(2.0, 13.4, 7.6, 9.0, depth=1.5, color=NETWORK, label="$x$")
    c.lines(1.6, 24.2, ["neck feature", "80 × 80 × 64"])
    c.arrow((11.4, 17.6), (14.2, 17.6), color=NETWORK)
    c.box(14.4, 12.4, 13.4, 10.4, "Coupling", ["forward: $\\tilde{x} = x$", "backward: $γ∇$", "$γ$ = 0.1"], color=LOSS, dash=True)
    c.arrow((28.0, 17.6), (30.4, 17.6), (30.4, 10.6), (32.8, 10.6), color=NETWORK)
    c.arrow((28.0, 17.6), (30.4, 17.6), (30.4, 25.4), (32.8, 25.4), color=NETWORK)

    c.text(33.0, 6.0, "box branch", size=SMALL, color=NETWORK, weight="bold")
    c.box(33.0, 7.4, 11.4, 6.4, "Conv 3 × 3", ["64 → 16"], color=NETWORK, align="center", top=2.1)
    c.arrow((44.6, 10.6), (46.4, 10.6), color=NETWORK)
    c.box(46.6, 7.4, 11.4, 6.4, "Conv 3 × 3", ["16 → 16"], color=NETWORK, align="center", top=2.1)
    c.text(33.0, 20.8, "class branch", size=SMALL, color=NETWORK, weight="bold")
    c.box(33.0, 22.2, 11.4, 6.4, "DW + 1 × 1", ["64 → 80"], color=NETWORK, align="center", top=2.1)
    c.arrow((44.6, 25.4), (46.4, 25.4), color=NETWORK)
    c.box(46.6, 22.2, 11.4, 6.4, "DW + 1 × 1", ["80 → 80"], color=NETWORK, align="center", top=2.1)

    for y, first, second, one, two in (
        (10.6, "16 → 4", "16 → 4", "box $b_i$", "box $b^{\\prime}_i$"), (25.4, "80 → 80", "80 → 80", "logits $z_{ic}$", "logits $z^{\\prime}_{ic}$"),
    ):  # fmt: skip
        c.arrow((58.2, y), (63.2, y), color=NETWORK)
        c.arrow((60.4, y), (60.4, y + 6.2), (63.2, y + 6.2), color=SECOND, dash=True)
        c.box(63.4, y - 2.4, 13.6, 4.8, "", [("1 × 1,  " + first, {"color": INK})], color=NETWORK, align="center", top=2.4)
        c.box(
            63.4,
            y + 3.8,
            13.6,
            4.8,
            "",
            [("1 × 1,  " + second, {"color": INK})],
            color=SECOND,
            align="center",
            dash=True,
            top=2.4,
        )
        c.arrow((77.2, y), (80.0, y), color=NETWORK)
        c.arrow((77.2, y + 6.2), (80.0, y + 6.2), color=SECOND, dash=True)
        c.text(80.4, y, one, size=BODY)
        c.text(80.4, y + 6.2, two, size=BODY, color=SECOND)
    c.text(88.8, 10.6, "primary", size=SMALL, color=NETWORK, weight="bold")
    c.text(88.8, 16.8, "MOCS-2 only", size=SMALL, color=SECOND, weight="bold")
    c.text(88.8, 25.4, "primary", size=SMALL, color=NETWORK, weight="bold")
    c.text(88.8, 31.6, "MOCS-2 only", size=SMALL, color=SECOND, weight="bold")
    c.lines(
        63.4,
        36.4,
        [
            "The second layers start as copies of the first and read the same",
            "hidden features: 3 × (68 + 6480) = 19,644 added parameters.",
        ],
        color=SECOND,
    )

    c.line((1, 40.4), (99, 40.4))
    c.heading("b", "What each branch reads and what flows back", 1, 43.0)
    columns = (
        ("", 2.0),
        ("one-to-one branch reads", 22.0),
        ("gradient into the neck", 47.0),
        ("hypotheses per anchor", 68.0),
        ("inference graph", 85.0),
    )
    for name, x in columns:
        c.text(x, 46.4, name, size=SMALL, color=GREY, weight="bold")
    rows = [
        ("released YOLO26", ["sg$(x)$", "none", "1", "released"], INK), ("MOCS", ["$γx + (1−γ)\\,$sg$(x)$", "$γ∇$, with $γ$ = 0.1", "1", "released"], FIRST),
        ("MOCS-2", ["$γx + (1−γ)\\,$sg$(x)$", "$γ∇$, with $γ$ = 0.1", "2", "+ one 1 × 1 per output"], SECOND),
    ]  # fmt: skip
    for n, (name, cells, ink) in enumerate(rows):
        y = 49.3 + 3.4 * n
        c.line((1.6, y - 1.7), (98.4, y - 1.7))
        c.text(columns[0][1], y, name, weight="bold", color=ink)
        for (_, x), value in zip(columns[1:], cells):
            c.text(x, y, value)
    return c


# -- training_step ---------------------------------------------------------------------------------------------------
def training_step() -> Canvas:
    """One iteration of the one-to-one branch: data, shapes, device and the code that runs."""
    c = Canvas(73)
    lanes = (
        ("GPU, forward and feasibility", 1.0, NETWORK, "#F1F5FB"), ("CPU threads, one job per image", 34.4, TARGET, "#FBF6F3"),
        ("GPU, losses and backward", 67.8, LOSS, "#F0F8F7"),
    )  # fmt: skip
    for name, x, ink, fill in lanes:
        c.zone(x, 1, 31.2, 71, name, color=fill, ink=ink)

    def code(x, y, text):
        c.text(x, y, text, size=SMALL - 0.6, color=GREY, family="DejaVu Sans Mono", ha="right", zorder=6)

    def step(x, y, h, title, body, color, module):
        c.box(x, y, 28.4, h, title, body, color=color, fill="white")
        code(x + 27.6, y + h - 1.15, module)

    x = 2.4
    step(
        x,
        4.6,
        10.4,
        "Forward pass",
        ["images 64 × 3 × 640 × 640", "logits $z$: 64 × 8400 × 80", "boxes $b$: 64 × 8400 × 4"],
        NETWORK,
        "yolo26/head.py",
    )
    step(
        x,
        17.6,
        10.4,
        "Host assignment",
        ["the released assigner, unchanged:", "positives $A_t$, partners, quality", "target $T^{host}$"],
        RELEASED,
        "RecordingAssigner",
    )
    step(
        x,
        30.6,
        12.0,
        "Admission",
        ["top 1000 pairs per image above", "0.001, union $A_t$: rows $(b, a, c)$;", "second hypotheses are capped", "separately"],
        NETWORK,
        "TargetBuilder._admit",
    )
    step(
        x,
        45.2,
        12.0,
        "Similarity",
        ["once per physical box, shared by its", "class pairs: hypotheses × objects;", "same class and valid object only"],
        NETWORK,
        "hosts/similarity.py",
    )
    step(
        x,
        59.8,
        10.6,
        "Sparse edges",
        ["rows (pair, object, similarity) at or", "above 0.50 (0.30 with a second", "hypothesis), moved to the host"],
        NETWORK,
        "hosts/builder.py",
    )
    for y in (15.2, 28.2, 42.8, 57.4):
        c.arrow((16.6, y), (16.6, y + 2.2), color=NETWORK)
    c.arrow((30.9, 65.1), (33.2, 65.1), (33.2, 9.8), (35.6, 9.8), color=TARGET)

    x = 35.8
    step(
        x,
        4.6,
        10.4,
        "Ladder graph",
        ["compressed rows with one depth", "0…10 per edge: feasible at threshold", "$u_j$ if and only if depth ≥ $j$"],
        TARGET,
        "SparseLadder",
    )
    step(
        x,
        17.6,
        14.6,
        "Compiled kernel",
        [
            "components at $u$ = 0.50, the oracle under",
            "the current scores, one matching carried",
            "down the thresholds, free sets, and four",
            "tests that prove the greedy chain optimal",
        ],
        TARGET,
        "native/kernel.cpp",
    )
    step(
        x,
        34.8,
        12.0,
        "Certified search",
        ["only for components that no test closes:", "presolve, root program, best-bound", "branching up to 200 nodes or 20 ms"],
        TARGET,
        "core/projection.py",
    )
    step(
        x,
        49.4,
        8.8,
        "Exceptions",
        ["kept host positives, class conflicts:", "$T^{eff}$, partners, support pairs"],
        TARGET,
        "core/effective.py",
    )
    c.box(
        x,
        60.8,
        28.4,
        9.6,
        "Destinations (MOCS-2)",
        ["reference chain of the primaries;", "free gate objects $g^{\\prime}(i)$"],
        color=SECOND,
        fill="white",
        dash=True,
    )
    code(x + 27.6, 69.25, "_destinations")
    for y in (15.2, 32.4, 47.0, 58.4):
        c.arrow((50.0, y), (50.0, y + 2.2), color=TARGET)
    c.arrow((64.4, 65.6), (66.6, 65.6), (66.6, 9.8), (69.0, 9.8), color=LOSS)

    x = 69.2
    step(
        x,
        4.6,
        12.0,
        "Batch targets",
        ["$T^{eff}$: 64 × 8400 × 80; index rows for", "regression $(b, a, g)$ and for support", "pairs $(b, a, j, g)$; mass $Z$"],
        LOSS,
        "BatchTargets",
    )
    step(
        x,
        19.2,
        10.4,
        "Classification",
        ["cross-entropy over all pairs, divided", "by $Z$, plus 0.2 × level sorting over", "positives, background and memory"],
        LOSS,
        "losses.py",
    )
    step(
        x,
        32.2,
        10.4,
        "Regression",
        ["host box loss toward $g^+(i)$, weighted", "by the level; hinge on $Σ(i)$; second", "boxes toward $g^{\\prime}(i)$"],
        LOSS,
        "yolo26/criterion.py",
    )
    step(
        x,
        45.2,
        8.8,
        "Memory update",
        ["detached logits, levels and classes of", "this batch replace the oldest of eight"],
        LOSS,
        "LevelMemory",
    )
    step(
        x,
        56.6,
        13.8,
        "Backward pass",
        [
            "the full gradient reaches the one-to-one",
            "head, a tenth of it the neck and the",
            "backbone; the one-to-many branch keeps",
            "its released loss and gradient",
        ],
        LOSS,
        "scale_gradient",
    )
    for y, h in ((16.8, 2.2), (29.8, 2.2), (42.8, 2.2), (54.2, 2.2)):
        c.arrow((83.4, y), (83.4, y + h), color=LOSS)
    return c


# -- oracle ----------------------------------------------------------------------------------------------------------
THREE = (OBJECT_A, OBJECT_B, OBJECT_H)


def oracle() -> Canvas:
    """Algorithm 1 as a flowchart, and its trace on three objects and five hypotheses."""
    c = Canvas(58)
    c.heading("a", "The oracle", 1, 2.4)
    x, w = 2.4, 33.0
    c.box(x, 5.0, w, 6.6, "Input", ["ladder graph of one image; order $τ$ of the hypotheses"], color=RELEASED)
    c.arrow((18.9, 11.8), (18.9, 13.8))
    c.box(x, 14.0, w, 6.6, "Ranks", ["$r_u(E)$: one maximum matching per threshold"], color=NETWORK)
    c.arrow((18.9, 20.8), (18.9, 23.0))
    diamond(c, 18.9, 26.6, 22.0, 7.0, "some $r_u(E)$ ≥ $t$ ?")
    c.arrow((18.9, 30.2), (18.9, 32.6), color=TARGET)
    c.text(19.8, 31.3, "yes", size=SMALL, color=TARGET)
    c.box(
        x,
        32.8,
        w,
        8.2,
        "Reverse search",
        ["at the highest such threshold $u_t$: the objects $Q$ from", "which an alternating path reaches a free object"],
        color=TARGET,
    )
    c.arrow((18.9, 41.2), (18.9, 43.2), color=TARGET)
    c.box(
        x,
        43.4,
        w,
        8.2,
        "Execute",
        [
            "the first hypothesis of $τ$ with a neighbour in $Q$ gains the",
            "level $Θ(u_t)$; augment every matching with $u$ ≤ $u_t$",
        ],
        color=TARGET,
    )
    c.arrow((18.9, 51.8), (18.9, 54.4), (0.9, 54.4), (0.9, 26.6), (7.7, 26.6), color=TARGET)
    c.label(10.4, 54.4, "$t ← t + 1$", color=TARGET)
    c.arrow((30.1, 26.6), (39.0, 26.6), (39.0, 47.6), (41.4, 47.6))
    c.text(32.0, 25.4, "no", size=SMALL, color=GREY)
    c.box(
        41.6,
        44.6,
        57.0,
        10.6,
        "Stop",
        [
            "every other hypothesis is dominated or background and gets level 0. Returned: the levels",
            "$T(i)$, one matching per threshold, and the free sets $Q_u(E)$: a hypothesis that does not exist",
            "yet is worth the weight of the thresholds at which it reaches a member of $Q_u(E)$.",
        ],
        color=RELEASED,
    )

    example = scenes.three_in_a_row()
    graph = example.graph(AP)
    result = run_oracle(graph, AP, convention(example.logits))
    family = coherent_matchings(graph, result.depth)
    names, objects = list(example.hypotheses), tuple(example.objects)

    c.heading("b", "Three objects, five hypotheses", 42, 2.4)
    left, scale = 45.4, 12.6
    for n, (name, color) in enumerate(zip(objects, THREE)):
        x0, _, x1, _ = map(float, example.objects[name])
        c.ax.add_patch(
            Rectangle((left + x0 * scale, 5.2 + 1.9 * n), (x1 - x0) * scale, 1.5, facecolor=tint(color), edgecolor=color, lw=1.4)
        )
        c.text(left + (x0 + x1) / 2 * scale, 5.95 + 1.9 * n, name, size=SMALL, color=color, weight="bold", ha="center")
    order = result.executed + [0, 4]
    for n, i in enumerate(order):
        x0, _, x1, _ = map(float, example.hypotheses[names[i]])
        y = 11.6 + 1.7 * n
        c.line((left + x0 * scale, y), (left + x1 * scale, y), color=FIRST if result.depth[i] else MUTED, lw=3.2)
        c.text(
            left + x0 * scale - 0.7, y, names[i], size=SMALL, color=FIRST if result.depth[i] else GREY, weight="bold", ha="right"
        )
        c.text(left + x1 * scale + 0.7, y, f"{example.scores[names[i]]:.1f}", size=SMALL, color=GREY)
    c.text(77.6, 5.9, "boxes of equal height,", size=SMALL, color=GREY)
    c.text(77.6, 7.7, "drawn by their extent in x", size=SMALL, color=GREY)
    c.text(77.6, 11.6, "hypotheses with their", size=SMALL, color=GREY)
    c.text(77.6, 13.4, "scores, which give $τ$:", size=SMALL, color=GREY)
    c.text(77.6, 15.2, "d, b, a, c, e", size=SMALL, color=INK)

    c.heading("c", "Its trajectory", 42, 22.4)
    x, y, w, h = 47.0, 26.6, 3.05, 3.0
    for j in range(10):
        c.text(x + (j + 0.5) * w, y - 1.1, STEPS[j], size=SMALL, color=GREY, ha="center")
    for name, xx in (("$t$", 44.9), ("gain", 79.6), ("what happens", 82.6)):
        c.text(xx, y - 1.1, name, size=SMALL, color=GREY, ha="left" if name == "what happens" else "center")
    remarks = {
        3: "first at 0.90", 2: "first at 0.85", 1: "c moves to C below 0.60", 0: "dominated by d", 4: "background",
    }  # fmt: skip
    for n, i in enumerate(order):
        yy = y + n * 3.2
        held = [int(m.of_hyp[i]) if m.of_hyp[i] >= 0 else None for m in family]
        ladder_row(c, x, yy, w, h, graph.depth[i], held, objects, THREE)
        ink = FIRST if result.depth[i] else GREY
        c.text(46.4, yy + h / 2, names[i], color=ink, weight="bold", ha="right")
        c.text(44.2, yy + h / 2, str(n + 1) if result.depth[i] else "–", ha="center", color=GREY)
        c.text(79.6, yy + h / 2, f"{result.levels[i]:.1f}" if result.depth[i] else "0", ha="center", weight="bold", color=ink)
        c.text(82.6, yy + h / 2, remarks[i], size=SMALL, color=INK if result.depth[i] else GREY)
    return c


# -- solver ----------------------------------------------------------------------------------------------------------
def solver() -> Canvas:
    """From one component to a valid target with a certified gap."""
    c = Canvas(56)
    c.heading("", "One component, closed by structure, by the root program or by branching", 2, 2.4)
    c.box(
        2.0,
        5.6,
        20.6,
        8.8,
        "Component $C$",
        ["hypotheses that can share an", "object at $u$ = 0.50, their", "objects, and the logits $z$"],
        color=RELEASED,
    )
    c.arrow((22.8, 10.0), (25.6, 10.0), color=TARGET)
    c.box(
        25.8,
        5.6,
        20.6,
        8.8,
        "Greedy chain $T^*$",
        ["the oracle under the current", "scores: valid, and the first", "incumbent"],
        color=TARGET,
    )
    c.arrow((46.6, 10.0), (49.4, 10.0), color=TARGET)
    c.box(
        49.6,
        5.6,
        24.6,
        10.8,
        "Four structural tests",
        ["one object;", "one run of equal levels;", "greedy bases that nest;", "a chain without any choice"],
        color=TARGET,
    )
    c.arrow((74.4, 9.2), (79.4, 9.2), color=LOSS)
    c.text(76.8, 7.8, "yes", size=SMALL, color=LOSS, ha="center")
    c.box(79.6, 5.6, 18.4, 7.2, "Exact", ["$T^*$ is the projection,", "$γ_C$ = 0"], color=LOSS)
    c.arrow((61.9, 16.6), (61.9, 20.2), color=TARGET)
    c.text(62.9, 18.4, "none of them", size=SMALL, color=TARGET)
    c.box(
        49.6,
        20.4,
        24.6,
        8.8,
        "Exchange presolve",
        ["drop a hypothesis that better", "scored, better placed ones", "already span at $u$ = 0.50"],
        color=TARGET,
    )
    c.arrow((49.4, 24.8), (46.6, 24.8), color=TARGET)
    c.box(
        15.6,
        20.4,
        30.8,
        12.8,
        "Component program",
        ["maximize $\\Sigma_j\\, ω_j\\, \\Sigma_i\\, z_i x_{ij}$ subject to"],
        color=NETWORK,
        ink=INK,
    )
    rows = (
        ("$\\Sigma_g\\, y_{igj} = x_{ij}$", "members are matched"), ("$\\Sigma_i\\, y_{igj} ≤ 1$", "objects are used once"),
        ("$\\Sigma_i\\, x_{ij} = r_j$", "every set is a basis"), ("$x_{i,j+1} ≤ x_{ij}$", "the bases are nested"),
    )  # fmt: skip
    for n, (formula, meaning) in enumerate(rows):
        c.text(17.6, 25.9 + 1.75 * n, formula, size=SMALL, zorder=5)
        c.text(28.0, 25.9 + 1.75 * n, meaning, size=SMALL, color=GREY, zorder=5)
    c.arrow((31.0, 33.4), (31.0, 36.0), color=TARGET)
    diamond(c, 31.0, 39.6, 18.0, 7.0, "integral ?", color=TARGET)
    c.arrow((40.2, 39.6), (79.4, 39.6), color=LOSS)
    c.text(42.0, 38.3, "yes", size=SMALL, color=LOSS)
    c.box(79.6, 36.0, 18.4, 7.2, "Exact", ["the chain read off $x$,", "$γ_C$ = 0"], color=LOSS)
    c.arrow((31.0, 43.2), (31.0, 46.4), color=TARGET)
    c.text(32.0, 44.8, "no", size=SMALL, color=TARGET)
    c.box(
        15.6,
        46.6,
        34.6,
        7.4,
        "Branch and bound",
        ["on the fractional $x_{ij}$ of largest $ω_j|z_i|$, best bound", "first; LP-order rounding supplies incumbents"],
        color=TARGET,
    )
    c.arrow((50.4, 50.3), (54.2, 50.3), color=TARGET)
    c.box(
        54.4,
        46.6,
        43.6,
        7.4,
        "Closed, or 200 nodes, or 20 ms",
        ["$\\tilde{T}$ is valid and $γ_C$ = largest validated open bound − $⟨\\tilde{T}, z⟩$"],
        color=LOSS,
    )
    c.arrow((88.8, 46.4), (88.8, 43.4), color=LOSS)
    c.text(87.8, 44.9, "closed", size=SMALL, color=LOSS, ha="right")

    c.zone(77.0, 15.2, 22.0, 18.4, "SHARE OF COMPONENTS, %", color=LIGHT)
    c.text(87.6, 19.4, "COCO", size=SMALL, color=GREY, ha="right")
    c.text(98.0, 19.4, "CrowdHuman", size=SMALL, color=GREY, ha="right")
    shares = (("structure", "90.5", "62.0"), ("nested", "8.6", "32.0"), ("root", "0.88", "5.7"), ("branching", "0.02", "0.3"))
    for n, (name, coco, crowd) in enumerate(shares):
        yy = 21.9 + 2.3 * n
        c.text(78.3, yy, name, size=SMALL)
        c.text(87.6, yy, coco, size=SMALL, ha="right", weight="bold")
        c.text(98.0, yy, crowd, size=SMALL, ha="right", weight="bold")
    c.text(78.3, 31.6, "reported in the paper, Table S8", size=SMALL - 0.6, color=GREY)
    return c


# -- effective -------------------------------------------------------------------------------------------------------
def effective() -> Canvas:
    """Algorithm S1 on one image with two classes, a kept host positive and a class conflict."""
    from mocs.core.effective import effective_target
    from mocs.core.target import matching_target
    from mocs.verify import EXACT, figure_four

    c = Canvas(56)
    pairs, graph, p = figure_four()
    oracle_target = matching_target(graph, AP, pairs.logit, options=EXACT)
    result = effective_target(pairs, oracle_target)
    strict = effective_target(pairs, oracle_target, strict=True).target
    family = coherent_matchings(graph, oracle_target.depth, convention(pairs.logit))
    names = ("d · person", "a · person", "b · person", "b · horse", "k · horse")
    objects = ("A", "B", "H")

    c.heading("a", "Admitted pairs, from the decoded scores to the effective target", 1, 2.4)
    x, w = 29.0, 3.0
    heads = ((1.6, "anchor · class", "left"), (13.4, "probability", "left"), (24.6, "host", "center"), (62.2, "$\\tilde{T}$", "center"),
             (71.6, "$T^{eff}$", "center"), (76.0, "why", "left"))  # fmt: skip
    for xx, name, ha in heads:
        c.text(xx, 6.6, name, size=SMALL, color=GREY, ha=ha)
    for j in range(10):
        c.text(x + (j + 0.5) * w, 6.6, STEPS[j], size=SMALL, color=GREY, ha="center")
    why = (
        "carrier of A at the lowest two steps",
        "exception 1: host positive, kept",
        "carrier: A on top, B below 0.60",
        "exception 2: b keeps person",
        "loses H to b · horse",
    )
    for n, name in enumerate(names):
        y = 8.6 + 3.9 * n
        c.line((1.4, y - 0.4), (98.6, y - 0.4))
        c.text(1.6, y + 1.5, name, weight="bold")
        c.ax.add_patch(Rectangle((13.4, y + 0.6), 7.0, 1.9, facecolor="#DFE2E6", edgecolor="none", zorder=2))
        c.ax.add_patch(Rectangle((13.4, y + 0.6), 7.0 * p[n], 1.9, facecolor="#7A8490", edgecolor="none", zorder=3))
        c.text(20.9, y + 1.5, f"{p[n]:.2f}", size=SMALL)
        c.text(
            24.6,
            y + 1.5,
            objects[pairs.host_partner[n]] if pairs.host[n] else "–",
            ha="center",
            color=THREE[pairs.host_partner[n]] if pairs.host[n] else MUTED,
            weight="bold",
        )
        held = [int(m.of_hyp[n]) if m.of_hyp[n] >= 0 else None for m in family]
        ladder_row(c, x, y, w, 3.0, graph.depth[n], held, objects, THREE)
        level, final = oracle_target.levels[n], result.target[n]
        c.text(
            62.2,
            y + 1.5,
            f"{level:.1f}" if level else "0",
            ha="center",
            weight="bold" if level else "normal",
            color=TARGET if level else MUTED,
        )
        c.arrow(
            (64.6, y + 1.5),
            (68.6, y + 1.5),
            color=TARGET if abs(level - final) < 1e-9 else SECOND,
            dash=abs(level - final) > 1e-9,
        )
        c.text(
            71.6,
            y + 1.5,
            f"{final:.3g}" if final else "0",
            ha="center",
            weight="bold" if final else "normal",
            color=(TARGET if abs(level - final) < 1e-9 else SECOND) if final else MUTED,
        )
        c.text(76.0, y + 1.5, why[n], size=SMALL, color=SECOND if abs(level - final) > 1e-9 else GREY)
    y = 8.6 + 3.9 * 5
    c.line((1.4, y - 0.4), (98.6, y - 0.4))
    c.text(
        1.6,
        y + 1.3,
        "The strict target drops exception 1: a · person gets "
        + f"{strict[1]:.0f}.  Cells: feasible objects per threshold, the matched one on its colour.",
        size=SMALL,
        color=GREY,
    )

    z = max(1.0, float(result.target.sum()))
    loss = -(result.target * np.log(p) + (1 - result.target) * np.log(1 - p)) / z
    c.heading("b", "What each pair contributes to the losses", 1, 33.6)
    ax = c.inset(13.4, 36.6, 34.0, 14.4)
    y_at = np.arange(5)
    ax.barh(y_at, loss, color=[LOSS if t > 0 else "#A9CFCC" for t in result.target], height=0.62)
    ax.set_yticks(y_at, names)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.1)
    ax.set_xlabel(f"cross-entropy over Z = {z:.3f} (nats)")
    for n, v in enumerate(loss):
        ax.text(v + 0.03, n, f"{v:.2f}", va="center", fontsize=SMALL)
    rows = [
        ("d · person", "box loss toward A, weight 0.2", INK), ("a · person", "the host's own box loss toward A, weight 0.905", SECOND),
        ("b · person", "box loss toward A, weight 0.9; hinge keeps IoU(b, B) above 0.57", INK), ("b · horse", "none: one regression term per box", GREY),
        ("k · horse", "none: no level", GREY),
    ]  # fmt: skip
    c.text(53.0, 35.8, "regression terms", size=SMALL, color=GREY)
    for n, (name, text, ink) in enumerate(rows):
        yy = 38.6 + 2.9 * n
        c.text(53.0, yy, name, size=SMALL, weight="bold", color=ink)
        c.text(63.6, yy, text, size=SMALL, color=ink)
    return c


# -- losses ----------------------------------------------------------------------------------------------------------
def losses() -> Canvas:
    """Which pair enters which loss term, the level memory, and the shape of the two classification terms."""
    c = Canvas(67)
    c.heading("a", "Which pair enters which term", 1, 2.4)
    columns = ((37.0, "cross-entropy"), (54.0, "level sorting"), (71.0, "box loss toward"), (89.0, "hinge"))
    for x, name in columns:
        c.text(x, 6.2, name, size=SMALL, color=LOSS, weight="bold", ha="center")
    rows = [
        ("carrier: executed by the target", ("level $T$", "ordered", "top partner $g^+$", "support pairs $Σ$"), INK),
        ("host positive kept by exception 1", ("host target", "ordered", "host partner", "–"), INK),
        ("second hypothesis (MOCS-2)", ("level in the joint list", "ordered", "free object $g^{\\prime}$", "–"), SECOND),
        ("dominated, background, conflict loser", ("0", "4 per positive, the best scored", "–", "–"), GREY),
        ("pair outside the admitted list", ("0", "–", "–", "–"), GREY),
    ]  # fmt: skip
    for n, (name, cells, ink) in enumerate(rows):
        y = 9.2 + 3.1 * n
        c.line((1.4, y - 1.55), (98.6, y - 1.55))
        c.text(1.8, y, name, color=ink, weight="bold", size=SMALL + 0.5)
        for (x, _), value in zip(columns, cells):
            c.text(x, y, value, size=SMALL, ha="center", color=MUTED if value == "–" else ink)
    c.line((1.4, 9.2 + 3.1 * 5 - 1.55), (98.6, 9.2 + 3.1 * 5 - 1.55))
    c.text(
        1.8,
        25.0,
        "Cross-entropy, box loss and hinge are divided by the target mass $Z$ of the batch. The sorting term averages over the positives and enters with weight $λ$ = 0.2.",
        size=SMALL,
        color=GREY,
    )

    c.heading("b", "Level memory", 1, 29.2)
    for n in range(8):
        shade = 0.25 + 0.75 * n / 7
        c.ax.add_patch(
            Rectangle(
                (2.4 + 3.5 * n, 33.0), 3.1, 7.0, facecolor=LOSS, alpha=0.22 * shade + 0.04, edgecolor=LOSS, lw=1.0, zorder=2
            )
        )
        c.text(3.95 + 3.5 * n, 36.5, f"$t−{8 - n}$", size=SMALL, ha="center", color=LOSS)
    c.box(32.0, 32.4, 9.6, 8.2, "batch $t$", ["64 images"], color=LOSS, align="center", top=2.9, lw=2.0)
    c.arrow((36.8, 40.8), (36.8, 43.8), (4.0, 43.8), (4.0, 40.4), color=LOSS, dash=True)
    c.label(20.4, 43.8, "the oldest entry leaves, the new one is detached", color=LOSS)
    c.lines(
        2.4,
        47.0,
        [
            "Every positive of batch $t$ is compared with the pairs of its",
            "class in the batch and in eight earlier ones, so with nine",
            "times as many images as the batch holds. Entries are",
            "constants: only logits of the batch receive a gradient.",
        ],
    )
    c.box(
        1.6,
        56.2,
        40.6,
        9.6,
        "Sorting error of a positive $i$",
        [
            "$\\Sigma_j\\, |T_i − T_j|\\, σ_κ(\\ldots) \\; / \\; \\Sigma_j\\, |T_i − T_j|$",
            "with $σ_κ(z_j − z_i)$ for every lower level $j$ and",
            "$σ_κ(z_i − z_j)$ for every higher level of the memory",
        ],
        color=LOSS,
        ink=INK,
        leading=1.6,
    )

    # computed curves
    c.heading("c", "Cross-entropy settles at the level", 46, 29.2)
    ax = c.inset(51.6, 33.4, 19.4, 27.0)
    q = np.linspace(0.005, 0.995, 400)
    for level, color in ((0.0, MUTED), (0.3, TEAL), (0.6, OBJECT_B), (1.0, FIRST)):
        value = -(level * np.log(q) + (1 - level) * np.log(1 - q))
        ax.plot(q, value, color=color)
        best = min(max(level, 0.005), 0.995)
        ax.plot(
            [level],
            [-(level * np.log(best) + (1 - level) * np.log(1 - best)) if 0 < level < 1 else 0],
            "o",
            color=color,
            ms=6,
            clip_on=False,
            zorder=5,
        )
    for level, xx, yy, color in (
        (0.0, 0.10, 0.31, GREY),
        (0.3, 0.30, 0.50, TEAL),
        (0.6, 0.73, 0.56, OBJECT_B),
        (1.0, 0.90, 0.31, FIRST),
    ):
        ax.text(xx, yy, f"$T$ = {level:g}", color=color, fontsize=SMALL, ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.4)
    ax.set_xlabel("score")
    ax.set_ylabel("cross-entropy (nats)")

    c.text(76.0, 29.2, "(d)", size=12.5, weight="bold")
    c.text(79.0, 29.2, "One pair of the sort", size=12.5, weight="bold")
    ax = c.inset(80.0, 33.4, 18.4, 27.0)
    gap = np.linspace(-3, 3, 400)
    step = 1 / (1 + np.exp(-gap / 0.5))
    ax.plot(gap, step, color=LOSS)
    ax.plot(gap, step * (1 - step) / 0.5, color=FIRST, ls=(0, (4, 2)))
    ax.axvline(0, color=RULE, lw=1.0, zorder=0)
    ax.text(1.15, 1.03, "error", color=LOSS, fontsize=SMALL)
    ax.text(0.9, 0.36, "gradient", color=FIRST, fontsize=SMALL)
    ax.text(-2.9, 0.62, "right\norder", color=GREY, fontsize=SMALL, va="center")
    ax.text(2.9, 0.62, "wrong\norder", color=GREY, fontsize=SMALL, va="center", ha="right")
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("logit of the lower level minus\nlogit of the higher one")
    return c


# -- second_hypothesis -----------------------------------------------------------------------------------------------
def second_hypothesis() -> Canvas:
    """MOCS-2: destinations from the primaries alone, levels from the joint list."""
    from mocs.core.graph import LadderGraph
    from mocs.core.second import destinations, reference_chain

    c = Canvas(66)
    c.heading("a", "Two candidate sets with two jobs", 1, 2.4)
    c.box(
        1.6,
        5.6,
        25.4,
        8.8,
        "Reference set $E^1$",
        ["the primaries: at most 1000 pairs", "above 0.001 and the host's", "positives"],
        color=NETWORK,
    )
    c.arrow((27.2, 10.0), (30.4, 10.0), color=TARGET)
    c.box(
        30.6,
        5.6,
        29.4,
        8.8,
        "Reference chain",
        ["oracle under the primaries' scores:", "partners $g^1(i)$ and the free sets", "$Q_u(E^1)$"],
        color=TARGET,
    )
    c.arrow((60.2, 10.0), (63.4, 10.0), color=SECOND)
    c.box(
        63.6,
        5.6,
        35.0,
        8.8,
        "Destination $g^{\\prime}(i)$",
        [
            "among the objects with IoU($b_i$, $g$) ≥ 0.3 other",
            "than $g^1(i)$: free at the highest threshold",
            "that offers one, then the most similar",
        ],
        color=SECOND,
    )
    c.box(
        1.6,
        18.0,
        25.4,
        8.8,
        "Second hypotheses $E^2$",
        [
            "their own cap of 1000 pairs;",
            "boxes $b^{\\prime}_i$ and logits $z^{\\prime}_{ic}$ on the",
            "features of the primaries",
        ],
        color=SECOND,
    )
    c.arrow((27.2, 22.4), (30.4, 22.4), color=SECOND)
    c.arrow((14.3, 14.6), (14.3, 16.2), (28.8, 16.2), (28.8, 20.6), (30.4, 20.6), color=NETWORK)
    c.box(
        30.6,
        18.0,
        29.4,
        8.8,
        "Enlarged set $E^1 ∪ E^2$",
        ["the projection labels both", "hypotheses of every anchor in", "one matching problem"],
        color=TARGET,
    )
    c.arrow((60.2, 22.4), (63.4, 22.4), color=LOSS)
    c.box(
        63.6,
        18.0,
        35.0,
        8.8,
        "Losses of the second hypothesis",
        [
            "logit: its executed gain in the enlarged set;",
            "box: host loss toward $g^{\\prime}(i)$ with weight 1, or",
            "none when the gate offers no object",
        ],
        color=LOSS,
    )
    c.arrow((81.1, 14.6), (81.1, 17.8), color=SECOND)

    c.line((1, 29.6), (99, 29.6))
    example = scenes.three_in_a_row()
    objects = tuple(example.objects)
    everything = example.graph(AP)
    similarity = example.similarity.astype(float)
    mine = np.array([3, 2])  # the primaries d and c
    primary = everything.subgraph(mine)
    chain = reference_chain(primary, AP, example.logits[mine])
    chosen = destinations(chain, similarity[mine], 0.3, "free")
    from mocs.scenes import iou_matrix

    coordinates = np.array([[float(v) for v in example.objects[o]] for o in objects])
    near = AP.depth(iou_matrix(coordinates, coordinates) + 1e-12)
    joint = LadderGraph(
        np.vstack([primary.depth, near[chosen]]), 10, np.vstack([similarity[mine], iou_matrix(coordinates, coordinates)[chosen]])
    )
    scores = np.concatenate([example.logits[mine], example.logits[mine] - 1.0])

    c.heading("b", "Two primaries on three objects", 1, 32.2)
    left, scale = 7.0, 13.0
    for n, (name, color) in enumerate(zip(objects, THREE)):
        x0, _, x1, _ = map(float, example.objects[name])
        c.ax.add_patch(
            Rectangle((left + x0 * scale, 36.6 + 2.4 * n), (x1 - x0) * scale, 1.9, facecolor=tint(color), edgecolor=color, lw=1.4)
        )
        c.text(left + (x0 + x1) / 2 * scale, 37.55 + 2.4 * n, name, size=SMALL, color=color, weight="bold", ha="center")
    for n, (i, name) in enumerate(zip(mine, ("d", "c"))):
        x0, _, x1, _ = map(float, list(example.hypotheses.values())[i])
        y = 46.0 + 5.2 * n
        c.line((left + x0 * scale, y), (left + x1 * scale, y), color=FIRST, lw=3.2)
        c.text(left + x0 * scale - 0.8, y, name, color=FIRST, weight="bold", ha="right")
        g0, _, g1, _ = coordinates[chosen[n]]
        c.line((left + g0 * scale, y + 2.2), (left + g1 * scale, y + 2.2), color=SECOND, lw=3.2)
        c.text(left + g1 * scale + 0.8, y + 2.2, f"{name}′ → {objects[chosen[n]]}", color=SECOND, weight="bold", size=SMALL)
        c.arrow((left + x1 * scale - 1.4, y + 0.3), (left + x1 * scale - 0.2, y + 1.9), color=SECOND, lw=1.2, scale=8)
    c.lines(
        1.8,
        57.4,
        [
            "C is reached only by c, and only up to 0.55.",
            "It is free above, so the second box of c goes",
            "there; that of d goes to B, free above 0.85.",
        ],
    )

    def table(letter, title, y, graph, names, inks, z):
        result = run_oracle(graph, AP, convention(z))
        family = coherent_matchings(graph, result.depth)
        c.heading(letter, title, 42, y)
        x, w = 48.0, 3.1
        for j in range(10):
            c.text(x + (j + 0.5) * w, y + 2.9, STEPS[j], size=SMALL, color=GREY, ha="center")
        c.text(82.4, y + 2.9, "level", size=SMALL, color=GREY, ha="center")
        for n, name in enumerate(names):
            yy = y + 4.2 + 2.9 * n
            held = [int(m.of_hyp[n]) if m.of_hyp[n] >= 0 else None for m in family]
            ladder_row(c, x, yy, w, 2.7, graph.depth[n], held, objects, THREE)
            c.text(x - 1.0, yy + 1.35, name, weight="bold", color=inks[n], ha="right")
            c.text(82.4, yy + 1.35, f"{result.levels[n]:.1f}" if result.depth[n] else "0", ha="center", weight="bold")
        yy = y + 4.2 + 2.9 * len(names) + 1.2
        c.text(x - 1.0, yy, "$r_u$", color=GREY, ha="right")
        for j in range(10):
            c.text(
                x + (j + 0.5) * w,
                yy,
                str(int(result.ranks[j])),
                ha="center",
                size=SMALL,
                weight="bold" if result.ranks[j] == 3 else "normal",
            )
        missing = 100 * (1 - float(np.dot(AP.omega, result.ranks)) / 3)
        c.text(86.6, yy, f"deficit {missing:.0f}%", size=SMALL, weight="bold")

    table("c", "The primaries alone", 32.2, primary, ("d", "c"), (FIRST, FIRST), example.logits[mine])
    table("d", "Once the second boxes arrive", 46.8, joint, ("d", "c", "d′", "c′"), (FIRST, FIRST, SECOND, SECOND), scores)
    return c


# -- hosts -----------------------------------------------------------------------------------------------------------
def hosts() -> Canvas:
    """Decoder-based hosts, what each host changes, and the optional stage D."""
    c = Canvas(76)
    c.heading("a", "Decoder-based detectors: the final layer only", 1, 2.4)
    c.box(1.6, 6.0, 15.0, 8.0, "Encoder", ["and query selection"], color=RELEASED)
    c.arrow((16.8, 10.0), (19.8, 10.0))
    c.box(20.0, 6.0, 20.6, 8.0, "Decoder layers 1 … L−1", ["host losses, denoising", "queries, as released"], color=RELEASED)
    c.arrow((40.8, 10.0), (43.8, 10.0))
    c.box(44.0, 6.0, 17.6, 8.0, "Final layer L", ["logits and boxes of the", "300 queries"], color=NETWORK, lw=2.0)
    c.arrow((61.8, 10.0), (66.0, 10.0), color=TARGET)
    c.box(
        66.2,
        6.0,
        32.4,
        8.0,
        "DecoderCriterion",
        ["Hungarian pairs become the host's positives;", "the target construction is unchanged"],
        color=TARGET,
    )
    c.arrow((82.4, 14.2), (82.4, 17.4), color=LOSS)
    c.box(
        44.0,
        17.6,
        54.6,
        7.6,
        "What it returns",
        [
            "classification: cross-entropy to $T^{eff}$ and level sorting; hinge on the support pairs;",
            "query–object pairs $(i, g^+(i))$ on which the host evaluates its own box losses",
        ],
        color=LOSS,
    )
    c.arrow((52.8, 17.4), (52.8, 14.2), color=LOSS, dash=True)
    c.lines(1.6, 18.8, ["The loss of these hosts already reaches the", "decoder, so there is no coupling to set."])

    c.heading("b", "What each host changes", 1, 29.4)
    columns = (
        (34.0, "union"),
        (43.6, "carrier\nregression"),
        (55.0, "pooled\nsorting"),
        (65.2, "gradient\ncoupling"),
        (76.4, "second\nhypothesis"),
        (88.6, "stage D"),
    )
    for x, name in columns:
        c.text(x, 33.4, name, size=SMALL, color=GREY, ha="center", linespacing=1.25)
    rows = [
        ("YOLO26 (boxes, keypoints, masks)", "11111 1", INK), ("D-FINE, DEIM", "111-1 1", INK),
        ("DINO, DDQ-DETR", "100-0 0", INK), ("Deformable-DETR, Iter-Deformable", "100-0 0", INK),
    ]  # fmt: skip
    for n, (name, flags, ink) in enumerate(rows):
        y = 37.6 + 3.0 * n
        c.line((1.4, y - 1.5), (98.6, y - 1.5))
        c.text(1.8, y, name, color=ink, weight="bold", size=SMALL + 0.5)
        for (x, _), flag in zip(columns, flags.replace(" ", "")):
            if flag == "1":
                c.circle(x, y, 0.8, color=TARGET, fill=TARGET)
            elif flag == "0":
                c.circle(x, y, 0.8, color=MUTED, fill="white", lw=1.2)
            else:
                c.text(x, y, "no detach", size=SMALL, color=GREY, ha="center")
    c.line((1.4, 37.6 + 12.0 - 1.5), (98.6, 37.6 + 12.0 - 1.5))
    c.text(
        1.8,
        49.8,
        "Filled: changed.  Open: as released. The classification target changes on every host; DINO, DDQ and Deformable-DETR take it as a substitution of the target alone.",
        size=SMALL,
        color=GREY,
    )

    c.heading("c", "Stage D, optional: evidence the head does not see", 1, 54.4)
    c.box(1.6, 58.0, 18.4, 8.6, "Frozen MOCS model", ["neck features and its", "top 100 pairs per image"], color=NETWORK)
    c.arrow((20.2, 62.3), (22.6, 62.3), color=OPTIONAL)
    c.box(22.8, 58.0, 21.4, 8.6, "RoI tokens", ["7 × 7 crops of three levels,", "geometry, logit, class: 256"], color=OPTIONAL)
    c.arrow((44.4, 62.3), (46.8, 62.3), color=OPTIONAL)
    c.box(47.0, 58.0, 21.0, 8.6, "Set transformer", ["two blocks over all", "hypotheses of an image"], color=OPTIONAL)
    c.arrow((68.2, 62.3), (70.6, 62.3), color=OPTIONAL)
    c.box(
        70.8,
        58.0,
        27.8,
        8.6,
        "Ten probabilities per box",
        ["one per threshold; expected level", "$\\Sigma_u\\, ω_u q_{iu}$"],
        color=OPTIONAL,
    )
    c.arrow((84.7, 66.8), (84.7, 70.6), (72.4, 70.6), color=OPTIONAL)
    c.box(
        22.8,
        68.6,
        49.4,
        4.6,
        "",
        ["the head trains on: ½ $T^{eff}_i$ + ½ $\\Sigma_u\\, ω_u q_{iu}$ for 10 epochs; the teacher is discarded"],
        color=LOSS,
        top=2.3,
    )
    return c


# -- code_map --------------------------------------------------------------------------------------------------------
def code_map() -> Canvas:
    """Modules of the package and who calls whom."""
    c = Canvas(60)

    def module(x, y, w, h, name, body, color, dash=False):
        c.box(
            x,
            y,
            w,
            h,
            "",
            [(name, {"color": INK, "family": "DejaVu Sans Mono", "size": SMALL}), *body],
            color=color,
            fill="white",
            dash=dash,
            top=1.6,
            leading=1.42,
        )

    h = 6.6
    c.zone(1, 1, 98, 11.0, "HOSTS  mocs/hosts", color="#F1F5FB", ink=NETWORK)
    module(2.4, 4.4, 25.0, h, "yolo26/head, install", ["second layers, coupling, class", "swap and its inverse"], NETWORK)
    module(28.4, 4.4, 22.0, h, "yolo26/criterion", ["effective target into the", "released losses"], NETWORK)
    module(51.4, 4.4, 22.4, h, "yolo26/trainer, teach", ["fine-tuning, logs, export;", "stage-D teacher"], NETWORK)
    module(74.8, 4.4, 22.8, h, "decoder", ["criterion for D-FINE, DEIM,", "DINO and relatives"], NETWORK)

    c.zone(1, 15.4, 48, 11.0, "TARGET BUILDER", color="#FBF6F3", ink=TARGET)
    module(2.4, 18.8, 22.0, h, "hosts/similarity", ["box IoU, OKS, mask IoU,", "batched, differentiable"], TARGET)
    module(25.4, 18.8, 22.2, h, "hosts/builder", ["admission, sparse edges,", "threads, index rows"], TARGET)
    c.zone(51, 15.4, 48, 11.0, "LOSSES AND RECIPE", color="#F0F8F7", ink=LOSS)
    module(52.4, 18.8, 14.2, h, "losses", ["levels, sorting,", "memory, hinge"], LOSS)
    module(67.6, 18.8, 14.2, h, "stage_d", ["RoI tokens, set", "scorer, mixing"], OPTIONAL)
    module(82.8, 18.8, 14.8, h, "config", ["one field per", "design choice"], LOSS)

    c.zone(1, 29.8, 98, 18.6, "MATCHING CORE  mocs/core, no detector and no geometry inside", color="#FBF6F3", ink=TARGET)
    top = (("profile, graph", ["thresholds and levels", "as rationals; ladder"]), ("matching, oracle", ["augmenting paths,", "Algorithm 1"]), ("chains", ["bases, coherent", "matchings, partners"]),
           ("projection, program", ["tests, presolve, root", "program, branching"]), ("certificate", ["replayable proofs and", "their own checker"]))  # fmt: skip
    bottom = (("effective", ["two exceptions,", "strict target"]), ("second", ["reference chain,", "routing rules"]), ("assignment", ["$A^*$, $A^♯$, expressible", "components"]),
              ("repair", ["class conflicts,", "exclusive repair"]), ("engine, native", ["compiled kernel and", "thread pool"]))  # fmt: skip
    for y, row in ((33.2, top), (40.6, bottom)):
        for n, (name, body) in enumerate(row):
            module(2.4 + 19.3 * n, y, 18.2, h, name, body, TARGET)

    c.zone(1, 51.8, 98, 7.2, "", color=LIGHT)
    tools = (
        ("evaluation", "official, exact, pedestrian AP"),
        ("diagnostics", "accounting, deficit, census"),
        ("data", "converters, lists, tables"),
        ("verify, stats", "checks against the paper"),
        ("cli", "python -m mocs …"),
    )
    for n, (name, body) in enumerate(tools):
        c.text(2.4 + 19.6 * n, 54.2, name, size=SMALL, family="DejaVu Sans Mono")
        c.text(2.4 + 19.6 * n, 56.6, body, size=SMALL, color=GREY)
    c.arrow((36.5, 12.2), (36.5, 15.2), color=GREY)
    c.arrow((60.0, 12.2), (60.0, 15.2), color=GREY)
    c.arrow((25.0, 26.6), (25.0, 29.6), color=GREY)
    c.arrow((50.0, 51.6), (50.0, 48.6), color=GREY)
    return c
