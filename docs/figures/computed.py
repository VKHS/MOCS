"""Figures computed by the package itself: every curve and number comes from running the code on the stated instance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from diagrams import AP, ladder_row
from matplotlib.patches import Polygon, Rectangle
from results import REPORTED
from style import (
    ALARM,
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
    RULE,
    SECOND,
    SMALL,
    TARGET,
    TEAL,
    Canvas,
    tint,
)

from mocs import scenes
from mocs.core.chains import coherent_matchings, enumerate_chains, objective
from mocs.core.oracle import convention, run_oracle
from mocs.core.projection import SolverOptions, project_component

EXACT = SolverOptions(time_cap=float("inf"))
MEASURED = Path(__file__).resolve().parents[2] / "validation"
"""Measurements made with this repository: synthetic crowds and the sharing census of COCO."""


# -- valid_targets ---------------------------------------------------------------------------------------------------
def valid_targets() -> Canvas:
    """The valid targets of three hypotheses, and the projection as a linear objective over them."""
    c = Canvas(50)
    example = scenes.greedy_misses()
    graph, z = example.graph(AP), example.logits
    p = np.array(list(example.scores.values()))
    chains = [d.copy() for d in enumerate_chains(graph)]
    greedy = run_oracle(graph, AP, convention(z)).depth
    nearest = project_component(graph, AP, z, options=EXACT).depth
    entropy = [float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).sum()) for t in (AP.level_of(d) for d in chains)]

    c.heading("a", "Three hypotheses, three valid targets", 1, 2.4)
    names = list(example.hypotheses)
    ax = c.inset(3.0, 7.0, 37.0, 31.0)
    ax.axis("off")
    ax.set_aspect("equal")
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # all level mass on a, on b, on d
    mass = float(AP.level_of(greedy).sum())
    place = lambda t: np.asarray(t) @ corners / mass  # noqa: E731
    ax.add_patch(Polygon(corners, closed=True, facecolor="#FAFAFB", edgecolor=RULE, lw=1.2, zorder=0))
    for name, at, dx, dy, ha in zip(names, corners, (-0.03, 0.03, 0.0), (-0.04, -0.04, 0.05), ("right", "left", "center")):
        ax.text(at[0] + dx, at[1] + dy, f"all mass\non {name}", ha=ha, va="center", fontsize=SMALL, color=GREY)
    grid = np.linspace(0, 1, 200)
    u, v = np.meshgrid(grid, grid * np.sqrt(3) / 2)
    d = v / (np.sqrt(3) / 2)
    b = u - 0.5 * d
    a = 1 - b - d
    value = np.where((a >= 0) & (b >= 0), (a * z[0] + b * z[1] + d * z[2]) * mass, np.nan)
    lines = ax.contour(u, v, value, levels=np.arange(0.3, 5.0, 0.4), colors=MUTED, linewidths=0.8, zorder=1)
    del lines
    points = np.array([place(AP.level_of(d)) for d in chains])
    ax.add_patch(Polygon(points, closed=True, facecolor=tint(TARGET), edgecolor=TARGET, lw=1.4, alpha=0.9, zorder=2))
    for depth, at in zip(chains, points):
        chosen, first = np.array_equal(depth, nearest), np.array_equal(depth, greedy)
        ax.plot(
            *at,
            "o",
            ms=11 if chosen else 9,
            mfc=TARGET if chosen else "white",
            mec=TARGET if chosen else (GREY if first else MUTED),
            mew=2,
            zorder=4,
        )
    start = np.array([0.36, 0.52])
    step = np.array([0.0, 0.17])
    ax.annotate("", start + step, start, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6})
    ax.text(start[0] - 0.02, start[1] + 0.08, "$⟨T, z⟩$ grows", fontsize=SMALL, ha="right", va="center")
    ax.annotate(
        "projection $T^♯$",
        points[[np.array_equal(d, nearest) for d in chains].index(True)],
        (0.98, 0.42),
        fontsize=BODY,
        color=TARGET,
        weight="bold",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": TARGET, "lw": 1.0, "shrinkB": 6},
    )
    ax.annotate(
        "greedy $T^*$",
        points[[np.array_equal(d, greedy) for d in chains].index(True)],
        (-0.03, 0.2),
        fontsize=BODY,
        color=GREY,
        weight="bold",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 1.0, "shrinkB": 6},
    )
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.1, 1.0)
    c.lines(
        2.0,
        41.4,
        [
            "Every valid target carries the same level mass, here 1.1, so they",
            "all lie on one plane, and cross-entropy is a linear objective on",
            "their hull. The grey lines join points of equal objective.",
        ],
    )

    c.heading("b", "The chain of bases behind each target", 46, 2.4)
    x, w = 50.6, 2.95
    for j in range(10):
        c.text(x + (j + 0.5) * w, 6.6, f".{50 + 5 * j}", size=SMALL, color=GREY, ha="center")
    for name, xx in (("$T$", 81.6), ("score", 86.6)):
        c.text(xx, 6.6, name, size=SMALL, color=GREY, ha="center")
    order = sorted(range(len(chains)), key=lambda n: (not np.array_equal(chains[n], greedy), entropy[n] < 5.5))
    titles = {True: ("projection $T^♯$", TARGET), False: ("valid, farther", GREY)}
    for row, n in enumerate(order):
        depth = chains[n]
        y = 8.6 + 11.6 * row
        chosen = np.array_equal(depth, nearest)
        title, ink = ("greedy $T^*$", GREY) if np.array_equal(depth, greedy) else titles[chosen]
        c.rect(
            46.0,
            y - 0.7,
            53.0,
            10.6,
            color=TARGET if chosen else RULE,
            fill=tint(TARGET) if chosen else "white",
            lw=1.6 if chosen else 1.0,
            z=0.4,
        )
        family = coherent_matchings(graph, depth, convention(z))
        for i, name in enumerate(names):
            yy = y + 3.1 * i
            held = [int(m.of_hyp[i]) if m.of_hyp[i] >= 0 else None for m in family]
            ladder_row(c, x, yy, w, 2.8, graph.depth[i], held)
            c.text(x - 1.2, yy + 1.4, name, weight="bold", ha="right", color=FIRST if depth[i] else GREY)
            c.text(
                81.6,
                yy + 1.4,
                f"{AP.levels[depth[i]]:.1f}" if depth[i] else "0",
                ha="center",
                weight="bold" if depth[i] else "normal",
            )
            c.text(86.6, yy + 1.4, f"{p[i]:.2f}", ha="center", color=GREY)
        c.text(89.8, y + 1.4, title, size=SMALL, color=ink, weight="bold")
        c.text(89.8, y + 4.4, f"$⟨T, z⟩$ = {objective(depth, z, AP.levels):.2f}", size=SMALL)
        c.text(89.8, y + 7.4, f"CE = {entropy[n]:.2f}", size=SMALL)
    c.lines(
        46.2,
        44.4,
        [
            "At 0.90 a and b compete for A. The greedy takes a, the higher score; then only b can join",
            "at 0.55, and d, the best score of all, never enters. Giving A to b lets d execute. The two",
            "targets differ on three hypotheses, the fewest possible (Proposition 11).",
        ],
    )
    return c


# -- partners --------------------------------------------------------------------------------------------------------
def partners() -> Canvas:
    """Why partners must come from one coherent family, and what the hinge protects."""
    c = Canvas(47)
    example = scenes.pair_and_ladder()
    graph = example.graph(AP)
    depth = run_oracle(graph, AP).depth
    family = coherent_matchings(graph, depth)

    c.heading("a", "Coherent matchings of the chain", 1, 2.4)
    x, y, w, h = 5.2, 7.4, 2.75, 3.3
    for j in range(10):
        c.text(x + (j + 0.5) * w, y - 1.1, f".{50 + 5 * j}", size=SMALL, color=GREY, ha="center")
    for i, (name, ink) in enumerate((("p", FIRST), ("q", TEAL))):
        held = [int(m.of_hyp[i]) if m.of_hyp[i] >= 0 else None for m in family]
        ladder_row(c, x, y + 3.6 * i, w, h, graph.depth[i], held)
        c.text(x - 1.0, y + 3.6 * i + h / 2, name, weight="bold", color=ink, ha="right")
    c.box(1.6, 16.4, 31.4, 7.0, "Top partner  $g^+(p)$ = A", ["the host's box loss pulls p toward A"], color=NETWORK)
    c.box(
        1.6,
        24.8,
        31.4,
        8.8,
        "Support pairs  $Σ(p)$ = {(.50, B), (.55, B), (.60, B)}",
        ["where the chain needs p to hold B, a hinge keeps", "IoU(p, B) at $u + m$ or above, $m$ = 0.02"],
        color=LOSS,
        title_size=BODY,
    )
    c.lines(
        1.8,
        36.0,
        [
            "A partner recorded when p entered the oracle would",
            "be A alone. Regressing onto it lets p drift off B, and",
            "q loses the level that p\u2019s move to B made possible.",
        ],
    )

    # p slides from its predicted box onto its top partner
    s = np.linspace(0, 1, 201)
    p0, a, b, q = (
        np.array([float(v) for v in t])
        for t in (example.hypotheses["p"], example.objects["A"], example.objects["B"], example.hypotheses["q"])
    )
    boxes = p0[None] * (1 - s[:, None]) + a[None] * s[:, None]
    to_a, to_b = (scenes.iou_matrix(boxes, t[None])[:, 0] for t in (a, b))
    level = []
    for box in boxes:
        pair = scenes.iou_matrix(np.stack([box, q]), np.stack([a, b]))
        from mocs.core.graph import LadderGraph

        level.append(run_oracle(LadderGraph.from_similarity(pair, AP), AP).levels[1])
    c.heading("b", "p regressed onto A", 38, 2.4)
    ax = c.inset(43.0, 6.4, 23.6, 33.0)
    ax.plot(s, to_a, color=OBJECT_A)
    ax.plot(s, to_b, color=OBJECT_B)
    ax.plot(s, level, color=TEAL, ls=(0, (4, 2)))
    ax.text(0.03, 0.905, "IoU(p, A)", color=OBJECT_A, fontsize=SMALL)
    ax.text(0.03, 0.635, "IoU(p, B)", color=OBJECT_B, fontsize=SMALL)
    ax.text(0.03, 0.33, "level of q", color=TEAL, fontsize=SMALL)
    ax.axhline(0.60, color=RULE, lw=1.0, zorder=0)
    ax.text(1.0, 0.606, "$u$ = 0.60", fontsize=SMALL, color=GREY, ha="right", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("share of the way from p to A")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    lost = s[np.argmax(np.array(level) < 0.25)]
    ax.annotate(
        f"at {lost:.2f} p leaves B\nand q falls to 0.2",
        (lost, 0.2),
        (0.42, 0.06),
        fontsize=SMALL,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.9},
    )

    c.heading("c", "Hinge on the support pairs", 70, 2.4)
    ax = c.inset(75.4, 6.4, 23.0, 33.0)
    iou = np.linspace(0.45, 0.72, 400)
    total = sum(0.1 * np.clip(u + 0.02 - iou, 0, None) for u in (0.50, 0.55, 0.60))
    ax.plot(iou, 1000 * total, color=LOSS)
    now = float(example.similarity[0, 1])
    here = 1000 * sum(0.1 * max(0.0, u + 0.02 - now) for u in (0.50, 0.55, 0.60))
    ax.plot([now], [here], "o", color=FIRST, ms=8, zorder=5)
    ax.annotate(
        f"p now: IoU {now:.3f}",
        (now, here),
        (0.457, 2.6),
        fontsize=SMALL,
        color=FIRST,
        arrowprops={"arrowstyle": "-", "color": FIRST, "lw": 0.9, "shrinkB": 5},
    )
    for u in (0.50, 0.55, 0.60):
        ax.plot([u, u], [0, 0.55], color=OBJECT_B, lw=1.4)
    ax.annotate(
        "zero from 0.62 on:\nB is safe at every\nsupport threshold",
        (0.66, 0.0),
        (0.717, 12.0),
        fontsize=SMALL,
        color=INK,
        ha="right",
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.9, "relpos": (0.4, 0)},
    )
    ax.set_xlim(0.45, 0.72)
    ax.set_ylim(0, 27)
    ax.set_xlabel("IoU(p, B)")
    ax.set_ylabel("hinge (× 0.001)")
    ax.set_xticks([0.45, 0.5, 0.55, 0.6, 0.65, 0.7])
    return c


# -- deficit ---------------------------------------------------------------------------------------------------------
def deficit() -> Canvas:
    """The candidate deficit: unreached objects, competition, and the edits that lower it."""
    from mocs.core.graph import LadderGraph
    from mocs.core.matching import maximum_matching
    from mocs.diagnostics.deficit import tight_set

    c = Canvas(65)
    c.heading("a", "One threshold: six objects, five hypotheses", 1, 2.4)
    # hypotheses 0 to 2 serve objects 0 and 1; hypotheses 3 and 4 are all that objects 2 to 4 have; nobody reaches object 5
    edges = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 3), (4, 4)]
    depth = np.zeros((5, 6), dtype=int)
    for i, g in edges:
        depth[i, g] = 1
    graph = LadderGraph(depth, 1)
    matching = maximum_matching(graph, 1)
    tight, excess = tight_set(graph, 1)
    reached = np.flatnonzero(depth.any(0))
    competing = [g for g in tight if g in reached]
    x_h, x_g = [5.0 + 6.4 * n for n in range(5)], [3.6 + 6.0 * n for n in range(6)]
    y_h, y_g = 8.4, 20.4
    low, high = min(competing), max(competing)
    c.rect(x_g[low] - 2.3, y_g - 2.6, x_g[high] - x_g[low] + 4.6, 5.2, color=ALARM, fill=tint(ALARM), lw=1.2, dash=True, z=0.5)
    c.rect(x_g[5] - 2.3, y_g - 2.6, 4.6, 5.2, color=GREY, fill=LIGHT, lw=1.2, dash=True, z=0.5)
    for i, g in edges:
        on = matching.of_hyp[i] == g
        c.line((x_h[i], y_h + 1.5), (x_g[g], y_g - 1.5), color=TARGET if on else RULE, lw=2.6 if on else 1.3, z=2 if on else 1)
    for n, x in enumerate(x_h):
        c.circle(x, y_h, 1.5, str(n + 1), color=FIRST, size=SMALL)
    for n, x in enumerate(x_g):
        c.square(x, y_g, 1.35, "ABCDEF"[n], color=INK, size=SMALL)
    c.text((x_g[low] + x_g[high]) / 2, 24.6, "three objects,", size=SMALL, color=ALARM, ha="center")
    c.text((x_g[low] + x_g[high]) / 2, 26.3, "two hypotheses", size=SMALL, color=ALARM, ha="center")
    c.text(x_g[5], 24.6, "unreached", size=SMALL, color=GREY, ha="center")
    rank = matching.size
    c.text(
        1.8,
        29.6,
        f"6 objects − rank {rank} = {6 - rank} missing = {6 - reached.size} geometric + {reached.size - rank} competition",
        weight="bold",
        size=BODY,
    )
    c.lines(
        1.8,
        32.0,
        [
            "The dashed sets form the free set $Q$: its size exceeds the number of",
            f"hypotheses that reach it by {excess}, the whole deficit. A new hypothesis raises",
            "the rank if and only if it reaches a member of $Q$.",
        ],
    )

    c.heading("b", "Two edits lower it", 1, 41.4)
    panels = (
        ("a hypothesis moves", (("a", (0, 1)), ("b", (2,)), ("c", (1,))), "c"),
        ("a hypothesis is added", (("a", (0, 1)), ("b", (2,)), ("c", (2,)), ("c′", (1,))), "c′"),
    )
    for k, (title, hyps, new) in enumerate(panels):
        left = 3.0 + 19.6 * k
        c.text(left - 1.2, 44.9, title, size=SMALL, color=GREY)
        xs, gs = [left + 1.0 + 4.0 * n for n in range(len(hyps))], [left + 1.6 + 4.6 * n for n in range(3)]
        for (name, near), x in zip(hyps, xs):
            ink = (SECOND if "′" in name else TARGET) if name == new else FIRST
            for g in near:
                c.line(
                    (x, 49.1), (gs[g], 54.4), color=ink if name == new else RULE, lw=2.2 if name == new else 1.3, dash=name == new
                )
            c.circle(x, 47.8, 1.3, name, color=ink, size=SMALL)
        for n, x in enumerate(gs):
            c.square(x, 55.6, 1.2, "123"[n], color=INK, size=SMALL)
    c.text(1.8, 58.6, "Before: b and c both reach only 3, and one object stays unmatched.", size=SMALL, color=GREY)

    data = json.loads((MEASURED / "synthetic_crowds.json").read_text())["edits"]
    sizes = [row["objects"] for row in data]
    c.heading("c", "Deficit of synthetic crowds recovered by one edit per anchor", 45, 2.4)
    ax = c.inset(51.0, 7.4, 47.4, 19.6)
    share = lambda key: np.array([100 * row[key] / row["deficit"] for row in data])  # noqa: E731
    bars = (("move", "best move of the primaries", "#B9BEC5"), ("place", "best second hypotheses", "#D9B6D4"),
            ("greedy", "greedy rule", "#A85A9F"), ("free", "free rule (MOCS-2)", SECOND))  # fmt: skip
    for k, (key, label, color) in enumerate(bars):
        ax.bar(np.arange(len(sizes)) + 0.2 * (k - 1.5), share(key), 0.185, color=color, label=label)
    ax.set_xticks(range(len(sizes)), [f"{n} objects\n{row['deficit']:.2f} missing" for n, row in zip(sizes, data)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("share of the deficit (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.47, -0.24), ncols=2, columnspacing=1.6, handlelength=1.1)
    c.text(
        45.2,
        37.6,
        f"{data[0]['scenes']} scenes per size, gate IoU 0.3, boxes placed exactly on their object.",
        size=SMALL,
        color=GREY,
    )
    c.text(45.2, 39.2, "A move may also sharpen a box on the object it already serves.", size=SMALL, color=GREY)

    c.heading("d", "How close the per-anchor rules come to the best placement", 45, 42.6)
    c.text(74.6, 45.8, "share of the best configuration (%)", size=SMALL, color=GREY)
    rows = (
        ("greedy", "greedy: marginal coverage, by score"),
        ("free", "free: MOCS-2"),
        ("unassigned", "unassigned by one matching"),
        ("nearest", "most similar gate object"),
    )
    for n, (key, label) in enumerate(rows):
        y = 48.4 + 2.6 * n
        values = [100 * row[key] / row["place"] for row in data]
        c.text(45.2, y, label, size=SMALL, weight="bold" if key == "free" else "normal", color=SECOND if key == "free" else INK)
        for k, v in enumerate(values):
            c.text(
                76.6 + 5.2 * k,
                y,
                f"{v:.0f}",
                size=SMALL,
                ha="center",
                weight="bold" if key == "free" else "normal",
                color=SECOND if key == "free" else INK,
            )
    for k, n in enumerate(sizes):
        c.text(76.6 + 5.2 * k, 58.6, f"n = {n}", size=SMALL, ha="center", color=GREY)
    differs, scenes = sum(row["free_differs_from_nearest"] for row in data), sum(row["scenes"] for row in data)
    c.lines(
        45.2,
        61.6,
        [
            f"Almost nothing competes in these scenes: the last three rules part in {differs} of {scenes}.",
            "Which rule trains best is open: every reported run of MOCS-2 uses the free rule.",
        ],
    )
    return c


# -- sharing ---------------------------------------------------------------------------------------------------------
def sharing() -> Canvas:
    """When two objects can share one hypothesis: boxes, masks, and the census of COCO."""
    from mocs.core.profile import Profile
    from mocs.diagnostics.census import box_iou, sharing_depth

    c = Canvas(48)
    c.heading("a", "The best shared box", 1, 2.4)
    left, scale, shift = 3.0, 15.0, 0.45
    for y, x0, color, name in ((7.0, 0.0, OBJECT_A, "A"), (7.0, shift, OBJECT_B, "B")):
        c.ax.add_patch(Rectangle((left + x0 * scale, y), scale, 15.0, facecolor=tint(color), edgecolor=color, lw=1.8, alpha=0.75))
        c.text(left + (x0 + (0.08 if name == "A" else 0.92)) * scale, y + 1.5, name, color=color, weight="bold", ha="center")
    c.ax.add_patch(
        Rectangle(
            (left + shift / 2 * scale, 7.5), scale, 14.0, fill=False, edgecolor=FIRST, lw=2.2, linestyle=(0, (4, 2)), zorder=5
        )
    )
    c.text(left + (shift / 2 + 0.5) * scale, 14.5, "b", color=FIRST, weight="bold", ha="center")
    j = (1 - shift) / (1 + shift)
    c.lines(
        1.8,
        25.4,
        [f"IoU(A, B) = {j:.2f}", ("IoU(b, A) = IoU(b, B) = " + f"{(1 - shift / 2) / (1 + shift / 2):.2f}", {"color": FIRST})],
    )
    c.lines(
        1.8,
        30.6,
        [
            "The sharing threshold $u^*(A, B)$ is the largest",
            "value that some box reaches on both objects.",
            "Only below it can A and B compete for one",
            "hypothesis, so it is read off annotations alone.",
        ],
    )

    c.heading("b", "Certified, against the bound", 34, 2.4)
    ax = c.inset(39.4, 6.8, 25.0, 31.0)
    fine = Profile.of(np.round(np.arange(0.50, 0.995, 0.01), 2))
    s = np.linspace(0.01, 0.66, 27)
    a = np.tile([0.0, 0.0, 1.0, 1.0], (s.size, 1))
    b = a + s[:, None] * np.array([1.0, 0.0, 1.0, 0.0])
    iou = box_iou(a, b)
    found = sharing_depth(a, b, fine)
    thresholds = np.concatenate([[0.49], fine.u])
    ax.fill_between([0, 1], [0.5, 1.0], 1.0, color=LIGHT, lw=0)
    ax.plot([0, 1], [0.5, 1.0], color=GREY, lw=1.4)
    ax.plot(iou, thresholds[found.certified], "o", ms=4.5, color=FIRST)
    ax.text(0.05, 0.94, "no box can:\n$u > (1 + \\mathrm{IoU})/2$", fontsize=SMALL, color=GREY, va="center")
    ax.text(0.60, 0.70, "$u^*$ of shifted\nequal boxes", fontsize=SMALL, color=FIRST, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("IoU(A, B)")
    ax.set_ylabel("sharing threshold $u^*$")
    c.text(34.2, 45.0, "Points: an exact witness exists and every", size=SMALL, color=GREY)
    c.text(34.2, 46.7, "higher step of 0.01 is excluded.", size=SMALL, color=GREY)

    c.heading("c", "Who can share: COCO val2017", 67, 2.4)
    ax = c.inset(73.0, 6.8, 25.4, 22.0)
    census = json.loads((MEASURED / "coco_val2017_census.json").read_text())
    values = 100 * np.array(census["shareable_objects_by_threshold"])
    ax.bar(range(10), values, 0.72, color=NETWORK)
    ax.set_xticks(range(10), [f".{50 + 5 * k}" for k in range(10)])
    ax.set_ylabel("share of objects (%)")
    ax.set_xlabel("threshold $u$")
    low, high = census["shareable_mass_percent"]
    ax.text(9.4, values.max() * 0.93, f"mean {low:.3f}%", ha="right", fontsize=BODY, weight="bold", color=NETWORK)
    c.lines(
        67.2,
        36.0,
        [
            f"{census['objects']:,} objects, {census['same_class_pairs']:,} same-class pairs,",
            "every one decided. Computed here from the",
            "annotation file; the paper prints 3.489 to 3.491%.",
        ],
    )
    return c


# -- self_consistency ------------------------------------------------------------------------------------------------
def self_consistency() -> Canvas:
    """Training toward the projection when the head cannot see which scene it is in (Proposition 5)."""
    c = Canvas(47)
    pa, pb, q = 0.6, 1.0, 0.4
    sigma = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    entropy = lambda x: -(x * np.log(np.maximum(x, 1e-300)) + (1 - x) * np.log(np.maximum(1 - x, 1e-300)))  # noqa: E731

    def pull(za, zb):
        """Mean target of the projection: b first gives (0, q Pb), a first gives (q Pa, q (Pb - Pa))."""
        first = za > zb
        return np.where(first, q * pa, 0.0) - sigma(za), np.where(first, q * (pb - pa), q * pb) - sigma(zb)

    c.heading("a", "Two orders, two fixed points", 1, 2.4)
    ax = c.inset(6.4, 6.4, 33.0, 33.0)
    grid = np.linspace(-4.6, 1.4, 26)
    za, zb = np.meshgrid(grid, grid)
    ua, ub = pull(za, zb)
    ax.fill_between([-4.6, 1.4], [-4.6, 1.4], [1.4, 1.4], color=tint(OBJECT_A), lw=0, zorder=0)
    ax.fill_between([-4.6, 1.4], [-4.6, -4.6], [-4.6, 1.4], color=tint(FIRST), lw=0, zorder=0)
    ax.streamplot(grid, grid, ua, ub, color="#8A929B", linewidth=0.7, density=0.9, arrowsize=0.8, zorder=1)
    ax.plot([-4.6, 1.4], [-4.6, 1.4], color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
    for start, ink in (((0.9, 0.5), FIRST), ((-0.2, -0.6), FIRST), ((0.4, 0.9), OBJECT_A), ((-0.9, -0.4), OBJECT_A)):
        path = [np.array(start, dtype=float)]
        for _ in range(9000):
            d = np.array([float(v) for v in pull(*path[-1])])
            path.append(path[-1] + 0.02 * d)
        path = np.array(path)
        inside = path[(path[:, 0] > -4.6)]
        ax.plot(inside[:, 0], inside[:, 1], color=ink, lw=2.2, zorder=3)
        ax.plot(*start, "o", ms=6, mfc="white", mec=ink, mew=1.8, zorder=4)
    end = np.log(np.array([q * pa, q * (pb - pa)]) / (1 - np.array([q * pa, q * (pb - pa)])))
    ax.plot(*end, "*", ms=15, color=FIRST, mec="white", mew=0.8, zorder=5)
    ax.annotate(
        "", (-4.55, np.log(0.4 / 0.6)), (-3.9, np.log(0.4 / 0.6)), arrowprops={"arrowstyle": "-|>", "color": OBJECT_A, "lw": 2.2}
    )
    plate = lambda ink: {"facecolor": tint(ink), "edgecolor": "none", "pad": 2.0}  # noqa: E731
    ax.text(end[0] + 0.15, end[1] - 0.45, "scores (0.24, 0.16)", fontsize=SMALL, color=FIRST, bbox=plate(FIRST), zorder=4)
    ax.text(-4.4, 0.02, "limit: scores (0, 0.40)", fontsize=SMALL, color=OBJECT_A, bbox=plate(OBJECT_A), zorder=2.5)
    ax.text(0.95, -3.9, "a before b", fontsize=SMALL, color=FIRST, ha="right", weight="bold", bbox=plate(FIRST), zorder=4)
    ax.text(-4.4, 1.0, "b before a", fontsize=SMALL, color=OBJECT_A, weight="bold", bbox=plate(OBJECT_A), zorder=4)
    ax.set_xlim(-4.6, 1.4)
    ax.set_ylim(-4.6, 1.4)
    ax.set_xlabel("logit of a")
    ax.set_ylabel("logit of b")

    c.heading("b", "The worse order costs more and covers less", 44, 2.4)
    loss = [float(entropy(np.array([q * pa, q * (pb - pa)])).sum()), float(entropy(np.array([0.0, q * pb])).sum())]
    rows = (("a before b", "stable", loss[0], q * pa, FIRST), ("b before a", "stable, and better", loss[1], q * pb, OBJECT_A))
    for name, x in (("order", 45.0), ("training loss (nats)", 63.0), ("coverage of the top box", 82.0)):
        c.text(x, 6.6, name, size=SMALL, color=GREY)
    for n, (name, status, value, cover, ink) in enumerate(rows):
        y = 10.0 + 5.4 * n
        c.line((44.4, y - 2.0), (99, y - 2.0))
        c.text(45.0, y, name, weight="bold", color=ink)
        c.text(45.0, y + 1.9, status, size=SMALL, color=GREY)
        c.text(63.0, y + 0.7, f"{value:.3f}", weight="bold")
        c.text(82.0, y + 0.7, f"{cover:.2f}", weight="bold")
    c.line((44.4, 18.8), (99, 18.8))
    c.lines(
        45.0,
        21.0,
        [
            "Setting: one object worth level 0.4, reached by b in every scene and by a in 60% of",
            "them; the head outputs one score for each and cannot tell the scenes apart.",
        ],
    )

    c.heading("c", "When the worse order is stable", 44, 27.6)
    ax = c.inset(49.6, 31.2, 26.0, 10.6)
    ratio = np.linspace(0, 1, 200)
    gap = entropy(q * ratio) + entropy(q * (1 - ratio)) - entropy(np.array(q))
    ax.axvspan(0.5, 1.0, color=tint(FIRST), lw=0)
    ax.plot(ratio, gap, color=INK)
    ax.plot(
        [pa / pb],
        [entropy(np.array(q * pa)) + entropy(np.array(q * (pb - pa))) - entropy(np.array(q))],
        "*",
        ms=13,
        color=FIRST,
        zorder=4,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("$P_a / P_b$")
    ax.set_ylabel("extra loss")
    c.lines(
        78.6,
        31.6,
        [
            "Left of ½ every trajectory",
            "ends with b first. Right of it",
            "both orders sustain themselves:",
            "the target rewards the order",
            "the head already has.",
        ],
    )
    return c


# -- controls --------------------------------------------------------------------------------------------------------
RECIPES = (
    ("control", "Released target"), ("ladder", "Quality ladder"), ("astar", "$\\mathbf{A}^*$"), ("sstar", "$\\mathbf{S}^*$"), ("projection", "Projection alone"),
    ("astar_full", "$\\mathbf{A}^*_{full}$"), ("asharp_full", "$\\mathbf{A}^♯_{full}$"), ("mocs_strict", "MOCS, strict"), ("mocs", "MOCS"),
    ("astar_full2", "$\\mathbf{A}^*_{full}$-2"), ("astar_full2_ref", "$\\mathbf{A}^*_{full}$-2 (ref)"), ("mocs2", "MOCS-2"),
)  # fmt: skip
"""File name under ``configs/recipe`` and the name used in the documentation."""


def controls() -> Canvas:
    """Which part every recipe file switches on, and what the targets say on two small scenes."""
    from mocs import scenes
    from mocs.config import MOCSConfig
    from mocs.core.assignment import assign, assignment_target
    from mocs.core.target import matching_target

    c = Canvas(76)
    c.heading("a", "Recipe files, read from configs/recipe", 1, 2.4)
    folder = Path(__file__).resolve().parents[2] / "configs" / "recipe"
    names = {"control": "released", "ladder": "ladder of the host's pair", "astar": "assignment, ties by score", "asharp": "assignment, nearest scores",
             "greedy": "chain of bases, greedy", "projection": "chain of bases, projected"}  # fmt: skip
    sorting = {"none": "–", "listmle": "ListMLE", "within_image": "tie-aware", "pooled": "pooled"}
    second = {"none": "–", "free": "free object", "assignment": "assigned object"}
    columns = (
        (16.5, "classification target"),
        (37.5, "union"),
        (44.0, "carrier\nboxes"),
        (51.0, "hinge"),
        (59.0, "sorting"),
        (67.5, "memory"),
        (75.5, "coupling"),
        (87.5, "second hypothesis"),
    )
    for x, name in columns:
        c.text(x, 7.0, name, size=SMALL, color=GREY, ha="left" if x == 16.5 else "center", linespacing=1.2)
    for n, (stem, label) in enumerate(RECIPES):
        y, r = 10.6 + 2.72 * n, MOCSConfig.load(folder / f"{stem}.yaml")
        ink = {"mocs": TARGET, "mocs2": SECOND}.get(stem, INK)
        c.line((1.4, y - 1.36), (98.6, y - 1.36))
        c.text(1.8, y, label, weight="bold", color=ink)
        c.text(16.5, y, names[r.target], size=SMALL, color=ink)
        for x, on in ((37.5, r.union), (44.0, r.regress_carriers), (51.0, r.hinge_weight > 0)):
            on = on and r.target not in ("control", "ladder")
            c.circle(x, y, 0.72, color=ink if on else MUTED, fill=ink if on else "white", lw=1.2)
        released = r.target == "control"
        c.text(59.0, y, "–" if released else sorting[r.sorting], size=SMALL, ha="center", color=MUTED if released else ink)
        pooled = r.sorting == "pooled" and not released
        c.text(67.5, y, f"{r.memory} batches" if pooled else "–", size=SMALL, ha="center", color=ink if pooled else MUTED)
        c.text(75.5, y, f"γ = {r.gamma:g}", size=SMALL, ha="center", color=ink if r.gamma else MUTED)
        c.text(87.5, y, second[r.second], size=SMALL, ha="center", color=ink if r.has_second else MUTED)
    bottom = 10.6 + 2.72 * len(RECIPES) - 1.36
    c.line((1.4, bottom), (98.6, bottom))

    def level_table(letter, title, x, example, note):
        similarity = example.similarity.astype(float)
        graph, z = example.graph(AP), example.logits
        p = np.array([example.scores[name] for name in example.hypotheses])
        owner, metric, released = similarity.argmax(1), np.sqrt(p)[:, None] * similarity**6, np.zeros(p.size)
        ladder = np.zeros(p.size)
        for g in range(similarity.shape[1]):  # the host's one-to-one assignment: best alignment among its own anchors
            mine = np.flatnonzero((owner == g) & (similarity[:, g] > 0))
            if mine.size:
                i = mine[metric[mine, g].argmax()]
                released[i], ladder[i] = similarity[i, g], graph.depth[i, g] / 10
        targets = (
            ("released", released), ("ladder", ladder),
            ("$A^*$", assignment_target(graph, AP, assign(graph, AP, z, "astar")).levels),
            ("$A^♯$", assignment_target(graph, AP, assign(graph, AP, z, "asharp")).levels),
            ("$S^*$", matching_target(graph, AP, z, generator="greedy").levels), ("$T^♯$", matching_target(graph, AP, z).levels),
        )  # fmt: skip
        c.heading(letter, title, x, 47.6)
        w, h, left, order = 5.4, 2.7, x + 12.0, np.argsort(-p, kind="stable")
        c.text(x + 5.0, 51.4, "score", size=SMALL, color=GREY, ha="center")
        for k, (name, _) in enumerate(targets):
            c.text(
                left + (k + 0.5) * w,
                51.4,
                name,
                size=SMALL,
                color=TARGET if k == 5 else GREY,
                weight="bold" if k == 5 else "normal",
                ha="center",
            )
        for row, i in enumerate(order):
            y = 53.2 + h * row
            c.text(x + 0.9, y + h / 2, list(example.hypotheses)[i], weight="bold", color=FIRST)
            c.text(x + 5.0, y + h / 2, f"{p[i]:.2f}", size=SMALL, ha="center")
            for k, (_, levels) in enumerate(targets):
                v = float(levels[i])
                c.ax.add_patch(
                    Rectangle(
                        (left + k * w + 0.12, y + 0.12),
                        w - 0.24,
                        h - 0.24,
                        facecolor=FIRST if v else "#E9EBEE",
                        alpha=0.10 + 0.34 * v if v else 1,
                        lw=0,
                        zorder=2,
                    )
                )
                c.text(
                    left + (k + 0.5) * w,
                    y + h / 2,
                    (f"{v:.2f}" if k == 0 else f"{v:.1f}") if v else "0",
                    size=SMALL,
                    ha="center",
                    color=INK if v else MUTED,
                    zorder=4,
                )
        y = 53.2 + h * order.size + 1.4
        c.text(x + 0.9, y, "sum of levels", size=SMALL, color=GREY)
        for k, (_, levels) in enumerate(targets):
            c.text(left + (k + 0.5) * w, y, f"{levels.sum():.1f}" if k else "", size=SMALL, ha="center", weight="bold")
        c.lines(x + 0.9, y + 2.8, note)

    level_table(
        "b",
        "Three persons in a row",
        1,
        scenes.three_in_a_row(),
        [
            "Coverage is 1.9, and chains of bases reach it: c serves C at .50 and",
            ".55 and B above. With one object per hypothesis the best sum is 1.7.",
        ],
    )
    level_table(
        "c",
        "Two persons, one confident miss",
        51,
        scenes.greedy_misses(),
        [
            "All four sums equal the coverage 1.1. The score 0.99 of d",
            "makes the chain that gives d level 0.2 the nearest one;",
            "taking hypotheses by score at every threshold misses it.",
        ],
    )
    return c


# -- diagnostics -----------------------------------------------------------------------------------------------------
def diagnostics() -> Canvas:
    """What ``python -m mocs diagnose`` measures, on a real list of the released detector."""
    c = Canvas(55)
    data = json.loads((MEASURED / "coco128_released_yolo26n.json").read_text())["diagnose"]
    shares = data["accounting"]["shares"]
    c.heading("a", "Where the gap to the oracle goes", 1, 2.4)
    ax = c.inset(6.4, 6.4, 50.0, 27.0)
    names = {"B": "background behind objects", "D": "duplicates behind carriers", "Q": "order by quality", "M": "allocation in components",
             "R": "order within a class", "X": "order within an image", "C": "order across images"}  # fmt: skip
    level = data["accounting"]["native"]
    ax.bar(0, level, 0.62, color=GREY)
    ax.text(0, level + 0.35, f"{level:.1f}", ha="center", fontsize=BODY, weight="bold")
    inks = {"B": OBJECT_A, "D": OBJECT_A, "Q": OBJECT_A, "M": FIRST, "R": TEAL, "X": TEAL, "C": TEAL}
    for n, (key, value) in enumerate(shares.items(), start=1):
        ax.bar(n, max(value, 0.06), 0.62, bottom=level, color=inks[key])
        ax.plot([n - 0.69, n + 0.31], [level, level], color=GREY, lw=0.8)
        ax.text(n, level + value + 0.35, f"+{value:.2f}", ha="center", fontsize=SMALL, color=inks[key], weight="bold")
        level += value
    ax.bar(8, level, 0.62, color=INK)
    ax.text(8, level + 0.35, f"{level:.1f}", ha="center", fontsize=BODY, weight="bold")
    ax.set_xticks(range(9), ["list", *names, "oracle"], fontsize=BODY)
    ax.set_ylim(44, 69)
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylabel("AP, 100 per image")
    ax.tick_params(axis="x", length=0)
    for n, (key, name) in enumerate(names.items()):
        x, y = 6.6 + 25.6 * (n // 4), 37.0 + 1.7 * (n % 4)
        c.text(x, y, key, size=SMALL, color=inks[key], weight="bold")
        c.text(x + 1.6, y, name, size=SMALL, color=GREY)
    c.text(32.2, 42.1, "The axis starts at 44 AP.", size=SMALL, color=GREY)

    c.heading("b", "What no ranking can reach", 61, 2.4)
    ax = c.inset(67.0, 6.4, 31.4, 15.4)
    geometric, competition = (np.array(data["deficit"][f"{k}_by_threshold"]) for k in ("geometric", "competition"))
    ax.bar(range(10), geometric, 0.72, color=MUTED, label="geometric")
    ax.bar(range(10), competition, 0.72, bottom=geometric, color=ALARM, label="competition")
    ax.set_xticks(range(10), [f".{50 + 5 * k}" for k in range(10)])
    ax.set_ylabel("unmatched (%)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("threshold")
    ax.legend(loc="upper left", handlelength=1.1)
    ax = c.inset(67.0, 27.8, 31.4, 11.0)
    budgets = data["deficit"]["by_budget"]
    ax.plot(range(len(budgets)), list(budgets.values()), "o-", color=GREY, ms=5)
    for n, v in enumerate(budgets.values()):
        ax.text(n + 0.06, v + 5, f"{v:.0f}", fontsize=SMALL, color=INK)
    ax.set_xticks(range(len(budgets)), list(budgets))
    ax.set_ylim(20, 104)
    ax.set_xlim(-0.25, len(budgets) - 0.6)
    ax.set_ylabel("deficit (%)")
    ax.set_xlabel("hypotheses kept per image")

    c.line((1, 44.6), (99, 44.6))
    c.text(1.8, 47.2, "Same list, other instruments", weight="bold")
    head, deficit_ = data["headroom"], data["deficit"]
    items = (("headroom of the matching target over one object", f"≤ {head['upper_bound']:.2f} AP"), ("mass outside expressible components", f"{head['non_expressible_mass']:.2f}%"),
             ("wedge share of the predictions", f"{data['wedge_share']:.1f}%"), ("candidate deficit", f"{deficit_['total']:.1f}%"))  # fmt: skip
    for n, (name, value) in enumerate(items):
        x, y = 1.8 + 49.0 * (n % 2), 49.8 + 2.0 * (n // 2)
        c.text(x, y, name, size=SMALL, color=GREY)
        c.text(x + 39.0, y, value, size=SMALL, weight="bold", ha="right")
    c.text(
        1.8,
        54.0,
        "Released YOLO26-n on COCO128, 128 of its training images: an example of the tools, not an evaluation.",
        size=SMALL,
        color=GREY,
    )
    return c


# -- cost ------------------------------------------------------------------------------------------------------------
def cost() -> Canvas:
    """Labelling time measured here, how components close, and the training cost reported in the paper."""
    c = Canvas(47)
    data = json.loads((MEASURED / "synthetic_crowds.json").read_text())["times"]
    x = np.arange(len(data))
    ticks = [f"{row['objects']}\n{row['hypotheses']}" for row in data]
    c.heading("a", "Time per image, measured here", 1, 2.4)
    ax = c.inset(7.0, 6.6, 24.0, 28.0)
    whole, kernel = np.array([row["target_ms"] for row in data]), np.array([row["kernel_ms"] for row in data])
    ax.plot(x, whole, "o-", color=FIRST, ms=5)
    ax.plot(x, kernel, "s-", color=TEAL, ms=5)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 400)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.set_xticks(x, ticks)
    ax.set_xlim(-0.4, len(x) - 0.6)
    ax.set_ylabel("milliseconds")
    ax.text(2.2, 15, "certified projection", color=FIRST, fontsize=SMALL)
    ax.text(1.3, 0.13, "compiled greedy oracle", color=TEAL, fontsize=SMALL)
    c.text(7.0, 41.6, "objects over hypotheses; one core, 20 crowds", size=SMALL, color=GREY)
    c.text(7.0, 43.3, "of density three per point", size=SMALL, color=GREY)

    c.heading("b", "How components close", 35, 2.4)
    ax = c.inset(39.6, 6.6, 24.0, 28.0)
    kinds = (
        ("structure", ("one_object", "forced", "one_run"), "#C9CDD2"),
        ("nested bases", ("nested",), "#8FB7E8"),
        ("root program", ("root",), OBJECT_A),
        ("branching", ("branched",), INK),
    )
    base = np.zeros(len(data))
    for name, keys, color in kinds:
        value = np.array([100 * sum(row["closed_by"].get(k, 0) for k in keys) / sum(row["closed_by"].values()) for row in data])
        ax.bar(x, value, 0.7, bottom=base, color=color, label=name)
        base += value
    ax.set_xticks(x, ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("components (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.18), ncols=2, columnspacing=1.2, handlelength=1.1)
    gap = max(row["largest_gap"] for row in data)
    c.text(39.6, 45.2, f"largest certified gap: {gap:g} nats", size=SMALL, color=GREY)

    c.heading("c", "Training time added, reported", 68, 2.4)
    ax = c.inset(73.6, 6.6, 24.8, 28.0)
    rows = {row[0]: row[1:] for row in REPORTED["cost"]["rows"]}
    series = (("$A^*_{full}$, reported run", "wall-clock added by A*_full, reported (%)", "#D5D8DC"), ("MOCS, reported run", "wall-clock added, reported (%)", FIRST),
              ("$A^*_{full}$, pipelined", "wall-clock added by A*_full, pipelined (%)", "#D5D8DC"), ("MOCS, pipelined", "wall-clock added, pipelined (%)", FIRST))  # fmt: skip
    for k, (label, key, color) in enumerate(series):
        at = np.arange(3) + 0.2 * (k - 1.5)
        bars = ax.bar(at, rows[key], 0.185, color=color, label=label, hatch="////" if k > 1 else None, edgecolor="white", lw=0)
        for bar, v in zip(bars, rows[key]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:g}", ha="center", fontsize=SMALL)
    ax.set_xticks(range(3), ["COCO", "CrowdHuman", "SKU-110K"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("wall-clock time added (%)")
    ax.set_ylim(0, 40)
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, -0.11), ncols=2, columnspacing=1.0, handlelength=1.1)
    c.text(73.6, 45.2, "values of the paper; not measured here", size=SMALL, color=GREY)
    return c
