"""Figures of the values reported in the paper (``mocs/data/reported.json``). Nothing here was measured by this repository."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from style import ALARM, BODY, FIRST, GREY, INK, MUTED, OBJECT_B, RULE, SECOND, SMALL, TEAL, Canvas

REPORTED = json.loads((Path(__file__).resolve().parents[2] / "mocs" / "data" / "reported.json").read_text())


def _seed_rows(ax, rows, dataset, xlim, reference=None):
    """One row per method: the five seeds as dots, their mean and its 95% interval."""
    seeds = REPORTED["seeds"]["values"][dataset]
    for y, (key, _, ink, _) in enumerate(rows):
        values = np.array(seeds[key], dtype=float)
        mean, half = values.mean(), stats.t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)
        ax.plot([mean - half, mean + half], [y, y], color=ink, lw=5, alpha=0.28, solid_capstyle="butt")
        ax.plot(values, np.full(values.size, y) + np.linspace(-0.16, 0.16, values.size), ".", color=ink, ms=5, alpha=0.75)
        ax.plot([mean, mean], [y - 0.30, y + 0.30], color=ink, lw=2.4)
    if reference is not None:
        ax.axvline(np.mean(seeds[reference]), color=RULE, lw=1.0, zorder=0)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(*xlim)
    ax.set_yticks(range(len(rows)), [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def results_boxes() -> Canvas:
    """Boxes: every method on YOLO26-n with its seeds, and all hosts."""
    c = Canvas(76)
    c.heading("a", "YOLO26-n, five seeds per method", 1, 2.4)
    rows = (
        ("Y-n control", "released target", GREY, ""), ("Y-n quality ladder", "quality ladder", GREY, ""), ("Y-n A*", "$A^*$, assignment", OBJECT_B, ""),
        ("Y-n S*", "$S^*$, matching", FIRST, ""), ("Y-n T# ListMLE", "$T^♯$, projection", FIRST, ""), ("Y-n A*full", "$A^*_{full}$", OBJECT_B, ""),
        ("Y-n A#full", "$A^♯_{full}$", OBJECT_B, ""), ("Y-n MOCS strict", "MOCS, strict", FIRST, ""), ("Y-n MOCS", "MOCS", FIRST, "bold"),
        ("Y-n A*full-2", "$A^*_{full}$-2", OBJECT_B, ""), ("Y-n MOCS-2", "MOCS-2", SECOND, "bold"),
    )  # fmt: skip
    top, height = 9.2, 30.0
    for n, (_, label, ink, weight) in enumerate(rows):
        y = top + height * (n + 0.6) / (len(rows) + 0.2)
        c.text(1.8, y, label, size=BODY, color=ink if ink != GREY else INK, weight=weight or "normal")
        for x, dataset in ((54.0, "crowdhuman"), (96.6, "coco")):
            c.text(
                x,
                y,
                f"{REPORTED['seeds']['printed_mean'][dataset][rows[n][0]]:.2f}",
                size=SMALL,
                ha="right",
                weight=weight or "normal",
            )
    for x, name in ((16.6, "CrowdHuman, AP"), (59.0, "COCO, AP")):
        c.text(x, 6.8, name, size=BODY, color=GREY)
    ax = c.inset(16.6, top, 32.4, height)
    _seed_rows(ax, rows, "crowdhuman", (44.6, 50.8), "Y-n MOCS")
    ax = c.inset(59.0, top, 33.0, height)
    _seed_rows(ax, rows, "coco", (40.25, 41.35), "Y-n MOCS")
    c.text(
        1.8,
        44.8,
        "Dots are seeds, the tick is their mean, the bar is the 95% interval of the mean over five seeds.",
        size=SMALL,
        color=GREY,
    )

    c.heading("b", "All hosts: gain over the released target of the same schedule", 1, 49.2)
    table = {}
    for host, method, coco, _, _, crowd, *_ in REPORTED["boxes"]["rows"]:
        table.setdefault(host, {})["control" if method.endswith("(control)") else method] = (coco, crowd)
    hosts = list(table)
    for x, k, name, limit in ((6.4, 1, "CrowdHuman", 6.0), (56.0, 0, "COCO", 0.9)):
        ax = c.inset(x, 55.0, 42.4, 14.0)
        at = np.arange(len(hosts))
        for j, (method, color, label) in enumerate(
            (("A*_full (assignment control)", "#D9B96B", "$A^*_{full}$"), ("MOCS", FIRST, "MOCS"), ("MOCS-2", SECOND, "MOCS-2"))
        ):
            gains = []
            for h in hosts:
                value = table[h].get(method, (None, None))[k]
                gains.append(np.nan if value is None else value - table[h]["control"][k])
            ax.bar(at + 0.26 * (j - 1), gains, 0.24, color=color, label=label)
        ax.set_xticks(
            at,
            [h.replace("DEIM-D-FINE-S", "DEIM\nS").replace("YOLO26-", "YOLO26\n").replace("D-FINE-", "D-FINE\n") for h in hosts],
        )
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, limit)
        ax.set_ylabel("AP points gained")
        ax.grid(axis="y")
        c.text(x, 53.2, name, size=BODY, color=GREY)
        if k:
            ax.legend(loc="upper right", ncols=3, handlelength=1.0, columnspacing=1.2)
    c.text(
        1.8,
        74.6,
        "Values reported in the paper (Tables 2, S14 and S16). They were not measured by this repository.",
        size=SMALL,
        color=GREY,
    )
    return c


def results_ablation() -> Canvas:
    """Where the gain comes from: the chain of recipes, the factorial, the deficit and the second hypothesis."""
    c = Canvas(80)
    c.heading("a", "Adding one part at a time (YOLO26-n)", 1, 2.4)
    chain = REPORTED["chain"]["rows"]
    top, step = 9.0, 2.52
    c.text(32.0, 6.4, "CrowdHuman", size=SMALL, color=GREY)
    c.text(57.4, 6.4, "COCO", size=SMALL, color=GREY, ha="right")
    ax = c.inset(32.0, top - step / 2, 18.0, step * len(chain))
    ch = np.array([r[2] for r in chain])
    inks = [GREY, GREY, OBJECT_B] + [FIRST] * (len(chain) - 3)
    ax.barh(range(len(chain)), ch - 44, 0.64, color=inks, alpha=0.85)
    ax.set_ylim(len(chain) - 0.5, -0.5)
    ax.set_xlim(0, 5.6)
    ax.axis("off")
    for n, (name, coco, crowd) in enumerate(chain):
        y = top + step * n
        last = n == len(chain) - 1
        c.text(1.8, y, name.replace("A*", "$A^*$").replace("S*", "$S^*$"), size=SMALL, weight="bold" if last else "normal")
        c.text(32.4 + 18.0 * (crowd - 44) / 5.6, y, f"{crowd:.2f}", size=SMALL, weight="bold" if last else "normal")
        c.text(57.4, y, f"{coco:.2f}", size=SMALL, ha="right", weight="bold" if last else "normal")
    c.text(1.8, top + step * len(chain) + 0.4, "Bars start at 44 AP. Every row keeps the parts above it.", size=SMALL, color=GREY)

    c.heading("b", "Share of each part, all 32 combinations", 62, 2.4)
    ax = c.inset(82.0, 6.8, 13.0, 14.0)
    names = {"S": "level sorting", "F": "matching target", "R": "carrier regression", "C": "coupling", "U": "candidate union"}
    shapley = REPORTED["factorial"]["shapley"]
    order = sorted(names, key=lambda k: -shapley[k])
    ax.barh(range(5), [shapley[k] for k in order], 0.64, color=[FIRST if k == "F" else TEAL for k in order])
    ax.set_yticks(range(5), [names[k] for k in order])
    ax.set_ylim(4.5, -0.5)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for n, k in enumerate(order):
        ax.text(shapley[k] + 0.02, n, f"{shapley[k]:.2f}", va="center", fontsize=SMALL)
    ax.set_xlim(0, 0.95)
    c.lines(
        62.2,
        23.6,
        [
            "Shapley values in CrowdHuman AP, summing to the",
            "1.98 points between 47.00 and 48.98. Target and",
            f"sorting overlap: their interaction is {REPORTED['factorial']['interaction_FS']:.2f}.",
        ],
    )

    c.heading("c", "Candidate deficit on CrowdHuman", 62, 32.0)
    ax = c.inset(76.0, 35.4, 19.0, 12.0)
    lists = [r for r in REPORTED["deficit"]["rows"] if r[0] == "CrowdHuman"]
    for n, (_, name, geometric, competition, total) in enumerate(lists):
        ax.barh(n, geometric, 0.64, color="#C9CDD2")
        ax.barh(
            n, competition, 0.64, left=geometric, color=ALARM if n < 2 else SECOND if name == "MOCS-2" else OBJECT_B, alpha=0.85
        )
        ax.text(geometric / 2, n, f"{geometric:.1f}", ha="center", va="center", fontsize=SMALL)
        ax.text(geometric + competition / 2, n, f"{competition:.1f}", ha="center", va="center", fontsize=SMALL, color="white")
        ax.text(total + 0.5, n, f"{total:.1f}%", va="center", fontsize=SMALL, weight="bold")
    ax.set_yticks(range(len(lists)), [r[1].replace("A*_full", "$A^*_{full}$") for r in lists])
    ax.set_ylim(len(lists) - 0.5, -0.5)
    ax.set_xlim(0, 36)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    c.text(62.2, 49.0, "grey: geometric; coloured: competition", size=SMALL, color=GREY)

    c.line((1, 51.6), (99, 51.6))
    c.heading("d", "What the second hypothesis needs", 1, 54.4)
    second = REPORTED["second"]["rows"]
    base = second[0][2]
    for n, (name, coco, crowd) in enumerate(second):
        y, last = 59.2 + 2.6 * n, n == len(second) - 1
        c.text(1.8, y, name, size=SMALL, weight="bold" if last else "normal", color=SECOND if last else INK)
        c.text(46.0, y, f"{crowd:.2f}", size=SMALL, ha="right", weight="bold" if last else "normal")
        c.text(51.0, y, f"+{crowd - base:.2f}" if n else "", size=SMALL, ha="right", color=SECOND, weight="bold")
        c.text(57.4, y, f"{coco:.2f}", size=SMALL, ha="right", weight="bold" if last else "normal")
    c.text(51.0, 56.8, "CrowdHuman", size=SMALL, color=GREY, ha="right")
    c.text(57.4, 56.8, "COCO", size=SMALL, color=GREY, ha="right")

    c.heading("e", "Four ways to pick the valid target", 62, 54.4)
    for x, name, ha in ((62.2, "generator", "left"), (88.4, "CrowdHuman", "right"), (98.4, "ms per image", "right")):
        c.text(x, 57.4, name, size=SMALL, color=GREY, ha=ha)
    for n, row in enumerate(REPORTED["generators"]["rows"]):
        y, last = 60.0 + 2.6 * n, n == 3
        c.text(62.2, y, row[0], size=SMALL, weight="bold" if last else "normal")
        c.text(88.4, y, f"{row[2]:.2f}", size=SMALL, ha="right", weight="bold" if last else "normal")
        c.text(98.4, y, f"{row[8]:g}", size=SMALL, ha="right", weight="bold" if last else "normal")
    c.lines(
        62.2,
        71.2,
        [
            "The self-consistent greedy target differs from the projection",
            "in 3.1% of its levels and loses 0.32 AP [0.25, 0.39].",
        ],
    )
    c.text(
        1.8,
        78.6,
        "Values reported in the paper (Tables 4, S19, S23 and S24, Section IV-F). They were not measured by this repository.",
        size=SMALL,
        color=GREY,
    )
    return c


def results_regimes() -> Canvas:
    """Gain against crowding over eleven datasets, and the same construction on keypoints and masks."""
    c = Canvas(58)
    c.heading("a", "The gain of the target grows with what objects can share", 1, 2.4)
    ax = c.inset(6.6, 6.6, 42.0, 39.0)
    keys = REPORTED["regimes"]["columns"]
    rows = [dict(zip(keys, r)) for r in REPORTED["regimes"]["rows"]]
    offsets = {"COCO": (-0.4, 0.028), "SKU-110K": (0.6, -0.022), "CrowdHuman head": (0.8, 0.0), "CityPersons": (0.8, 0.0), "CrowdHuman visible": (0.8, 0.0),
               "WiderPerson": (-0.8, 0.0), "CrowdHuman full-body": (-0.8, 0.012), "CrowdPose (person boxes)": (0.8, -0.008), "OCHuman (masks, transfer)": (-0.9, 0.0),
               "MOT20": (0.9, 0.0), "VisDrone-DET": (0.9, 0.0)}  # fmt: skip
    for r in rows:
        ink = OBJECT_B if not r["fitted"] else FIRST
        ax.plot(
            r["shareable"],
            r["complete"],
            "o" if r["fitted"] else "D",
            ms=8,
            mfc=ink if r["fitted"] else "white",
            mec=ink,
            mew=1.6,
            zorder=3,
        )
        dx, dy = offsets[r["regime"]]
        ax.text(
            r["shareable"] + dx, r["complete"] + dy, r["regime"], fontsize=SMALL, ha="left" if dx > 0 else "right", va="center"
        )
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 0.9)
    ax.grid()
    ax.set_xlabel("certified shareable mass of the annotations (%)")
    ax.set_ylabel("MOCS minus $A^*_{full}$ (AP points)")
    ax.plot([], [], "o", color=FIRST, ms=8, label="datasets the relation was fitted on")
    ax.plot([], [], "D", mfc="white", mec=OBJECT_B, mew=1.6, ms=7, label="held out or transfer")
    ax.legend(loc="upper left")

    c.heading("b", "Keypoints and masks", 54, 2.4)
    keys = REPORTED["tasks"]["columns"]
    rows = [dict(zip(keys, r)) for r in REPORTED["tasks"]["rows"]]
    top, step = 10.4, 4.1
    for x, name in ((71.4, "recipe"), (86.4, "target family")):
        c.text(x, 6.6, name, size=SMALL, color=GREY)
    axes = (c.inset(71.4, top - step / 2, 12.6, step * 8), c.inset(86.4, top - step / 2, 12.0, step * 8))
    for ax, key, ink, xlim, ticks in (
        (axes[0], "recipe", FIRST, (0, 4.1), (0, 1, 2, 3)),
        (axes[1], "family", TEAL, (-0.15, 1.75), (0, 0.5, 1)),
    ):
        for y, r in enumerate(rows):
            ax.plot([r[f"{key}_low"], r[f"{key}_high"]], [y, y], color=ink, lw=2.2)
            ax.plot(r[key], y, "o", color=ink, ms=6)
            ax.text(r[f"{key}_high"] + 0.03 * (xlim[1] - xlim[0]), y, f"{r[key]:.2f}", va="center", fontsize=SMALL)
        ax.axvline(0, color=MUTED, lw=1.0)
        ax.set_ylim(7.5, -0.6)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    for n, r in enumerate(rows):
        y = top + step * n
        task, size = r["task"].rsplit(", ", 1)
        c.text(54.2, y - 0.8, task, size=SMALL)
        c.text(54.2, y + 0.9, f"YOLO26{size}, {r['metric']}", size=SMALL, color=GREY)
    c.lines(
        54.2,
        48.2,
        [
            "Recipe: MOCS minus the released target. Target family: MOCS minus $A^♯_{full}$.",
            "Points gained with 95% intervals over three seeds. OCHuman is a transfer test:",
            "models trained on COCO, evaluated without fine-tuning.",
        ],
    )
    c.text(
        1.8,
        56.6,
        "Values reported in the paper (Tables 3 and S20). They were not measured by this repository.",
        size=SMALL,
        color=GREY,
    )
    return c
