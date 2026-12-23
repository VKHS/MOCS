"""Check the synthetic artifact without the package that wrote it.

    python validation/synthetic/verify.py             the files of this folder
    python validation/synthetic/verify.py FOLDER      another copy

The program needs the Python standard library alone and shares no code with ``mocs``. It reads the scenes, solves each of
them by exhaustive search in rational arithmetic, and compares every stored value with its own. Where the package runs
augmenting paths, a linear program or a tensor library, this file lists all subsets, all chains of bases, or all matchings.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from functools import cached_property
from itertools import combinations, permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
U = [Fraction(50 + 5 * j, 100) for j in range(10)]
STEPS = [f"0.{50 + 5 * j}" for j in range(10)]
WEIGHT = Fraction(1, 10)
"""Every threshold has the same weight, so a hypothesis that holds ``d`` thresholds has level ``d / 10``."""
CLASSES = ["person", "horse"]
FLOOR, GATE, MARGIN = 0.001, Fraction(3, 10), Fraction(2, 100)
SORT_WEIGHT, SORT_WIDTH, BACKGROUND = 0.2, 0.5, 4
GRID = Fraction(1, 10**10)
"""Unit of the stored dual values, in nats."""
OPEN = Fraction(1, 10**7)
"""Nats that a stored proof may leave open: the solver's prices are rounded to the grid."""


def single(v: float) -> float:
    """Allowance for a value that the package computes in single precision and stores with seven digits."""
    return 1e-7 + 6e-7 * abs(v)


# -- small tools ---------------------------------------------------------------------------------------------------------
def bits(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def subsets(mask: int) -> Iterator[int]:
    """Every subset of a bit mask, the empty one included."""
    s = mask
    while True:
        yield s
        if not s:
            return
        s = (s - 1) & mask


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def is_number(v) -> bool:
    return isinstance(v, (int, float, Fraction)) and not isinstance(v, bool)


def same(topic: str, stored, own, tally: Counter, tolerance=0) -> Iterator[str]:
    """Compare two nested values leaf by leaf; yields one sentence per difference and counts what it compared.

    ``tolerance`` is a number, or a function of the value.
    """
    if isinstance(own, dict) and isinstance(stored, dict):
        if stored.keys() != own.keys():
            yield f"{topic}: entries {sorted(stored)} instead of {sorted(own)}"
            return
        for key, value in own.items():
            yield from same(f"{topic}, {key}", stored[key], value, tally, tolerance)
    elif isinstance(own, (list, tuple)) and isinstance(stored, list):
        if len(stored) != len(own):
            yield f"{topic}: {len(stored)} entries instead of {len(own)}"
            return
        for n, (a, b) in enumerate(zip(stored, own)):
            yield from same(f"{topic}, {n}", a, b, tally, tolerance)
    else:
        tally[topic.partition(",")[0]] += 1
        numbers = is_number(own) and is_number(stored)
        allowed = tolerance(own) if callable(tolerance) and numbers else tolerance
        if (abs(stored - own) > allowed) if numbers else (type(stored) is not type(own) or stored != own):
            yield f"{topic}: {_shown(stored)} instead of {_shown(own)}"


def _shown(v) -> str:
    return f"{float(v):.10g}" if is_number(v) else repr(v)


# -- one nested family of graphs -----------------------------------------------------------------------------------------
class Family:
    """Hypotheses against objects at ten thresholds; ``depth[i][g]`` counts the thresholds that the pair reaches."""

    def __init__(self, depth: list[list[int]], n_objects: int) -> None:
        self.depth, self.n, self.m = depth, len(depth), n_objects
        self.everyone, self.all_objects = (1 << self.n) - 1, (1 << n_objects) - 1
        self.reach = [[sum(1 << g for g, d in enumerate(row) if d > j) for row in depth] for j in range(10)]
        self._cheapest: dict = {}

    @cached_property
    def rank(self) -> list[list[int]]:
        """``rank[j][s]``: how many members of the set ``s`` can be matched at once, for every set of hypotheses.

        Hall: a set can be matched completely if and only if each of its subsets reaches as many objects as it has members.
        """
        tables: dict[tuple, list[int]] = {}
        for reach in self.reach:
            if tuple(reach) in tables:
                continue
            union, rank = [0] * (1 << self.n), [0] * (1 << self.n)
            for s in range(1, 1 << self.n):
                low = s & -s
                union[s] = union[s ^ low] | reach[low.bit_length() - 1]
                parts = [rank[s ^ (1 << i)] for i in bits(s)]
                size = len(parts)
                matchable = min(parts) == size - 1 and union[s].bit_count() >= size
                rank[s] = size if matchable else max(parts)
            tables[tuple(reach)] = rank
        return [tables[tuple(reach)] for reach in self.reach]

    @cached_property
    def total(self) -> list[int]:
        """Rank of the whole list per threshold, confirmed from the side of the objects (Koenig)."""
        out = [table[self.everyone] for table in self.rank]
        assert out == [self._by_objects(j, self.all_objects) for j in range(10)], "Hall and Koenig disagree"
        return out

    def _by_objects(self, j: int, objects: int) -> int:
        """Matching number as the smallest ``|objects outside X| + |hypotheses that reach X|`` over sets ``X`` of objects."""
        rows = Counter(self.reach[j]).items()
        return min((objects & ~x).bit_count() + sum(n for r, n in rows if r & x) for x in subsets(objects))

    @cached_property
    def free(self) -> list[int]:
        """Objects that some maximum matching leaves out: removing one of them costs no pair."""
        return [
            sum(1 << g for g in range(self.m) if self._by_objects(j, self.all_objects & ~(1 << g)) == self.total[j])
            for j in range(10)
        ]

    @cached_property
    def missing(self) -> list[tuple[int, int]]:
        """Per threshold, the unreached objects and the largest shortage of a set of reached ones."""
        out = []
        for j, reach in enumerate(self.reach):
            reached = 0
            for r in reach:
                reached |= r
            shortage = max(x.bit_count() - sum(1 for r in reach if r & x) for x in subsets(reached))
            assert self.m - reached.bit_count() + shortage == self.m - self.total[j], "the deficit does not split"
            out.append((self.m - reached.bit_count(), shortage))
        return out

    def basis(self, depth: list[int], j: int) -> int:
        return sum(1 << i for i, d in enumerate(depth) if d > j)

    def is_chain(self, depth: list[int]) -> bool:
        """Whether the hypotheses above every threshold are a largest matchable set there."""
        sets = [self.basis(depth, j) for j in range(10)]
        return all(s.bit_count() == self.total[j] == self.rank[j][s] for j, s in enumerate(sets))

    @cached_property
    def components(self) -> list[tuple[int, int]]:
        """Hypotheses linked by common objects at the lowest threshold, as pairs of masks."""
        out, left = [], [i for i in range(self.n) if self.reach[0][i]]
        while left:
            hyps, objs = 1 << left[0], self.reach[0][left[0]]
            while grown := [i for i in left if not hyps >> i & 1 and self.reach[0][i] & objs]:
                for i in grown:
                    hyps, objs = hyps | 1 << i, objs | self.reach[0][i]
            out.append((hyps, objs))
            left = [i for i in left if not hyps >> i & 1]
        return out

    def chains(self, members: int) -> Iterator[list[int]]:
        """Every valid target of a component: one largest matchable set per threshold, each containing the next one."""
        depth = [0] * self.n

        def extend(j: int, held: int) -> Iterator[list[int]]:
            if j < 0:
                yield list(depth)
                return
            size = self.rank[j][members]
            rest = [i for i in bits(members & ~held) if self.reach[j][i]]
            for extra in combinations(rest, size - held.bit_count()):
                s = held | sum(1 << i for i in extra)
                if self.rank[j][s] == size:
                    for i in extra:
                        depth[i] = j + 1
                    yield from extend(j - 1, s)
                    for i in extra:
                        depth[i] = 0

        yield from extend(9, 0)

    def execute(self, order: list[int]) -> tuple[list[int], list[int]]:
        """Algorithm 1, read off the rank tables: executed hypotheses in turn, and the threshold count each one gains."""
        done, held, depth = [], 0, [0] * self.n
        while open_steps := [j for j in range(10) if self.total[j] > len(done)]:
            table = self.rank[open_steps[-1]]
            i = next(i for i in order if not held >> i & 1 and table[held | 1 << i] > table[held])
            done.append(i)
            held |= 1 << i
            depth[i] = open_steps[-1] + 1
        return done, depth

    def matchings(self, j: int, members: int) -> list[dict[int, int]]:
        """Every way to match all members at a threshold."""
        out: list[dict[int, int]] = [{}]
        for i in bits(members):
            out = [m | {i: g} for m in out for g in bits(self.reach[j][i]) if g not in m.values()]
        return out

    def fewest_changes(self, j: int, members: int, above: dict[int, int]) -> int:
        """Fewest partners that must change when a matching is carried down to threshold ``j`` and covers ``members``."""
        key = (j, members, tuple(sorted(above.items())))
        if key not in self._cheapest:
            self._cheapest[key] = min(sum(m[i] != g for i, g in above.items()) for m in self.matchings(j, members))
        return self._cheapest[key]


def official_hits(overlap: list[list], family: Family, order: list[int], j: int) -> list[int]:
    """The official rule: in ranking order, each hypothesis takes the most similar object that is free (ties: the later one)."""
    taken, out = set(), []
    for i in order:
        options = [(overlap[i][g], g) for g in bits(family.reach[j][i]) if g not in taken]
        if options:
            taken.add(max(options)[1])
            out.append(i)
    return out


def maximum_hits(family: Family, order: list[int], j: int) -> list[int]:
    """The maximum-matching rule: a hypothesis counts when it raises the matching number of the ranking so far."""
    sets = list(subsets(family.all_objects))
    outside = [family.m - x.bit_count() for x in sets]
    count, before, out = [0] * len(sets), 0, []
    for i in order:
        r = family.reach[j][i]
        if not r:
            continue
        count = [c + 1 if r & x else c for c, x in zip(count, sets)]
        now = min(a + c for a, c in zip(outside, count))
        if now > before:
            out.append(i)
        before = now
        if now == family.m:  # every object has a partner
            break
    return out


# -- one scene -----------------------------------------------------------------------------------------------------------
class Scene:
    """The inputs of a scene, and the solutions that follow from them."""

    def __init__(self, raw: dict) -> None:
        self.raw, self.name, self.objects = raw, raw["scene"], list(raw["objects"])
        given = raw["hypotheses"]
        self.all = list(given)
        self.names = [h for h, v in given.items() if v["host"] or sigmoid(v["logit"]) >= FLOOR]
        self.left_out = [h for h in self.all if h not in self.names]
        self.rows = [given[h] for h in self.names]
        self.n, self.m = len(self.names), len(self.objects)
        self.z = [Fraction(r["logit"]) for r in self.rows]
        self.order = sorted(range(self.n), key=lambda i: -self.z[i])
        self.kinds = [raw["objects"][g]["class"] for g in self.objects]
        self.overlap, self.depth = self.ladder(self.names)
        self.family = Family(self.depth, self.m)
        self.primary = [i for i, r in enumerate(self.rows) if r["hypothesis"] == 1]

    def ladder(self, names: list[str]) -> tuple[list[list[Fraction]], list[list[int]]]:
        """Overlaps with all objects, and the number of thresholds reached where the class fits."""
        given = self.raw["hypotheses"]
        if "similarity" in self.raw:
            overlap = [[Fraction(self.raw["similarity"].get(h, {}).get(g, 0)) for g in self.objects] for h in names]
        else:
            overlap = [[iou(given[h]["box"], self.raw["objects"][g]["box"]) for g in self.objects] for h in names]
        depth = [
            [sum(s >= u for u in U) if given[h]["class"] == kind else 0 for s, kind in zip(row, self.kinds)]
            for h, row in zip(names, overlap)
        ]
        return overlap, depth

    @cached_property
    def filtered(self) -> list[int]:
        """Per threshold, objects that only boxes left out of the list would reach."""
        _, outside = self.ladder(self.left_out)
        deepest = lambda rows, g: max((row[g] for row in rows), default=0)  # noqa: E731
        return [sum(deepest(outside, g) > j >= deepest(self.depth, g) for g in range(self.m)) for j in range(10)]

    def value(self, depth: list[int]) -> Fraction:
        """The objective of a target: levels times logits."""
        return sum((WEIGHT * d * z for d, z in zip(depth, self.z)), Fraction(0))

    @cached_property
    def greedy(self) -> tuple[list[int], list[int]]:
        return self.family.execute(self.order)

    @cached_property
    def valid(self) -> list[tuple[int, Fraction]]:
        """Per component, the number of valid targets and the largest objective among them."""
        out = []
        for hyps, _ in self.family.components:
            values = [self.value(depth) for depth in self.family.chains(hyps)]
            out.append((len(values), max(values)))
        return out

    @cached_property
    def assignment(self) -> dict[str, tuple]:
        """Best pairs of sums over all matchings with one object per hypothesis: ladder first, then score or objective."""
        score = [sigmoid(float(z)) for z in self.z]
        return {
            "assigned": self._assign(lambda i, d: score[i]),
            "assigned_nearest": self._assign(lambda i, d: WEIGHT * d * self.z[i]),
        }

    def _assign(self, second) -> tuple:
        best = {0: (Fraction(0), 0)}  # objects in use -> largest pair of sums
        for i, row in enumerate(self.depth):
            for used, sums in list(best.items()):
                for g, d in enumerate(row):
                    if d and not used >> g & 1:
                        candidate = (sums[0] + WEIGHT * d, sums[1] + second(i, d))
                        if candidate > best.get(used | 1 << g, (-1, 0)):
                            best[used | 1 << g] = candidate
        return max(best.values())

    @cached_property
    def reference(self) -> Family:
        """The primaries alone, which decide where second boxes go."""
        return Family([self.depth[i] for i in self.primary], self.m)

    def effective(self, projected: list[int], strict: bool) -> list[Fraction]:
        """The target after the two exceptions."""
        target = [WEIGHT * d for d in projected]
        for i, r in enumerate(self.rows):
            if r["host"] and not target[i] and not strict:
                target[i] = Fraction(r["host"]["target"])
        for i, r in enumerate(self.rows):  # one box keeps one class
            rivals = [k for k, s in enumerate(self.rows) if (s["anchor"], s["hypothesis"]) == (r["anchor"], r["hypothesis"])]
            key = lambda k: (target[k], self.z[k], -CLASSES.index(self.rows[k]["class"]))  # noqa: B023, E731
            if target[i] and max((k for k in rivals if target[k]), key=key) != i:
                target[i] = Fraction(-1)
        return [max(t, Fraction(0)) for t in target]


def iou(a: list[int], b: list[int]) -> Fraction:
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return Fraction(0)
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])  # noqa: E731
    return Fraction(wide * high, area(a) + area(b) - wide * high)


# -- the record of a scene -----------------------------------------------------------------------------------------------
SECTIONS = ["scene", "ladder", "left_out", "level", "partner", "support", "executed", "objective", "assignment", "thresholds",
            "components", "training", "second_boxes"]  # fmt: skip


def problems(scene: Scene, record: dict, tally: Counter) -> Iterator[str]:
    """Every disagreement between a stored record and the solution of its scene."""
    try:
        yield from record_problems(scene, record, tally)
    except (LookupError, ValueError, TypeError, AttributeError) as error:
        yield f"cannot be read: {type(error).__name__} {error}"


def record_problems(scene: Scene, record: dict, tally: Counter) -> Iterator[str]:
    s, family, names, objects = scene, scene.family, scene.names, scene.objects
    listed = lambda mask, of: [of[i] for i in bits(mask)]  # noqa: E731
    yield from same("sections", sorted(record), sorted(SECTIONS), tally)
    yield from same("scene", record["scene"], s.name, tally)

    # overlaps and ladder depths, of the list and of what stayed out of it
    for topic, members in (("ladder", names), ("left_out", s.left_out)):
        table = record[topic]
        own = {
            title: {h: {g: v for g, v in zip(objects, row) if v} for h, row in zip(members, part)}
            for title, part in zip(("overlap", "depth"), s.ladder(members))
        }
        yield from same(topic, list(table), members, tally)
        yield from same(topic, [sorted(row) for row in table.values()], [["depth", "overlap"]] * len(members), tally)
        yield from same(topic, {h: row["overlap"] for h, row in table.items()}, own["overlap"], tally, Fraction(1, 2 * 10**6))
        yield from same(topic, {h: row["depth"] for h, row in table.items()}, own["depth"], tally)

    # Algorithm 1 under the scores
    done, greedy = s.greedy
    yield from same("executed", record["executed"], [names[i] for i in done], tally)

    # the projected target: a chain of bases, and none has a larger objective
    level = record["level"]
    yield from same("level", list(level), names, tally)
    steps = [row["projected"] / WEIGHT for row in level.values()]
    if any(d != int(d) or not 0 <= d <= 10 for d in steps) or not family.is_chain(projected := [int(d) for d in steps]):
        yield "level: the projected target is not a chain of bases"
        return
    best = sum((v for _, v in s.valid), Fraction(0))
    if s.value(projected) != best:
        yield f"level: the projected target has objective {float(s.value(projected))}, a valid one has {float(best)}"
    yield from same("objective", record["objective"], {"greedy": s.value(greedy), "projected": best}, tally)

    # assignments with one object per hypothesis
    ladders = {}
    yield from same("assignment", sorted(record["assignment"]), sorted(s.assignment), tally)
    for rule, optimum in s.assignment.items():
        pairs = {names.index(h): objects.index(g) for h, g in record["assignment"][rule].items() if h in names and g in objects}
        reached = {i: s.depth[i][g] for i, g in pairs.items()}
        tally["assignment"] += len(pairs)
        second = sum(sigmoid(float(s.z[i])) if rule == "assigned" else WEIGHT * d * s.z[i] for i, d in reached.items())
        if len(pairs) < len(record["assignment"][rule]) or len(set(pairs.values())) < len(pairs) or 0 in reached.values():
            yield f"assignment, {rule}: not a matching of feasible pairs"
        elif WEIGHT * sum(reached.values()) != optimum[0] or abs(second - optimum[1]) > 1e-12:
            yield f"assignment, {rule}: another matching is better"
        ladders[rule] = [WEIGHT * reached.get(i, 0) for i in range(s.n)]

    # every column of the level table
    effective, strict = s.effective(projected, False), s.effective(projected, True)
    columns = {
        "released": [Fraction(r["host"]["target"]) if r["host"] else 0 for r in s.rows], **ladders,
        "greedy": [WEIGHT * d for d in greedy], "projected": [WEIGHT * d for d in projected],
        "effective": effective, "strict": strict,
    }  # fmt: skip
    yield from same("level", level, {h: dict(zip(columns, row)) for h, row in zip(names, zip(*columns.values()))}, tally)

    # the table over thresholds, with matchings that hang together
    table = record["thresholds"]
    yield from same("thresholds", list(table), STEPS, tally)
    family_of = [{names.index(h): objects.index(g) for h, g in table[u]["matching"].items()} for u in STEPS]
    yield from coherent("thresholds", family, projected, family_of, tally)
    own = {
        u: {"rank": family.total[j], "matching": table[u]["matching"], "free": listed(family.free[j], objects),
            "unreached": family.missing[j][0], "filtered": s.filtered[j], "competition": family.missing[j][1],
            "official": [names[i] for i in official_hits(s.overlap, family, s.order, j)],
            "maximum": [names[i] for i in maximum_hits(family, s.order, j)]}
        for j, u in enumerate(STEPS)
    }  # fmt: skip
    yield from same("thresholds", table, own, tally)

    # regression partners, support pairs, and what the box losses see
    top = {i: family_of[d - 1][i] for i, d in enumerate(projected) if d}
    support = [(i, j, family_of[j][i]) for i in top for j in range(projected[i] - 1) if family_of[j][i] != top[i]]
    yield from same("partner", record["partner"], {names[i]: objects[g] for i, g in top.items()}, tally)
    yield from same("support", record["support"], [[names[i], STEPS[j], objects[g]] for i, j, g in support], tally)
    trained = [i for i in s.primary if effective[i]]
    goal = {i: objects[top[i]] if i in top else s.rows[i]["host"]["object"] for i in trained}
    yield from same("training", record["training"], {
        "box_loss": sorted([names[i], goal[i], effective[i]] for i in trained),
        "hinge": [[names[i], STEPS[j], objects[g]] for i, j, g in support if i in trained],
    }, tally)  # fmt: skip

    yield from component_problems(s, projected, record["components"], tally)
    yield from second_problems(s, record["second_boxes"], tally)


def coherent(topic: str, family: Family, depth: list[int], stored: list[dict[int, int]], tally: Counter) -> Iterator[str]:
    """The matchings behind a target: each one fits its basis, keeps every object of the one above, and changes a partner
    only where the hypotheses that enter leave no other way."""
    above: dict[int, int] = {}
    for j in range(9, -1, -1):
        members, now = family.basis(depth, j), stored[j]
        tally[topic] += len(now)
        if set(now) != set(bits(members)):
            yield f"{topic}, {STEPS[j]}: the matching does not cover its basis"
        elif len(set(now.values())) < len(now) or any(not family.reach[j][i] >> g & 1 for i, g in now.items()):
            yield f"{topic}, {STEPS[j]}: not a matching of feasible pairs"
        elif not set(above.values()) <= set(now.values()):
            yield f"{topic}, {STEPS[j]}: an object matched above is lost"
        elif len(now) <= len(above) + 1 and (changed := sum(now[i] != g for i, g in above.items())):
            fewest = family.fewest_changes(j, members, above)
            if changed > fewest:
                yield f"{topic}, {STEPS[j]}: {changed} partners change where {fewest} would do"
        above = now


def component_problems(s: Scene, projected: list[int], stored: list[dict], tally: Counter) -> Iterator[str]:
    """Components, the number of their valid targets, why the solver could stop, and the proof it left."""
    own = {tuple(s.names[i] for i in bits(hyps)): n for n, (hyps, _) in enumerate(s.family.components)}
    if sorted(tuple(c["hypotheses"]) for c in stored) != sorted(own):
        yield "components: another partition of the hypotheses"
        return
    for c in stored:
        n = own[tuple(c["hypotheses"])]
        hyps, objs = s.family.components[n]
        count, best = s.valid[n]
        reason = why_closed(s, hyps, objs, count, len(c["certificate"]))
        yield from same("components", c, {
            "hypotheses": [s.names[i] for i in bits(hyps)], "objects": [s.objects[g] for g in bits(objs)], "valid_targets": count,
            "closed_by": reason, "gap": 0, "certificate": c["certificate"],
        }, tally)  # fmt: skip
        try:
            bound = certified_bound(s, hyps, objs, c["certificate"])
        except (KeyError, ValueError, TypeError) as error:
            yield f"components, certificate: {error}"
            continue
        if bound < best:
            yield "components, certificate: the bound is below a valid target, so the proof is wrong"
        elif bound > best + OPEN:
            yield f"components, certificate: the bound leaves {float(bound - best):.2g} nats open"


def why_closed(s: Scene, hyps: int, objs: int, count: int, leaves: int) -> str:
    """The first reason that applies: one object, one level, nested single-threshold optima, no choice, or the program."""
    if objs.bit_count() == 1:
        return "one_object"
    depth = [d if hyps >> i & 1 else 0 for i, d in enumerate(s.greedy[1])]
    if len({d for d in depth if d}) == 1:
        return "one_run"
    for j in range(10):
        size, table = s.family.rank[j][hyps], s.family.rank[j]
        sets = (sum(1 << i for i in c) for c in combinations(bits(hyps), size))
        best = max((t for t in sets if table[t] == size), key=lambda t: sum(s.z[i] for i in bits(t)))
        if best != s.family.basis(depth, j):
            break
    else:
        return "nested"
    if count == 1:
        return "forced"
    return "root" if leaves == 1 else "branched"


def certified_bound(s: Scene, hyps: int, objs: int, leaves: list[dict]) -> Fraction:
    """Upper bound on the objective of every valid target of a component, from the stored dual values alone.

    ``x[i, j]`` says that hypothesis ``i`` holds threshold ``j``, ``y[i, g, j]`` matches it to object ``g``. For any dual values
    with nonnegative entries on the inequalities, the right-hand sides plus the best response of every variable inside its
    bounds is an upper bound. The leaves must cover all cases of the yes-or-no decisions between them.
    """
    if not _covers([[tuple(step) for step in leaf["fixed"]] for leaf in leaves]):
        raise ValueError("the leaves do not cover all cases")
    top = None
    for leaf in leaves:
        dual = {title: _named(leaf["dual"][title], title) for title in ("member", "object", "nested")}
        price = {STEPS.index(u): GRID * v for u, v in leaf["dual"]["rank"].items()}
        if set(leaf["dual"]) != {"member", "rank", "object", "nested"} or set(leaf) != {"fixed", "proves", "dual"}:
            raise ValueError("unknown entries")
        if any(v < 0 for title in ("object", "nested") for v in dual[title].values()):
            raise ValueError("a price of an inequality is negative")
        low, high = {}, {}
        for h, u, inside in leaf["fixed"]:
            i, j = s.names.index(h), STEPS.index(u)
            for t in range(j + 1) if inside else range(j, 10):
                (low if inside else high)[i, t] = int(inside)
        if leaf["proves"] not in ("bound", "empty"):
            raise ValueError(f"a leaf proves {leaf['proves']!r}")
        used = set()
        bound = sum((s.family.rank[j][hyps] * v for j, v in price.items()), Fraction(0)) + sum(
            dual["object"].values(), Fraction(0)
        )
        for i in bits(hyps):
            h = s.names[i]
            for j in range(max(s.depth[i])):
                gain = WEIGHT * s.z[i] if leaf["proves"] == "bound" else Fraction(0)
                member = dual["member"].get((h, j), Fraction(0))
                worth = gain + member - price.get(j, 0) + dual["nested"].get((h, j), 0) - dual["nested"].get((h, j - 1), 0)
                bound += max(low.get((i, j), 0) * worth, high.get((i, j), 1) * worth)
                used |= {("member", (h, j))} | ({("nested", (h, j))} if j + 1 < max(s.depth[i]) else set())
                for g in bits(s.family.reach[j][i]):
                    bound += max(Fraction(0), -member - dual["object"].get((s.objects[g], j), 0))
                    used.add(("object", (s.objects[g], j)))
        if unknown := {(title, key) for title in dual for key in dual[title]} - used:
            raise ValueError(f"a price without a constraint: {sorted(unknown)[0]}")
        if leaf["proves"] == "empty":
            if bound >= 0:
                raise ValueError("a case is declared empty without proof")
        else:
            top = bound if top is None else max(top, bound)
    if top is None:
        raise ValueError("no leaf bounds the objective")
    return top


def _named(table: dict, title: str) -> dict:
    return {(owner, STEPS.index(u)): GRID * v for owner, row in table.items() for u, v in row.items()}


def _covers(paths: list[list[tuple]]) -> bool:
    """Whether yes-or-no decisions split into both outcomes everywhere."""
    if len(paths) == 1 and not paths[0]:
        return True
    if not paths or any(not p for p in paths) or len({p[0][:2] for p in paths}) != 1:
        return False
    return all(_covers([p[1:] for p in paths if p[0][2] is outcome]) for outcome in (True, False))


def second_problems(s: Scene, stored: dict, tally: Counter) -> Iterator[str]:
    """Where second boxes are sent, from the primaries alone."""
    family = s.reference
    names = [s.names[i] for i in s.primary]
    order = sorted(range(family.n), key=lambda i: -s.z[s.primary[i]])
    _, depth = family.execute(order)
    table = stored["thresholds"]
    yield from same("second_boxes", list(table), STEPS, tally)
    matching = [{names.index(h): s.objects.index(g) for h, g in table[u]["matching"].items()} for u in STEPS]
    yield from coherent("second_boxes", family, depth, matching, tally)
    partner = {i: matching[d - 1][i] for i, d in enumerate(depth) if d}
    destination = {}
    for anchor in dict.fromkeys(s.rows[i]["anchor"] for i in s.primary):
        mine = [i for i, k in enumerate(s.primary) if s.rows[k]["anchor"] == anchor]
        held = {partner[i] for i in mine if i in partner}
        gate = {
            g: s.overlap[s.primary[i]][g] for i in mine for g in range(s.m)
            if s.kinds[g] == s.rows[s.primary[i]]["class"] and s.overlap[s.primary[i]][g] >= GATE and g not in held
        }  # fmt: skip
        for j in range(9, -1, -1):
            if options := [(v, -g) for g, v in gate.items() if family.free[j] >> g & 1]:
                destination[str(anchor)] = s.objects[-max(options)[1]]
                break
    free = lambda j: [s.objects[g] for g in bits(family.free[j])]  # noqa: E731
    yield from same("second_boxes", stored, {
        "destination": destination, "partner": {names[i]: s.objects[g] for i, g in partner.items()},
        "thresholds": {u: {"matching": table[u]["matching"], "free": free(j)} for j, u in enumerate(STEPS)},
    }, tally)  # fmt: skip


# -- all scenes together --------------------------------------------------------------------------------------------------
class Listing:
    """One image for the evaluation: overlaps, ladder, and the classes of hypotheses and objects.

    ``cover`` is the share of every hypothesis that lies in a region whose objects are not annotated.
    """

    def __init__(self, overlap, family: Family, kinds: list, object_kinds: list, cover: list | None = None) -> None:
        self.overlap, self.family, self.kinds, self.object_kinds = overlap, family, kinds, object_kinds
        self.cover = cover or [0] * len(kinds)


def average_precision(images: list[Listing], scores: list[list], budget: int | None, exact: bool, classes: list) -> list[float]:
    """101-point AP in percent per threshold, averaged over the classes that have objects.

    Every image keeps its ``budget`` best hypotheses. Equal scores keep the order of the files. At a recall point the
    precision is the largest one reached at that recall or later. The recall points are the products ``n * 0.01`` of the
    official evaluator: ten of them, such as 70 * 0.01, lie one rounding step above the decimal number, and 35 hits of 50
    objects do not reach that point there. A miss that lies in an ignored region counts as nothing.
    """
    found: dict = {c: [[] for _ in range(10)] for c in classes}
    for x, (image, score) in enumerate(zip(images, scores)):
        order = sorted(range(len(score)), key=lambda i: -score[i])[:budget]
        for j in range(10):
            rule = maximum_hits(image.family, order, j) if exact else official_hits(image.overlap, image.family, order, j)
            hit = set(rule)
            for place, i in enumerate(order):
                if i in hit or image.cover[i] < U[j]:
                    found[image.kinds[i]][j].append((-score[i], x, place, i in hit))
    present = [c for c in classes if any(c in image.object_kinds for image in images)]
    out = []
    for j in range(10):
        total = 0.0
        for c in present:
            objects = sum(image.object_kinds.count(c) for image in images)
            curve, hits = [], 0
            for n, (*_, hit) in enumerate(sorted(found[c][j]), start=1):
                hits += hit
                curve.append((hits, hits / n))
            best = 0.0
            envelope = []
            for hits, precision in reversed(curve):
                best = max(best, precision)
                envelope.append((hits, best))
            envelope.reverse()
            place = 0
            for point in range(101):
                while place < len(envelope) and envelope[place][0] / objects < point * 0.01:
                    place += 1
                if place < len(envelope):
                    total += envelope[place][1] / 101
        out.append(100 * total / len(present))
    return out


def listing(s: Scene) -> Listing:
    return Listing(s.overlap, s.family, [r["class"] for r in s.rows], s.kinds, getattr(s, "cover", None))


def numbered(scores: list[list]) -> list[list[int]]:
    """Any sortable scores as their places in the pooled ascending order; equal scores share a place."""
    place = {v: n for n, v in enumerate(sorted({v for row in scores for v in row}))}
    return [[place[v] for v in row] for row in scores]


def accounting(scenes: list[Scene]) -> dict[str, float]:
    """Seven shares of the gap between the ranking by score and the oracle, from their definitions."""
    images = [listing(s) for s in scenes]
    single = [[max(row, default=0) for row in s.depth] for s in scenes]
    group = [
        {i: n for n, (hyps, objs) in enumerate(s.family.components) if objs.bit_count() > 1 for i in bits(hyps)} for s in scenes
    ]

    def moved(ranking: list[int], members: set[int], key) -> list[int]:
        """Sort the members inside the places they occupy."""
        inside = iter(sorted((i for i in ranking if i in members), key=key))
        return [next(inside) if i in members else i for i in ranking]

    def scores(n: int, fixes: str) -> list:
        s, gain = scenes[n], scenes[n].greedy[1]
        if "C" in fixes:
            return [(g, z) for g, z in zip(gain, s.z)]
        out = list(s.z)
        everyone = set(range(s.n))
        reaching, executed = {i for i in everyone if single[n][i]}, {i for i in everyone if gain[i]}
        for kind in CLASSES:
            ranking = [i for i in s.order if s.rows[i]["class"] == kind]
            native = [s.z[i] for i in ranking]
            if "B" in fixes:
                ranking = moved(ranking, everyone, lambda i: i not in reaching)
            if "D" in fixes:
                ranking = moved(ranking, reaching, lambda i: i not in executed)
            if "Q" in fixes:
                ranking = moved(ranking, executed, lambda i: -single[n][i])
            if "M" in fixes:
                for part in set(group[n].values()):
                    ranking = moved(ranking, {i for i in executed if group[n].get(i) == part}, lambda i: -gain[i])
            if "R" in fixes:
                ranking = moved(ranking, everyone, lambda i: -gain[i])
            for i, z in zip(ranking, native):
                out[i] = z
        if "X" in fixes:
            ranking = sorted(sorted(range(s.n), key=lambda i: -out[i]), key=lambda i: -gain[i])
            for i, z in zip(ranking, sorted(out, reverse=True)):
                out[i] = z
        return out

    def value(fixes: str) -> float:
        given = numbered([scores(n, fixes) for n in range(len(scenes))])
        return sum(average_precision(images, given, 100, False, CLASSES)) / 10

    table = {frozenset(c): value("".join(c)) for size in range(5) for c in combinations("BDQM", size)}
    shares = dict.fromkeys("BDQM", 0.0)
    for order in permutations("BDQM"):
        done = frozenset()
        for fix in order:
            shares[fix] += (table[done | {fix}] - table[done]) / 24
            done |= {fix}
    out = {"scores": table[frozenset()], **shares}
    before, fixes = table[frozenset("BDQM")], "BDQM"
    for step in "RXC":
        fixes += step
        now = value(fixes)
        out[step], before = now - before, now
    return out | {"oracle": before}


def wedge_share(lists: list[tuple[list, list]], iou, thresholds: list) -> float:
    """Hypotheses that overlap two others which do not overlap each other, in percent and averaged over thresholds.

    ``lists`` holds the boxes and the classes of every image.
    """
    centres = 0
    for boxes, kinds in lists:
        overlap = [
            [iou(a, b) if k != i and kinds[k] == kinds[i] else 0 for k, b in enumerate(boxes)] for i, a in enumerate(boxes)
        ]
        for u in thresholds:
            near = [sum(1 << k for k, v in enumerate(row) if v >= u) for row in overlap]
            centres += sum(any(row & ~near[a] & ~(1 << a) for a in bits(row)) for row in near)
    return float(100 * WEIGHT * centres / sum(len(boxes) for boxes, _ in lists))


def iterate(scenes: list[Scene], levels: dict[str, list[Fraction]], memory: list[tuple]) -> dict:
    """One training step from the formulas of the paper: loss terms and, by central differences, the gradient of the logits."""
    z = {(s.name, h): float(v["logit"]) for s in scenes for h, v in s.raw["hypotheses"].items()}
    target = {(s.name, h): float(t) for s in scenes for h, t in zip(s.names, levels[s.name])}
    kind = {(s.name, h): v["class"] for s in scenes for h, v in s.raw["hypotheses"].items()}
    normalizer = max(1.0, sum(target.values()))

    def entropy(z: dict) -> float:
        term = lambda v, t: math.log1p(math.exp(-abs(v))) + max(v, 0.0) - v * t  # noqa: E731
        return sum(term(v, target.get(key, 0.0)) for key, v in z.items()) / normalizer

    positive = [key for key, t in target.items() if t > 0]
    chosen = list(positive)
    for c in CLASSES:  # four background pairs per positive of a class, the best scored ones
        rest = sorted((key for key, t in target.items() if t == 0 and kind[key] == c), key=lambda key: -z[key])
        chosen += rest[: BACKGROUND * sum(kind[key] == c for key in positive)]

    def sorting(z: dict) -> float:
        errors = []
        for i in positive:
            total = weight = 0.0
            for k in chosen:
                if kind[k] == kind[i] and target[k] < target[i] - 1e-6:
                    gap = target[i] - target[k]
                    total, weight = total + gap * sigmoid((z[k] - z[i]) / SORT_WIDTH), weight + gap
            for old, t, c in memory:
                if c == kind[i] and abs(gap := target[i] - t) > 1e-6:
                    wrong = sigmoid((old - z[i]) / SORT_WIDTH)
                    total, weight = total + abs(gap) * (wrong if gap > 0 else 1 - wrong), weight + abs(gap)
            if weight:
                errors.append(total / weight)
        return sum(errors) / max(len(errors), 1)

    def slope(key: tuple, h: float = 1e-4) -> float:
        up, down = z | {key: z[key] + h}, z | {key: z[key] - h}
        return (entropy(up) - entropy(down) + SORT_WEIGHT * (sorting(up) - sorting(down))) / (2 * h)

    out = {
        "normalizer": normalizer, "cross_entropy": entropy(z), "level_sorting": sorting(z),
        "gradient": {s.name: {h: slope((s.name, h)) for h in s.all} for s in scenes},
    }  # fmt: skip
    memory += [(z[key], target[key], kind[key]) for key in chosen]
    return out


def together(scenes: list[Scene], records: dict[str, dict], split: list[list[str]]) -> dict:
    """Everything the pooled file holds. The projected target and its matchings are read from the checked records."""
    images = [listing(s) for s in scenes]
    levels = [[row["projected"] for row in records[s.name]["level"].values()] for s in scenes]
    table = {}
    for title, given in (("scores", [s.z for s in scenes]), ("levels", levels)):
        for matcher, exact in (("official", False), ("maximum_matching", True)):
            for budget in (2, 100):
                row = average_precision(images, given, budget, exact, CLASSES)
                table[f"{title}, {matcher}, {budget} per image"] = {"AP": sum(row) / 10, "by_threshold": dict(zip(STEPS, row))}
    objects = sum(s.m for s in scenes)
    unreached, short = (sum(100 * float(WEIGHT) * m[n] for s in scenes for m in s.family.missing) / objects for n in (0, 1))
    steps, memory, by_name = [], [], {s.name: s for s in scenes}
    for part in split:
        batch = [by_name[name] for name in part]
        effective = {s.name: [row["effective"] for row in records[s.name]["level"].values()] for s in batch}
        step = iterate(batch, effective, memory)
        hinge = 0.0
        for s in batch:
            for h, u, g in records[s.name]["training"]["hinge"]:
                overlap = s.overlap[s.names.index(h)][s.objects.index(g)]
                hinge += float(WEIGHT * max(Fraction(0), U[STEPS.index(u)] + MARGIN - overlap))
        steps.append({"scenes": part, **step, "support_hinge": hinge / step["normalizer"]})
    return {
        "evaluation": {
            "average_precision": table, "gap_accounting": accounting(scenes),
            "candidate_deficit": {"total": unreached + short, "unreached": unreached, "competition": short},
            "wedge_share": wedge_share(
                [([r["box"] for r in s.rows], [r["class"] for r in s.rows]) for s in scenes if "similarity" not in s.raw], iou, U
            ),
        },
        "training": steps,
    }  # fmt: skip


def pooled_problems(stored: dict, own: dict, names: list[str], tally: Counter) -> Iterator[str]:
    """Disagreements between the stored pooled results and this program's."""
    yield from same("pooled", sorted(stored), sorted(own), tally)
    yield from same("evaluation", stored["evaluation"], own["evaluation"], tally, 1e-6)
    if [n for step in stored["training"] for n in step["scenes"]] != names:
        yield "losses: the two steps do not cover the scenes"
    yield from same("losses", stored["training"], own["training"], tally, single)


# -- statements of the paper on these scenes ------------------------------------------------------------------------------
def statements(scenes: list[Scene], records: dict[str, dict], own: dict) -> Iterator[tuple[str, bool]]:
    """The propositions that a finite list can settle, decided by looking at every case."""
    ok = True
    for s in scenes:
        f = s.family
        value = [sum(table[t] for table in f.rank) for t in range(1 << s.n)]
        bound = [sum(min(k, r) for r in f.total) for k in range(s.n + 1)]
        ok &= all(value[t] <= bound[t.bit_count()] for t in range(1 << s.n))
        prefixes = [sum(1 << i for i in s.greedy[0][:k]) for k in range(len(s.greedy[0]) + 1)]
        ok &= all(value[t] == bound[t.bit_count()] for t in prefixes)
    yield "Proposition 1: no set of K hypotheses covers more than the first K that the oracle executes", ok

    ok = True
    for s in scenes:
        for hyps, _ in s.family.components:
            greedy = [d if hyps >> i & 1 else 0 for i, d in enumerate(s.greedy[1])]
            every = [tuple(c) for c in s.family.chains(hyps)]
            ok &= tuple(greedy) in every and len({tuple(sorted(c)) for c in every}) == 1
    yield "Theorem 2: the oracle returns a chain of bases, and all chains share the same levels", ok

    ok = True
    for c in CLASSES:
        for j in range(10):
            hits, misses = [], []
            for s in scenes:
                level = [row["projected"] for row in records[s.name]["level"].values()]
                order = sorted(range(s.n), key=lambda i: -level[i])
                hit = set(maximum_hits(s.family, order, j))
                for i in order:
                    if s.rows[i]["class"] == c:
                        (hits if i in hit else misses).append(level[i])
            ok &= min(hits, default=1) > max(misses, default=0) or not hits
    yield "Theorem 1: ranked by level, every hit of every scene stands before every miss, at each threshold", ok

    ok = all(
        len(official_hits(s.overlap, s.family, s.order[:k], j)) <= len(maximum_hits(s.family, s.order[:k], j))
        for s in scenes for k in range(s.n + 1) for j in range(10)
    )  # fmt: skip
    table = own["evaluation"]["average_precision"]
    ok &= all(table[name]["AP"] <= table[name.replace("official", "maximum_matching")]["AP"] + 1e-9 for name in table)
    yield "Proposition 2: the official matcher never counts more hits than a maximum matching, at any length of a ranking", ok


# -- program --------------------------------------------------------------------------------------------------------------
METHODS = {
    "ladder": "overlap of whole-pixel boxes in rational arithmetic",
    "left_out": "the same for boxes that stay out of the list",
    "executed": "Algorithm 1 on rank tables over all subsets (Hall)",
    "objective": "largest value over the list of all chains of bases",
    "level": "seven targets of every hypothesis, rule by rule",
    "assignment": "best of all matchings with one object per hypothesis",
    "thresholds": "ranks, matchings, free sets, missing objects and hits, set by set",
    "partner": "read off the matchings", "support": "read off the matchings",
    "components": "number of valid targets, reason, weak duality of the proof",
    "training": "both exceptions, box and hinge terms",
    "second_boxes": "free objects of the primaries, gate by gate",
    "evaluation": "AP, gap accounting, deficit and wedge share from their definitions",
    "losses": "formulas in double precision, gradient by central differences",
}  # fmt: skip


def load(path: Path):
    """JSON with decimals read as exact fractions."""
    return json.loads(path.read_text(), parse_float=Fraction)


def check_hashes(folder: Path) -> Iterator[str]:
    listed = dict(reversed(line.split("  ")) for line in (folder / "SHA256SUMS").read_text().splitlines())
    present = {p.relative_to(folder).as_posix() for p in (*folder.glob("*.json"), *folder.glob("records/*.json"))}
    if present != set(listed):
        yield f"files: {sorted(present ^ set(listed))} are not both present and listed"
    for name in sorted(present & set(listed)):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != listed[name]:
            yield f"files: {name} differs from its hash"


def check(folder: Path) -> tuple[list[str], Counter, list[Scene], list[tuple[str, bool]]]:
    """All problems of an artifact, with the number of values compared per topic."""
    tally: Counter = Counter()
    found = list(check_hashes(folder))
    scenes = [Scene(raw) for raw in load(folder / "scenes.json")]
    records = {s.name: load(folder / "records" / f"{s.name}.json") for s in scenes}
    for s in scenes:
        found += [f"{s.name}: {p}" for p in problems(s, records[s.name], tally)]
    if found:
        return found, tally, scenes, []
    stored = load(folder / "together.json")
    own = together(scenes, records, [step["scenes"] for step in stored["training"]])
    found += list(pooled_problems(stored, own, [s.name for s in scenes], tally))
    decided = list(statements(scenes, records, own))
    return found + [f"fails: {text}" for text, ok in decided if not ok], tally, scenes, decided


def main(argv: list[str]) -> int:
    folder = Path(argv[0]) if argv else HERE
    found, tally, scenes, decided = check(folder)
    print(f"{len(scenes)} synthetic scenes, {sum(len(s.all) for s in scenes)} hypotheses, {sum(s.m for s in scenes)} objects\n")
    for topic, method in METHODS.items():
        print(f"  {topic:13s}{tally[topic]:6d} values   {method}")
    print()
    for text, ok in decided:
        print(f"  {'holds' if ok else 'FAILS'}  {text}")
    if found:
        print(f"\n{len(found)} problems:")
        print("\n".join(f"  {p}" for p in found[:20]))
        return 1
    print(f"\nAll {sum(tally.values())} compared values agree.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
