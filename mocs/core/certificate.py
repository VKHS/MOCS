"""Replayable certificates of the projection.

A certificate stores a component (ladder depths, profile, logits on a decimal grid), the returned chain and one dual
vector per leaf of the search tree. :func:`check_certificate` recomputes everything from these data alone, in rational
arithmetic and with its own construction of the rows: that the chain is a chain of bases, that the leaves partition
the root box, that every leaf's dual bounds the program, and the gap between the largest leaf bound and the chain.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from math import lcm
from pathlib import Path


@dataclass
class Leaf:
    """A node of the search tree that was not branched further."""

    path: list[tuple[int, int, int]]
    """Branching decisions ``(hypothesis, threshold, value)`` from the root to the leaf."""
    kind: str
    """``bound`` (the dual bounds the objective) or ``empty`` (the dual proves the node infeasible)."""
    dual: list[int]


@dataclass
class Certificate:
    """Everything needed to verify a projected target without a solver."""

    depth_matrix: list[list[int]]
    k: int
    weights: list[str]
    logits: list[int]
    decimals: int
    chain: list[int]
    leaves: list[Leaf] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Certificate":
        raw = json.loads(Path(path).read_text())
        raw["leaves"] = [Leaf([tuple(p) for p in leaf["path"]], leaf["kind"], leaf["dual"]) for leaf in raw["leaves"]]
        return cls(**raw)


@dataclass
class Verdict:
    """What the checker recomputed."""

    valid_chain: bool
    partition: bool
    bound: Fraction
    value: Fraction

    @property
    def gap(self) -> Fraction:
        return max(Fraction(0), self.bound - self.value)

    @property
    def accepted(self) -> bool:
        return self.valid_chain and self.partition


def _rank_and_match(depth: list[list[int]], members: list[int], j: int) -> int:
    """Kuhn's algorithm, written independently of the package's matching module."""
    holder: dict[int, int] = {}

    def place(i: int, seen: set[int]) -> bool:
        for g, d in enumerate(depth[i]):
            if d >= j and g not in seen:
                seen.add(g)
                if g not in holder or place(holder[g], seen):
                    holder[g] = i
                    return True
        return False

    return sum(place(i, set()) for i in members)


def _partitions(leaves: list[list[tuple[int, int, int]]]) -> bool:
    """Whether the leaves of a binary tree cover its root box: every decision appears with both outcomes."""
    if len(leaves) == 1:
        return not leaves[0]
    if any(not path for path in leaves):
        return False
    i, j, _ = leaves[0][0]
    if any(path[0][:2] != (i, j) for path in leaves):
        return False
    halves = [[path[1:] for path in leaves if path[0][2] == value] for value in (0, 1)]
    return all(halves) and all(_partitions(half) for half in halves)


def check_certificate(certificate: Certificate) -> Verdict:
    """Verify a certificate; the gap it reports bounds the excess loss of the stored chain over the projection."""
    depth, k = certificate.depth_matrix, certificate.k
    omega = [Fraction(w) for w in certificate.weights]
    z = [Fraction(v, 10**certificate.decimals) for v in certificate.logits]
    n, m = len(depth), len(depth[0]) if depth else 0
    everyone = list(range(n))
    rank = {j: _rank_and_match(depth, everyone, j) for j in range(1, k + 1)}
    chain = certificate.chain
    valid = all(
        len(members := [i for i in everyone if chain[i] >= j]) == rank[j] and _rank_and_match(depth, members, j) == rank[j]
        for j in range(1, k + 1)
    )
    value = sum((omega[j - 1] * z[i] for i in everyone for j in range(1, chain[i] + 1)), Fraction(0))

    reach = [max(row, default=0) for row in depth]
    links = [(i, j) for i in everyone for j in range(1, reach[i] + 1)]
    rank_rows = [j for j in range(1, k + 1) if rank[j] > 0]
    capacity = [(j, g) for j in range(1, k + 1) for g in range(m) if any(depth[i][g] >= j for i in everyone)]
    precedence = [(i, j) for (i, j) in links if j + 1 <= reach[i]]
    grid = Fraction(1, lcm(*(w.denominator for w in omega)) * 10**certificate.decimals)

    best: Fraction | None = None
    for leaf in certificate.leaves:
        low = dict.fromkeys(links, 0)
        high = dict.fromkeys(links, 1)
        for i, j, value_fixed in leaf.path:
            for t in range(1, j + 1) if value_fixed else range(j, reach[i] + 1):
                (low if value_fixed else high)[i, t] = value_fixed
        if any(low[key] > high[key] for key in links):
            continue
        size = [len(links), len(rank_rows), len(capacity), len(precedence)]
        if len(leaf.dual) != sum(size):
            return Verdict(valid, False, Fraction(0), value)
        cuts = [sum(size[:b]) for b in range(5)]
        blocks = [[v * grid for v in leaf.dual[a:b]] for a, b in zip(cuts, cuts[1:])]
        link = dict(zip(links, blocks[0]))
        rho = dict(zip(rank_rows, blocks[1]))
        cap = dict(zip(capacity, blocks[2]))
        pre = dict(zip(precedence, blocks[3]))
        if any(v < 0 for v in [*cap.values(), *pre.values()]):
            return Verdict(valid, False, Fraction(0), value)
        bound = sum((rank[j] * v for j, v in rho.items()), Fraction(0)) + sum(cap.values(), Fraction(0))
        for i, j in links:
            cost = omega[j - 1] * z[i] if leaf.kind == "bound" else Fraction(0)
            reduced = cost + link[i, j] - rho.get(j, 0) - pre.get((i, j - 1), 0) + pre.get((i, j), 0)
            bound += max(low[i, j] * reduced, high[i, j] * reduced)
            for g in range(m):
                if depth[i][g] >= j:
                    bound += max(Fraction(0), -link[i, j] - cap[j, g])
        if leaf.kind == "empty":
            if bound >= 0:
                return Verdict(valid, False, Fraction(0), value)
        else:
            best = bound if best is None else max(best, bound)
    covered = _partitions([list(leaf.path) for leaf in certificate.leaves]) if certificate.leaves else False
    return Verdict(valid, covered, best if best is not None else value, value)
