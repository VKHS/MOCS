"""Threshold profiles: the ladder of thresholds a metric averages over, and the levels it induces.

A profile is a set of thresholds ``u_1 < ... < u_k`` with positive weights ``w_1, ..., w_k`` that sum to one.
Only active thresholds (positive weight) are stored, so every basis chain and every solver constraint in the
package is indexed by them. The *level* of threshold ``u_j`` is the cumulative weight ``Theta_j = w_1 + ... + w_j``;
``Theta_0 = 0`` is the level of an unexecuted hypothesis.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import lcm

import numpy as np

Number = int | float | Fraction

COCO_THRESHOLDS: tuple[Fraction, ...] = tuple(Fraction(50 + 5 * j, 100) for j in range(10))


def as_fraction(value: Number, max_denominator: int = 10**6) -> Fraction:
    """Read a weight or a threshold as the rational number it stands for (0.1 becomes 1/10)."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(value).limit_denominator(max_denominator)


@dataclass(frozen=True)
class Profile:
    """Active thresholds in ascending order with their weights, both stored as exact rationals."""

    thresholds: tuple[Fraction, ...]
    weights: tuple[Fraction, ...]
    name: str = "custom"

    def __post_init__(self) -> None:
        if len(self.thresholds) != len(self.weights) or not self.thresholds:
            raise ValueError("a profile needs one positive weight per threshold")
        if any(b <= a for a, b in zip(self.thresholds, self.thresholds[1:])):
            raise ValueError("thresholds must be strictly increasing")
        if any(w <= 0 for w in self.weights):
            raise ValueError("only active thresholds (positive weight) belong to a profile")
        if sum(self.weights) != 1:
            raise ValueError(f"weights must sum to one, got {sum(self.weights)}")

    # -- constructors ---------------------------------------------------------------------------------------------
    @classmethod
    def ap(cls) -> "Profile":
        """COCO-style AP: ten thresholds 0.50, 0.55, ..., 0.95 with weight 1/10 each."""
        return cls(COCO_THRESHOLDS, (Fraction(1, 10),) * 10, "ap")

    @classmethod
    def ap50(cls) -> "Profile":
        """The point mass at 0.5, for AP50, MR^-2 and JI."""
        return cls((Fraction(1, 2),), (Fraction(1),), "ap50")

    @classmethod
    def of(cls, thresholds: Iterable[Number], weights: Iterable[Number] | None = None, name: str = "custom") -> "Profile":
        """Build a profile from raw numbers: inactive thresholds are dropped and the weights normalized."""
        us = [as_fraction(u) for u in thresholds]
        ws = [Fraction(1)] * len(us) if weights is None else [as_fraction(w) for w in weights]
        if len(us) != len(ws):
            raise ValueError("thresholds and weights differ in length")
        pairs = sorted((u, w) for u, w in zip(us, ws) if w > 0)
        total = sum(w for _, w in pairs)
        return cls(tuple(u for u, _ in pairs), tuple(w / total for _, w in pairs), name)

    @classmethod
    def named(cls, name: str) -> "Profile":
        """Look a profile up by the name used in configuration files."""
        try:
            return {"ap": cls.ap, "ap50": cls.ap50}[name.lower()]()
        except KeyError as error:
            raise ValueError(f"unknown profile {name!r}; use 'ap' or 'ap50'") from error

    # -- derived quantities ---------------------------------------------------------------------------------------
    @property
    def k(self) -> int:
        """Number of active thresholds."""
        return len(self.thresholds)

    @cached_property
    def u(self) -> np.ndarray:
        """Thresholds as floats."""
        return np.array([float(x) for x in self.thresholds])

    @cached_property
    def omega(self) -> np.ndarray:
        """Weights as floats."""
        return np.array([float(x) for x in self.weights])

    @cached_property
    def exact_levels(self) -> tuple[Fraction, ...]:
        """``(Theta_0, ..., Theta_k)`` as rationals; ``Theta_0 = 0`` and ``Theta_k = 1``."""
        out = [Fraction(0)]
        for w in self.weights:
            out.append(out[-1] + w)
        return tuple(out)

    @cached_property
    def levels(self) -> np.ndarray:
        """``(Theta_0, ..., Theta_k)`` as floats, each the nearest float to the exact level."""
        return np.array([float(x) for x in self.exact_levels])

    @property
    def omega_min(self) -> float:
        """The smallest gap between two distinct levels."""
        return float(min(self.weights))

    @cached_property
    def denominator(self) -> int:
        """Common denominator of the weights, used by the exact integer arithmetic of the certificates."""
        return lcm(*(w.denominator for w in self.weights))

    def depth(self, similarity: np.ndarray | Sequence[Sequence[Number]]) -> np.ndarray:
        """Ladder depth of similarities: how many active thresholds each value reaches (0 to k).

        Feasibility is nested, so the thresholds at which a pair is feasible are always ``u_1, ..., u_depth`` and
        one integer per pair describes the whole family of graphs. Rationals are compared exactly.
        """
        array = np.asarray(similarity)
        if array.dtype == object:
            flat = [sum(1 for u in self.thresholds if as_exact(s) >= u) for s in array.ravel()]
            return np.array(flat, dtype=np.int16).reshape(array.shape)
        return np.searchsorted(self.u, array, side="right").astype(np.int16)

    def level_of(self, depth: np.ndarray) -> np.ndarray:
        """Map ladder depths to levels ``Theta_depth``."""
        return self.levels[np.asarray(depth, dtype=np.int64)]


def as_exact(value: Number) -> Fraction:
    """Exact rational of a number, floats included (a float is a dyadic rational)."""
    return value if isinstance(value, Fraction) else Fraction(value)
