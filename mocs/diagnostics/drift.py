"""Consistency of a target with a moving list: the fit bound and the drift certificate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.graph import LadderGraph
from ..core.matching import coverage
from ..core.oracle import best_value
from ..core.profile import Profile


def drift_weights(before: LadderGraph, after: LadderGraph, profile: Profile) -> np.ndarray:
    """``a_i``: profile weight of the thresholds at which hypothesis ``i`` changes its set of feasible objects."""
    out = np.zeros(before.n_hypotheses)
    for j in range(1, profile.k + 1):
        out += profile.omega[j - 1] * ((before.depth >= j) != (after.depth >= j)).any(axis=1)
    return out


def drift_certificate(before: LadderGraph, after: LadderGraph, profile: Profile, budget: int) -> float:
    """Sum of the ``K`` largest drift weights: no set of ``K`` hypotheses changes its coverage by more."""
    return float(np.sort(drift_weights(before, after, profile))[::-1][:budget].sum())


def divergence(target: np.ndarray, probability: np.ndarray) -> float:
    """``D(T, p) = sum_i KL(T_i || p_i)`` in nats."""
    t = np.asarray(target, dtype=np.float64)
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1 - 1e-12)
    first = np.where(t > 0, t * np.log(np.maximum(t, 1e-300) / p), 0.0)
    second = np.where(t < 1, (1 - t) * np.log(np.maximum(1 - t, 1e-300) / (1 - p)), 0.0)
    return float((first + second).sum())


@dataclass
class RegretBound:
    """The realized coverage regret of the top-``K`` predictions and the two terms that bound it."""

    regret: float
    fit: float
    drift: float

    @property
    def holds(self) -> bool:
        return self.regret <= self.fit + self.drift + 1e-9


def regret_bound(
    before: LadderGraph, after: LadderGraph, target: np.ndarray, probability: np.ndarray, profile: Profile, budget: int
) -> RegretBound:
    """``0 <= V_K - F(S_K) <= sqrt(K D(T, p)) + 2 eta`` on the list after an update, for a target valid before it."""
    top = np.argsort(-np.asarray(probability), kind="stable")[:budget]
    regret = best_value(after, profile, budget) - coverage(after, profile.omega, top)
    fit = float(np.sqrt(budget * divergence(target, probability)))
    return RegretBound(regret, fit, 2 * drift_certificate(before, after, profile, budget))
