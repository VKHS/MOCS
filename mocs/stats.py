"""Statistics of paired experiments: seed intervals, crossed bootstrap, equivalence, multiplicity, factorials."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, factorial

import numpy as np
from scipy import stats


@dataclass
class Interval:
    """A mean difference with its interval."""

    mean: float
    low: float
    high: float

    @property
    def decided(self) -> bool:
        """Whether the interval excludes zero. An undecided contrast is not evidence of equality."""
        return self.low > 0 or self.high < 0

    def __str__(self) -> str:
        return f"{self.mean:+.2f} [{self.low:.2f}, {self.high:.2f}]"


def paired_interval(treatment: np.ndarray, control: np.ndarray, level: float = 0.95) -> Interval:
    """Paired t-interval over seeds."""
    d = np.asarray(treatment, float) - np.asarray(control, float)
    half = stats.t.ppf(0.5 + level / 2, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
    return Interval(float(d.mean()), float(d.mean() - half), float(d.mean() + half))


def paired_p_value(treatment: np.ndarray, control: np.ndarray) -> float:
    """Two-sided p-value of the paired t-test."""
    return float(stats.ttest_rel(treatment, control).pvalue)


def p_from_interval(seeds: int, mean: float, low: float, high: float, level: float = 0.95) -> float:
    """Two-sided p-value of a paired t-test known only through its interval."""
    error = (high - low) / 2 / stats.t.ppf(0.5 + level / 2, seeds - 1)
    return float(2 * stats.t.sf(abs(mean) / error, seeds - 1))


def equivalence(treatment: np.ndarray, control: np.ndarray, margin: float) -> float:
    """Larger p-value of the two one-sided tests of ``|difference| < margin``; small values support equivalence."""
    d = np.asarray(treatment, float) - np.asarray(control, float)
    error = d.std(ddof=1) / np.sqrt(d.size)
    low = stats.t.sf((d.mean() + margin) / error, d.size - 1)
    high = stats.t.cdf((d.mean() - margin) / error, d.size - 1)
    return float(max(low, high))


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((p.size - np.arange(p.size)) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def crossed_bootstrap(
    statistic, n_seeds: int, n_images: int, replicates: int = 2000, level: float = 0.97, blocks: int = 50,
    rng: np.random.Generator | None = None,
) -> Interval:  # fmt: skip
    """BCa interval that resamples seeds and images together.

    ``statistic(seed_weights, image_weights)`` returns the mean paired difference when seed ``s`` and image ``x`` enter with
    the given integer multiplicities. The acceleration comes from a two-way jackknife over seeds and image blocks.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    one_seed, one_image = np.ones(n_seeds), np.ones(n_images)
    estimate = statistic(one_seed, one_image)
    draws = np.empty(replicates)
    for b in range(replicates):
        seeds = np.bincount(rng.integers(0, n_seeds, n_seeds), minlength=n_seeds)
        images = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
        draws[b] = statistic(seeds, images)
    share = np.clip((draws < estimate).mean() + 0.5 * (draws == estimate).mean(), 1 / replicates, 1 - 1 / replicates)
    bias = stats.norm.ppf(share)
    leave = []
    for s in range(n_seeds):
        w = one_seed.copy()
        w[s] = 0
        leave.append(statistic(w, one_image))
    cubes, squares = _jackknife(np.array(leave))
    leave = []
    for part in np.array_split(rng.permutation(n_images), min(blocks, n_images)):
        w = one_image.copy()
        w[part] = 0
        leave.append(statistic(one_seed, w))
    more_cubes, more_squares = _jackknife(np.array(leave))
    denominator = 6 * (squares + more_squares) ** 1.5
    acceleration = (cubes + more_cubes) / denominator if denominator > 0 else 0.0
    quantiles = []
    for tail in ((1 - level) / 2, (1 + level) / 2):
        z = bias + stats.norm.ppf(tail)
        quantiles.append(stats.norm.cdf(bias + z / (1 - acceleration * z)))
    low, high = np.quantile(draws, quantiles)
    return Interval(float(estimate), float(low), float(high))


def _jackknife(values: np.ndarray) -> tuple[float, float]:
    n = values.size
    influence = (n - 1) * (values.mean() - values) / n
    return float((influence**3).sum()), float((influence**2).sum())


def shapley(table: dict[frozenset, float]) -> dict[str, float]:
    """Shapley values of a coalition table (one value per subset of the factors)."""
    factors = sorted(max(table, key=len))
    n = len(factors)
    out = {}
    for f in factors:
        rest = [g for g in factors if g != f]
        out[f] = sum(
            factorial(size) * factorial(n - size - 1) / factorial(n)
            * (table[frozenset(s) | {f}] - table[frozenset(s)])
            for size in range(n) for s in combinations(rest, size)
        )  # fmt: skip
    return out


def interaction(table: dict[frozenset, float], pair: tuple[str, str]) -> float:
    """Shapley interaction index of two factors."""
    factors = sorted(max(table, key=len))
    rest = [g for g in factors if g not in pair]
    n, (a, b) = len(factors), pair
    return sum(
        (table[frozenset(s) | {a, b}] - table[frozenset(s) | {a}] - table[frozenset(s) | {b}] + table[frozenset(s)])
        / ((n - 1) * comb(n - 2, size))
        for size in range(n - 1) for s in combinations(rest, size)
    )  # fmt: skip
