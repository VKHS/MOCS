"""The wedge share: how often one prediction overlaps two predictions that do not overlap each other.

A hypothesis can serve different objects at different thresholds only where the feasibility graph has such wedges. The
share needs predictions alone, so it can be read before labels or training are available.
"""

from __future__ import annotations

import numpy as np

from ..core.profile import Profile


def wedge_counts(similarity: np.ndarray, profile: Profile) -> np.ndarray:
    """Per threshold, the hypotheses of one list that are the centre of a wedge."""
    s = np.array(similarity, dtype=np.float64)
    np.fill_diagonal(s, -np.inf)
    out = np.zeros(profile.k, dtype=np.int64)
    for j, u in enumerate(profile.u):
        near = (s >= u).astype(np.int64)
        degree = near.sum(1)
        closed = (near * (near @ near)).sum(1)  # ordered pairs of neighbours that also overlap each other
        out[j] = int((closed < degree * (degree - 1)).sum())
    return out


def wedge_share(similarities: list[np.ndarray], classes: list[np.ndarray], profile: Profile) -> float:
    """``omega_K`` in points for the first ``K`` hypotheses of every image (already sorted and cut by the caller).

    Overlaps count within a class. The share is a ratio of sums over images.
    """
    centres, total = np.zeros(profile.k), 0
    for similarity, cls in zip(similarities, classes):
        same = np.asarray(cls)[:, None] == np.asarray(cls)[None, :]
        centres += wedge_counts(np.where(same, similarity, 0.0), profile)
        total += len(cls)
    return float(100 * np.dot(profile.omega, centres) / total) if total else float("nan")
