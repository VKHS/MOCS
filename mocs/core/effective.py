"""Algorithm S1: the effective target of one image, on every admitted anchor-class pair.

The loss does not see the projected target alone. The effective target equals it on the admitted pairs, with two
stated exceptions: a host positive that the oracle leaves unexecuted keeps the host's classification target and
regression partner, and a hypothesis whose pairs execute in several classes keeps the largest level and zeroes the
others without recomputation. The strict target drops the first exception.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .target import ImageTarget


@dataclass
class Pairs:
    """Admitted anchor-class pairs of one image, primaries first."""

    anchor: np.ndarray
    cls: np.ndarray
    slot: np.ndarray
    """0 for the primary hypothesis of the anchor, 1 for its second hypothesis."""
    logit: np.ndarray
    host: np.ndarray
    """Whether the host's own assignment makes the pair positive (primaries only)."""
    host_target: np.ndarray
    host_partner: np.ndarray

    @property
    def size(self) -> int:
        return int(self.anchor.size)

    @property
    def hypothesis(self) -> np.ndarray:
        """Physical hypothesis of each pair: one box carries all class pairs of an anchor and slot."""
        return 2 * self.anchor + self.slot


@dataclass
class EffectiveTarget:
    """Classification targets of the admitted pairs and the regression terms they entail."""

    target: np.ndarray
    """``T_eff`` per admitted pair."""
    regress: np.ndarray
    """Rows ``(pair, object)``: the host's box loss of that pair's primary box, weighted by its target."""
    hinge: np.ndarray
    """Rows ``(pair, j, object)``: support pairs of the surviving primary carriers."""
    kept_host: np.ndarray
    """Pairs under exception 1."""
    zeroed: np.ndarray
    """Pairs that lost their level under exception 2."""


def resolve_classes(hypothesis: np.ndarray, target: np.ndarray, logit: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Exception 2: pairs that lose, i.e. positive pairs of a hypothesis other than its best one.

    The best pair has the largest target; ties go to the larger probability, then to the lower class index.
    """
    positive = np.flatnonzero(target > 0)
    if positive.size < 2:
        return np.zeros(0, dtype=np.int64)
    order = positive[np.lexsort((cls[positive], -logit[positive], -target[positive], hypothesis[positive]))]
    repeated = hypothesis[order][1:] == hypothesis[order][:-1]
    return np.sort(order[1:][repeated])


def effective_target(pairs: Pairs, oracle: ImageTarget, strict: bool = False) -> EffectiveTarget:
    """Lines 4-11 of Algorithm S1 for the admitted pairs of one image."""
    target = oracle.levels.astype(np.float64).copy()
    kept = np.zeros(0, dtype=np.int64)
    if not strict:
        kept = np.flatnonzero(pairs.host & (oracle.depth == 0))
        target[kept] = pairs.host_target[kept]
    zeroed = resolve_classes(pairs.hypothesis, target, pairs.logit, pairs.cls)
    target[zeroed] = 0.0

    survives = target > 0
    primary = pairs.slot == 0
    carrier = np.flatnonzero(survives & primary & (oracle.depth > 0))
    host_kept = kept[survives[kept] & (pairs.host_partner[kept] >= 0)]
    regress = np.concatenate([
        np.column_stack([carrier, oracle.partner[carrier]]),
        np.column_stack([host_kept, pairs.host_partner[host_kept]]),
    ]).astype(np.int64)  # fmt: skip
    hinge = oracle.support
    if hinge.size:
        hinge = hinge[(survives & primary)[hinge[:, 0]]]
    return EffectiveTarget(target, regress, hinge, kept, zeroed)


def admit(logits: np.ndarray, host: np.ndarray, floor: float = 1e-3, cap: int = 1000, union: bool = True) -> np.ndarray:
    """Line 1 of Algorithm S1 for one image: flat indices of the admitted anchor-class pairs.

    The ``cap`` most probable pairs above the probability floor, and the host's positives beyond the cap.
    """
    flat = np.asarray(logits, dtype=np.float64).ravel()
    above = np.flatnonzero(flat >= np.log(floor / (1.0 - floor)))
    if above.size > cap:
        above = above[np.argsort(-flat[above], kind="stable")[:cap]]
    if union:
        above = np.union1d(above, np.flatnonzero(np.asarray(host).ravel()))
    return np.sort(above)
