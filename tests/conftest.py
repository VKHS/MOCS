"""Shared fixtures: random ladder graphs and small synthetic batches."""

from __future__ import annotations

import numpy as np
import pytest

from mocs.core.graph import LadderGraph
from mocs.core.profile import Profile

AP = Profile.ap()


def similarity_matrix(rng: np.random.Generator, hyps: int, objs: int, density: float = 0.3) -> np.ndarray:
    """Similarities that are zero with probability ``1 - density`` and uniform on [0.4, 1] otherwise."""
    return np.where(rng.random((hyps, objs)) < density, rng.uniform(0.4, 1, (hyps, objs)), 0)


def random_graph(rng: np.random.Generator, hyps: int, objs: int, density: float = 0.3) -> LadderGraph:
    return LadderGraph.from_similarity(similarity_matrix(rng, hyps, objs, density), AP)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
