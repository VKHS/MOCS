"""The ladder graph of one image: a nested family of bipartite graphs between hypotheses and objects.

``depth[i, g]`` counts the active thresholds that the similarity of hypothesis ``i`` and object ``g`` reaches, so the
pair is an edge of the graph at threshold ``u_j`` (``j = 1..k``) exactly when ``depth[i, g] >= j``. A pair of different
classes has depth 0. Box IoU, keypoint OKS and mask IoU all enter through this one integer matrix; nothing below
this module looks at geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .profile import Profile


@dataclass
class LadderGraph:
    """Nested feasibility between ``H`` hypotheses and ``G`` objects over ``k`` thresholds."""

    depth: np.ndarray
    k: int
    similarity: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.depth = np.asarray(self.depth, dtype=np.int16)
        if self.depth.ndim != 2:
            raise ValueError("depth must be a hypotheses-by-objects matrix")
        if self.depth.size and (self.depth.min() < 0 or self.depth.max() > self.k):
            raise ValueError("ladder depths must lie in 0..k")

    @cached_property
    def rows(self) -> list[np.ndarray]:
        """Objects of every hypothesis, most similar first."""
        return [self._row(i) for i in range(self.depth.shape[0])]

    def _row(self, i: int) -> np.ndarray:
        """Objects of hypothesis ``i``, most similar first (ties: lower index), so paths prefer close partners."""
        reached = np.flatnonzero(self.depth[i] > 0)
        if reached.size < 2:
            return reached
        key = self.depth[i, reached] if self.similarity is None else self.similarity[i, reached]
        return reached[np.argsort([-float(v) for v in key], kind="stable")]

    # -- constructors ---------------------------------------------------------------------------------------------
    @classmethod
    def from_similarity(
        cls,
        similarity: np.ndarray,
        profile: Profile,
        hypothesis_class: np.ndarray | None = None,
        object_class: np.ndarray | None = None,
    ) -> "LadderGraph":
        """Threshold a similarity matrix (floats or exact rationals); pairs of different classes are infeasible."""
        similarity = np.asarray(similarity)
        depth = profile.depth(similarity)
        if hypothesis_class is not None and object_class is not None:
            same = np.asarray(hypothesis_class)[:, None] == np.asarray(object_class)[None, :]
            depth = np.where(same, depth, 0)
        return cls(depth, profile.k, similarity)

    @classmethod
    def from_neighbourhoods(cls, sets: list[list[set[int]]], n_objects: int) -> "LadderGraph":
        """Build from explicit neighbourhoods ``sets[i][j-1] = N_{u_j}(i)``; they must shrink as ``u`` grows."""
        k = len(sets[0]) if sets else 0
        depth = np.zeros((len(sets), n_objects), dtype=np.int16)
        for i, ladder in enumerate(sets):
            for j, objects in enumerate(ladder, start=1):
                for g in objects:
                    if depth[i, g] != j - 1:
                        raise ValueError(f"hypothesis {i} reaches object {g} at threshold {j} but not below it")
                    depth[i, g] = j
        return cls(depth, k)

    # -- queries --------------------------------------------------------------------------------------------------
    @property
    def n_hypotheses(self) -> int:
        return self.depth.shape[0]

    @property
    def n_objects(self) -> int:
        return self.depth.shape[1]

    def neighbours(self, i: int, j: int) -> list[int]:
        """``N_{u_j}(i)``: the objects hypothesis ``i`` can match at threshold ``j`` (1-based)."""
        return [int(g) for g in self.rows[i] if self.depth[i, g] >= j]

    def reachers(self, g: int, j: int) -> np.ndarray:
        """Hypotheses feasible for object ``g`` at threshold ``j``."""
        return np.flatnonzero(self.depth[:, g] >= j)

    def subgraph(self, hypotheses: np.ndarray, objects: np.ndarray | None = None) -> "LadderGraph":
        """Restriction to some hypotheses (repetitions allowed) and, optionally, some objects."""
        objects = np.arange(self.n_objects) if objects is None else np.asarray(objects, dtype=np.int64)
        hypotheses = np.asarray(hypotheses, dtype=np.int64)
        grid = np.ix_(hypotheses, objects)
        return LadderGraph(self.depth[grid], self.k, None if self.similarity is None else self.similarity[grid])

    def with_rows(self, depth_rows: np.ndarray, similarity_rows: np.ndarray | None = None) -> "LadderGraph":
        """Append hypotheses given by their depth rows."""
        rows = np.atleast_2d(np.asarray(depth_rows, dtype=np.int16))
        similarity = None
        if self.similarity is not None and similarity_rows is not None:
            similarity = np.vstack([self.similarity, np.atleast_2d(similarity_rows)])
        return LadderGraph(np.vstack([self.depth, rows]), self.k, similarity)

    def components(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Co-feasibility components at the lowest threshold, largest first.

        Hypotheses are adjacent when they can match a common object at ``u_min``. Each component is returned as
        (hypotheses, objects); background hypotheses and unreached objects belong to none.
        """
        n = self.n_hypotheses
        parent = list(range(n + self.n_objects))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, row in enumerate(self.rows):
            for g in row:
                a, b = find(i), find(n + int(g))
                if a != b:
                    parent[max(a, b)] = min(a, b)
        hyps: dict[int, list[int]] = {}
        objs: dict[int, list[int]] = {}
        for i, row in enumerate(self.rows):
            if row.size:
                hyps.setdefault(find(i), []).append(i)
        for g in range(self.n_objects):
            root = find(n + g)
            if root in hyps:
                objs.setdefault(root, []).append(g)
        parts = [(np.array(hyps[r], dtype=np.int64), np.array(objs[r], dtype=np.int64)) for r in hyps]
        return sorted(parts, key=lambda part: (-part[0].size * part[1].size, int(part[0][0])))
