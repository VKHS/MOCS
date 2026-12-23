"""Labelling images at training speed.

:func:`label_image` takes the sparse edge list that the feasibility kernel returns and produces the same
:class:`~mocs.core.target.ImageTarget` as the reference in :mod:`mocs.core.target`. The compiled kernel runs the
oracle, the coherent matchings, the free sets and the optimality tests for all components in one call; only the
components that no test closes reach the certified search in Python.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from .. import native
from .chains import coherent_matchings
from .graph import LadderGraph
from .oracle import convention
from .profile import Profile
from .projection import SolverOptions, project_component
from .target import ImageTarget, generate, matching_target

S = TypeVar("S")
R = TypeVar("R")


@dataclass
class SparseLadder:
    """Edges of a ladder graph in compressed rows, the objects of a row by decreasing similarity."""

    n_hypotheses: int
    n_objects: int
    k: int
    row_ptr: np.ndarray
    col: np.ndarray
    deep: np.ndarray
    similarity: np.ndarray

    @classmethod
    def from_edges(
        cls, n_hypotheses: int, n_objects: int, profile: Profile, hyp: np.ndarray, obj: np.ndarray, similarity: np.ndarray
    ) -> "SparseLadder":
        """Build from an unordered edge list; pairs below the lowest threshold are dropped."""
        deep = profile.depth(np.asarray(similarity, dtype=np.float64))
        keep = deep > 0
        hyp, obj, similarity, deep = hyp[keep], obj[keep], np.asarray(similarity, dtype=np.float64)[keep], deep[keep]
        order = np.lexsort((obj, -similarity, hyp))
        counts = np.bincount(hyp, minlength=n_hypotheses)
        return cls(
            n_hypotheses, n_objects, profile.k,
            np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            obj[order].astype(np.int32), deep[order].astype(np.uint8), similarity[order],
        )  # fmt: skip

    @classmethod
    def from_graph(cls, graph: LadderGraph) -> "SparseLadder":
        """Compress a dense ladder graph, keeping its row order."""
        sizes = [row.size for row in graph.rows]
        col = np.concatenate(graph.rows) if graph.rows else np.zeros(0)
        hyp = np.repeat(np.arange(graph.n_hypotheses), sizes)
        col = col.astype(np.int32)
        sim = graph.depth[hyp, col] if graph.similarity is None else graph.similarity[hyp, col].astype(np.float64)
        return cls(
            graph.n_hypotheses, graph.n_objects, graph.k, np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
            col, graph.depth[hyp, col].astype(np.uint8), sim.astype(np.float64),
        )  # fmt: skip

    def dense(self, hyps: np.ndarray | None = None, objs: np.ndarray | None = None) -> LadderGraph:
        """Dense ladder graph of the given hypotheses and objects (all by default)."""
        hyps = np.arange(self.n_hypotheses) if hyps is None else hyps
        objs = np.arange(self.n_objects) if objs is None else objs
        position = np.full(self.n_objects, -1, dtype=np.int64)
        position[objs] = np.arange(objs.size)
        depth = np.zeros((hyps.size, objs.size), dtype=np.int16)
        similarity = np.zeros((hyps.size, objs.size))
        for a, i in enumerate(hyps):
            span = slice(self.row_ptr[i], self.row_ptr[i + 1])
            depth[a, position[self.col[span]]] = self.deep[span]
            similarity[a, position[self.col[span]]] = self.similarity[span]
        return LadderGraph(depth, self.k, similarity)


@dataclass
class Labelling:
    """Raw output of the compiled kernel."""

    depth: np.ndarray
    family: np.ndarray
    """``family[j-1, i]``: object matched to hypothesis ``i`` at threshold ``j``, -1 if none."""
    free: np.ndarray
    component_of_hyp: np.ndarray
    component_of_obj: np.ndarray
    verdict: np.ndarray


def kernel_label(ladder: SparseLadder, order: np.ndarray, test: bool = True) -> Labelling:
    """Run the compiled kernel on one image."""
    handle = native.library()
    if handle is None:
        raise RuntimeError("the compiled kernel is not available")
    n, m, k = ladder.n_hypotheses, ladder.n_objects, ladder.k
    depth, family = np.empty(n, dtype=np.int32), np.empty((k, n), dtype=np.int32)
    free = np.empty((k, m), dtype=np.uint8)
    of_hyp, of_obj, verdict = np.empty(n, dtype=np.int32), np.empty(m, dtype=np.int32), np.zeros(max(n, 1), dtype=np.int32)
    count = handle.mocs_label(
        n, m, k, ladder.row_ptr, ladder.col, ladder.deep, np.asarray(order, dtype=np.int32), int(test),
        depth, family, free, of_hyp, of_obj, verdict,
    )  # fmt: skip
    return Labelling(depth.astype(np.int64), family, free.astype(bool), of_hyp, of_obj, verdict[:count])


def label_image(
    ladder: SparseLadder,
    profile: Profile,
    logits: np.ndarray,
    native_scores: np.ndarray | None = None,
    generator: str = "projection",
    options: SolverOptions = SolverOptions(),
) -> ImageTarget:
    """Algorithm 2 on one image; identical to :func:`mocs.core.target.matching_target` on the same graph."""
    logits = np.asarray(logits, dtype=np.float64)
    if not native.available():
        return matching_target(ladder.dense(), profile, logits, native_scores, generator, options)
    order = convention(native_scores) if generator == "native" else convention(logits, native_scores)
    raw = kernel_label(ladder, order, test=generator not in ("greedy", "native"))
    depth, family, free = raw.depth, raw.family, raw.free
    gap, how = 0.0, Counter()
    for c, code in enumerate(raw.verdict):
        verdict = native.VERDICTS[int(code)]
        if generator in ("greedy", "native"):
            how[generator] += 1
            continue
        if verdict != "search":
            how[verdict] += 1
            continue
        hyps, objs = np.flatnonzero(raw.component_of_hyp == c), np.flatnonzero(raw.component_of_obj == c)
        part = ladder.dense(hyps, objs)
        z = logits[hyps]
        nat = None if native_scores is None else np.asarray(native_scores)[hyps]
        if generator == "projection":
            target = project_component(part, profile, z, nat, options, greedy=depth[hyps])
        else:
            target = generate(part, profile, z, nat, generator, options)
        how[target.how] += 1
        gap += target.gap
        if not np.array_equal(target.depth, depth[hyps]):
            depth[hyps] = target.depth
            for j, matching in enumerate(coherent_matchings(part, target.depth, convention(z, nat))):
                family[j, hyps] = np.where(matching.of_hyp >= 0, objs[matching.of_hyp], -1)
    partner = np.full(depth.size, -1, dtype=np.int64)
    held = np.flatnonzero(depth > 0)
    partner[held] = family[depth[held] - 1, held]
    below = np.arange(ladder.k)[:, None] < (depth - 1)[None, :]
    levels_down, rows = np.nonzero(below & (family >= 0) & (family != partner[None, :]))
    support = np.column_stack([rows, levels_down + 1, family[levels_down, rows]]).astype(np.int64)
    support = support[np.lexsort((support[:, 1], support[:, 0]))]
    return ImageTarget(depth, profile.level_of(depth), partner, support, free, gap, how)


class Labeller:
    """Thread pool that labels the images of a batch, the largest first.

    The compiled kernel releases the interpreter lock, so threads scale on the part of the work that every image needs.
    """

    def __init__(self, workers: int = 8) -> None:
        self.workers = max(1, workers)
        self._pool: ThreadPoolExecutor | None = None

    def map(self, function: Callable[[S], R], jobs: Iterable[S], cost: Callable[[S], float]) -> list[R]:
        """Apply ``function`` to every job, scheduling by decreasing cost and returning results in input order."""
        jobs = list(jobs)
        if self.workers == 1 or len(jobs) < 2:
            return [function(job) for job in jobs]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="mocs")
        ranked = sorted(range(len(jobs)), key=lambda t: -cost(jobs[t]))
        futures = {t: self._pool.submit(function, jobs[t]) for t in ranked}
        return [futures[t].result() for t in range(len(jobs))]

    def __getstate__(self) -> dict:
        return {"workers": self.workers, "_pool": None}
