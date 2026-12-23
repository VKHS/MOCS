"""From one batch of predictions to effective targets: admission, feasibility, labelling, regression partners.

The builder is independent of the detector. A host hands over the detached logits of its end-to-end head, its own
assignment, the objects and a similarity kernel; it gets back the classification targets of every anchor-class pair
and index lists for the regression terms. Admission and feasibility run on the training device in one batched kernel
that returns sparse edges; the matching problems run on CPU threads, the largest image first.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from .. import native
from ..config import MOCSConfig
from ..core.assignment import assign
from ..core.effective import Pairs, effective_target
from ..core.engine import Labeller, SparseLadder, kernel_label, label_image
from ..core.oracle import convention
from ..core.profile import Profile
from ..core.second import reference_chain
from ..core.target import ImageTarget
from .similarity import Similarity


@dataclass
class HostAssignment:
    """The host's own one-to-one assignment and classification target."""

    positive: Tensor
    """``(B, A)`` boolean: anchors the host makes positive."""
    partner: Tensor
    """``(B, A)`` index of the assigned object (any value where not positive)."""
    target: Tensor
    """``(B, A, C)`` classification target ``T_host``."""


@dataclass
class Objects:
    """Ground truth of the batch, padded to the largest image."""

    label: Tensor
    """``(B, G)`` class indices."""
    valid: Tensor
    """``(B, G)`` boolean mask of real objects."""


@dataclass
class BatchTargets:
    """What the loss consumes. Index rows are ``(image, anchor, ...)`` long tensors on the training device."""

    pairs: Tensor
    """Rows ``(b, a, c, slot)``: the admitted anchor-class pairs, ``slot`` 1 for second hypotheses."""
    level: Tensor
    """``(P,)`` effective target of every admitted pair."""
    target: Tensor
    """``(B, A, C)`` effective classification target of the primary hypotheses, admitted or not."""
    regress: Tensor
    """Rows ``(b, a, g)``: primary boxes regressed with the host's loss, weighted by their target."""
    hinge: Tensor
    """Rows ``(b, a, j, g)``: support pairs, ``j`` the 1-based threshold index."""
    target2: Tensor | None = None
    """``(B, A, C)`` effective target of the second hypotheses."""
    regress2: Tensor | None = None
    """Rows ``(b, a, g)``: destinations of the second boxes."""
    mass: Tensor | None = None
    """``(B,)`` total target mass per image."""
    stats: Counter = field(default_factory=Counter)


@dataclass
class _ImageJob:
    """CPU-side data of one image."""

    pairs: Pairs
    edge_pair: np.ndarray
    edge_object: np.ndarray
    edge_similarity: np.ndarray
    n_objects: int


@dataclass
class _ImageResult:
    target: np.ndarray
    regress: np.ndarray
    hinge: np.ndarray
    second: np.ndarray
    stats: Counter


class TargetBuilder:
    """Computes the effective targets of a batch under a configuration."""

    def __init__(self, config: MOCSConfig) -> None:
        self.config = config
        self.profile: Profile = config.omega
        self.labeller = Labeller(config.workers)

    # -- device side ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(
        self, logits: Tensor, host: HostAssignment, objects: Objects, similarity: Similarity,
        logits2: Tensor | None = None, similarity2: Similarity | None = None,
    ) -> BatchTargets:  # fmt: skip
        """Label one batch. ``logits`` are ``(B, A, C)`` and detached inside; the second set enters MOCS-2 only."""
        cfg = self.config
        batch, anchors, classes = logits.shape
        device = logits.device
        positive_pair = torch.zeros_like(logits, dtype=torch.bool)
        hb, ha = torch.nonzero(host.positive, as_tuple=True)
        hg = host.partner[hb, ha].long()
        positive_pair[hb, ha, objects.label[hb, hg].long()] = True

        first = self._admit(logits.detach().float(), positive_pair if cfg.union else None)
        blocks = [(first, logits, similarity, 0)]
        if logits2 is not None and cfg.has_second:
            blocks.append((self._admit(logits2.detach().float(), None), logits2, similarity2, 1))

        columns: list[list[np.ndarray]] = []
        edges: list[list[np.ndarray]] = []
        offset = 0
        lowest = min(float(self.profile.u[0]), cfg.gate) if cfg.has_second else float(self.profile.u[0])
        for index, scores, kernel, slot in blocks:
            b, a, c = index[:, 0], index[:, 1], index[:, 2]
            unique, inverse = torch.unique(b * anchors + a, return_inverse=True)
            values = kernel.matrix(unique // anchors, unique % anchors)
            feasible = (objects.label[b].long() == c[:, None]) & objects.valid[b]
            keep = feasible & (values[inverse] >= lowest)
            row, g = torch.nonzero(keep, as_tuple=True)
            is_host = positive_pair[b, a, c] if slot == 0 else torch.zeros_like(b, dtype=torch.bool)
            partner = torch.where(is_host, host.partner[b, a].long(), -1)
            columns.append(_to_numpy(
                b, a, c, torch.full_like(b, slot), scores.detach()[b, a, c].double(), is_host,
                host.target[b, a, c].double() if slot == 0 else torch.zeros_like(b, dtype=torch.double), partner,
            ))  # fmt: skip
            edges.append(_to_numpy(row + offset, g, values[inverse[row], g].double()))
            offset += index.shape[0]
        merged = [np.concatenate(parts) for parts in zip(*columns)]
        pair, obj, sim = (np.concatenate(parts) for parts in zip(*edges))

        slots = torch.arange(1, objects.valid.shape[1] + 1, device=device)
        used = (objects.valid * slots).amax(1).tolist() if slots.numel() else [0] * batch
        jobs = self._split(merged, pair, obj, sim, batch, used)
        results = self.labeller.map(self._label, jobs, cost=lambda job: job.edge_pair.size)
        return self._assemble(jobs, results, host, logits, logits2, device)

    def _admit(self, logits: Tensor, forced: Tensor | None) -> Tensor:
        """Rows ``(b, a, c)``: the top pairs above the floor per image, and the host's positives beyond the cap."""
        cfg = self.config
        flat = logits.flatten(1)
        count = min(cfg.cap, flat.shape[1])
        values, where = flat.topk(count, dim=1, sorted=False)
        chosen = torch.zeros_like(flat, dtype=torch.bool)
        chosen.scatter_(1, where, values >= float(np.log(cfg.floor / (1.0 - cfg.floor))))
        if forced is not None:
            chosen |= forced.flatten(1)
        b, position = torch.nonzero(chosen, as_tuple=True)
        classes = logits.shape[2]
        return torch.stack([b, position // classes, position % classes], dim=1)

    # -- host side ------------------------------------------------------------------------------------------------
    @staticmethod
    def _split(
        merged: list[np.ndarray], pair: np.ndarray, obj: np.ndarray, sim: np.ndarray, batch: int, n_objects: list[int]
    ) -> list[_ImageJob]:
        """Group pairs and edges by image; within an image primaries precede second hypotheses."""
        image = merged[0]
        order = np.argsort(image, kind="stable")
        position = np.empty_like(order)
        position[order] = np.arange(order.size)
        bounds = np.searchsorted(image[order], np.arange(batch + 1))
        edge_order = np.argsort(position[pair], kind="stable")
        pair, obj, sim = position[pair][edge_order], obj[edge_order], sim[edge_order]
        jobs = []
        for x in range(batch):
            rows = order[bounds[x] : bounds[x + 1]]
            _, a, c, slot, z, is_host, target, partner = (column[rows] for column in merged)
            low, high = np.searchsorted(pair, [bounds[x], bounds[x + 1]])
            pairs = Pairs(a, c, slot, z, is_host.astype(bool), target, partner)
            jobs.append(_ImageJob(pairs, pair[low:high] - bounds[x], obj[low:high], sim[low:high], int(n_objects[x])))
        return jobs

    def _label(self, job: _ImageJob) -> _ImageResult:
        """Levels, exceptions and regression partners of one image."""
        cfg, profile, pairs = self.config, self.profile, job.pairs
        stats: Counter = Counter(images=1, pairs=pairs.size)
        if job.n_objects == 0 or pairs.size == 0:
            none = np.zeros((0, 2), dtype=np.int64)
            return _ImageResult(np.zeros(pairs.size), none, np.zeros((0, 3), dtype=np.int64), none, stats)
        ladder = SparseLadder.from_edges(pairs.size, job.n_objects, profile, job.edge_pair, job.edge_object, job.edge_similarity)
        target = self._target(ladder, pairs)
        result = effective_target(pairs, target, cfg.strict)
        second = self._destinations(job, target) if cfg.has_second else np.zeros((0, 2), dtype=np.int64)
        stats.update({f"component_{how}": n for how, n in target.how.items()})
        stats.update(
            carriers=int((target.depth > 0).sum()), host_positives=int(pairs.host.sum()), kept_host=int(result.kept_host.size),
            target_mass=float(result.target.sum()), kept_mass=float(result.target[result.kept_host].sum()),
            zeroed=int(result.zeroed.size), support=int(target.support.shape[0]), destinations=int(second.shape[0]),
            second_carriers=int(((result.target > 0) & (pairs.slot == 1)).sum()),
        )  # fmt: skip
        stats["gap_nats"] = target.gap
        return _ImageResult(result.target, result.regress, result.hinge, second, stats)

    def _target(self, ladder: SparseLadder, pairs: Pairs) -> ImageTarget:
        """Target of the configured family on the admitted list."""
        cfg = self.config
        if cfg.matching_family:
            return label_image(ladder, self.profile, pairs.logit, None, cfg.target, cfg.solver)
        graph = ladder.dense()
        if cfg.target == "ladder":
            chosen = [(int(i), int(pairs.host_partner[i])) for i in np.flatnonzero(pairs.host)]
        else:
            chosen = assign(graph, self.profile, pairs.logit, cfg.target)
        depth = np.zeros(pairs.size, dtype=np.int64)
        partner = np.full(pairs.size, -1, dtype=np.int64)
        for i, g in chosen:
            depth[i] = graph.depth[i, g]
            partner[i] = g if depth[i] > 0 else -1
        none = np.zeros((0, 3), dtype=np.int64)
        return ImageTarget(depth, self.profile.level_of(depth), partner, none, np.zeros((ladder.k, 0), dtype=bool))

    def _destinations(self, job: _ImageJob, target: ImageTarget) -> np.ndarray:
        """Rows ``(anchor, object)``: where the second box of each anchor is regressed.

        The gate and the reference chain read the primaries alone. An anchor pools the gates of its class pairs and
        excludes what any of them already holds.
        """
        cfg, pairs = self.config, job.pairs
        primary = pairs.slot == 0
        n_primary = int(primary.sum())
        near = primary[job.edge_pair] & (job.edge_similarity >= cfg.gate)
        row, g, sim = job.edge_pair[near], job.edge_object[near], job.edge_similarity[near]
        anchor = pairs.anchor[row]
        fixed: dict[int, int] = {}
        if cfg.second == "assignment":
            held = np.zeros(job.n_objects, dtype=bool)
            held[target.partner[target.partner >= 0]] = True
            for i in np.flatnonzero((pairs.slot == 1) & (target.partner >= 0)):
                fixed.setdefault(int(pairs.anchor[i]), int(target.partner[i]))
            rank = np.where(held[g], 0, 1)
        else:
            inside = job.edge_pair < n_primary
            ladder = SparseLadder.from_edges(
                n_primary, job.n_objects, self.profile, job.edge_pair[inside], job.edge_object[inside],
                job.edge_similarity[inside],
            )  # fmt: skip
            partner, free, unmatched = self._reference(ladder, pairs.logit[:n_primary])
            own = np.flatnonzero(partner >= 0)
            taken = set(zip(pairs.anchor[own].tolist(), partner[own].tolist()))
            open_at = {"free": free, "unassigned": unmatched, "nearest": np.ones_like(free)}[cfg.second]
            top = np.where(open_at.any(axis=0), open_at.shape[0] - np.argmax(open_at[::-1], axis=0), 0)
            rank = top[g] if cfg.second != "nearest" else np.ones(g.size, dtype=np.int64)
            blocked = np.array([(a, o) in taken for a, o in zip(anchor.tolist(), g.tolist())], dtype=bool)
            rank = np.where(blocked, 0, rank)
        # the most similar gate object at the highest threshold that offers one
        order = np.lexsort((g, -sim, -rank, anchor))
        order = order[rank[order] > 0]
        first = np.ones(order.size, dtype=bool)
        first[1:] = anchor[order][1:] != anchor[order][:-1]
        chosen = {**dict(zip(anchor[order][first].tolist(), g[order][first].tolist())), **fixed}
        return np.array(sorted(chosen.items()), dtype=np.int64).reshape(-1, 2)

    def _reference(self, ladder: SparseLadder, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Top partners, free sets and unmatched objects of the primaries' own chain."""
        order = convention(logits)
        if native.available():
            raw = kernel_label(ladder, order, test=False)
            partner = np.full(raw.depth.size, -1, dtype=np.int64)
            own = np.flatnonzero(raw.depth > 0)
            partner[own] = raw.family[raw.depth[own] - 1, own]
            unmatched = np.ones((ladder.k, ladder.n_objects), dtype=bool)
            j, i = np.nonzero(raw.family >= 0)
            unmatched[j, raw.family[j, i]] = False
            return partner, raw.free, unmatched
        chain = reference_chain(ladder.dense(), self.profile, logits)
        return chain.partner, chain.free, chain.unmatched

    # -- back to the device ---------------------------------------------------------------------------------------
    def _assemble(
        self, jobs: list[_ImageJob], results: list[_ImageResult], host: HostAssignment, logits: Tensor,
        logits2: Tensor | None, device: torch.device,
    ) -> BatchTargets:  # fmt: skip
        stats: Counter = Counter()
        rows, values, regress, hinge, second = [], [], [], [], []
        for x, (job, result) in enumerate(zip(jobs, results)):
            stats.update(result.stats)
            pairs = job.pairs
            rows.append(np.column_stack([np.full(pairs.size, x), pairs.anchor, pairs.cls, pairs.slot]))
            values.append(result.target)
            i, g = result.regress[:, 0], result.regress[:, 1]
            regress.append(np.column_stack([np.full(i.size, x), pairs.anchor[i], g]))
            i = result.hinge[:, 0]
            hinge.append(np.column_stack([np.full(i.size, x), pairs.anchor[i], result.hinge[:, 1:]]))
            second.append(np.column_stack([np.full(result.second.shape[0], x), result.second]))
        index = torch.as_tensor(np.concatenate(rows).astype(np.int64), device=device)
        level = torch.as_tensor(np.concatenate(values), device=device, dtype=torch.float32)
        target = host.target.detach().float().clone()
        mine = index[:, 3] == 0
        target[index[mine, 0], index[mine, 1], index[mine, 2]] = level[mine]
        target2 = regress2 = None
        if logits2 is not None and self.config.has_second:
            target2 = torch.zeros(logits2.shape, device=device, dtype=torch.float32)
            other = ~mine
            target2[index[other, 0], index[other, 1], index[other, 2]] = level[other]
            regress2 = torch.as_tensor(np.concatenate(second).astype(np.int64), device=device)
        mass = target.flatten(1).sum(1) + (0.0 if target2 is None else target2.flatten(1).sum(1))
        return BatchTargets(
            index, level, target, torch.as_tensor(np.concatenate(regress).astype(np.int64), device=device),
            torch.as_tensor(np.concatenate(hinge).astype(np.int64), device=device), target2, regress2, mass, stats,
        )  # fmt: skip


def _to_numpy(*tensors: Tensor) -> list[np.ndarray]:
    return [t.cpu().numpy() for t in tensors]
