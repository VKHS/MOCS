"""The component program: chains of bases as the integral points of a linear program.

For one co-feasibility component, ``x[i, j]`` says whether hypothesis ``i`` belongs to the basis at threshold ``j`` and
``y[i, g, j]`` routes it to object ``g`` in the matching that proves the basis independent:

    maximize    sum_j w_j sum_i z_i x[i, j]
    subject to  sum_g y[i, g, j]  = x[i, j]        (link: a member of the basis is matched)
                sum_i y[i, g, j] <= 1              (capacity: an object is matched once)
                sum_i x[i, j]     = r_j            (rank: the set is a basis)
                x[i, j+1]        <= x[i, j]        (precedence: the bases are nested)
                0 <= x, y <= 1.

Variables exist only where they can be nonzero: ``x[i, j]`` for the thresholds hypothesis ``i`` reaches and ``y`` for the
edges. Bounds are never read off the floating-point solver: any dual vector bounds the program by weak duality, so the
solver's dual is rounded onto an integer grid and the bound is evaluated in exact integer arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array, csr_array, eye_array, hstack

from .graph import LadderGraph
from .matching import ranks
from .profile import Profile

INT64_SAFE = 2**62


def store_logits(logits: np.ndarray, decimals: int) -> list[int]:
    """Logits on the decimal grid ``10**-decimals``, as integers. Exact rationals are rounded exactly."""
    scale = 10**decimals
    return [round(Fraction(z) * scale) if isinstance(z, Fraction) else round(float(z) * scale) for z in logits]


@dataclass
class NodeSolution:
    """Solution of the linear program at one node of the search."""

    feasible: bool
    x: np.ndarray | None
    dual: list[int]
    """Dual vector on the grid ``1/scale``. Row order: link ``(i, j)``, rank ``j``, capacity ``(j, g)`` and
    precedence ``(i, j)``, each block in ascending lexicographic order."""
    bound: int
    """Validated upper bound times ``scale``; for an infeasible node, a negative bound on the zero objective."""


@dataclass
class ComponentProgram:
    """Linear program (link, rank, capacity, precedence) of one component, with exact objective coefficients."""

    graph: LadderGraph
    profile: Profile
    logits: list[int]
    """Logits times ``10**decimals``."""
    decimals: int = 9
    total: np.ndarray | None = None

    def __post_init__(self) -> None:
        depth, k = self.graph.depth, self.graph.k
        n, m = depth.shape
        if self.total is None:
            self.total = ranks(self.graph)
        q = self.profile.denominator
        self.weights = [int(w * q) for w in self.profile.weights]
        self.scale = q * 10**self.decimals

        # x variables: (i, j) for every threshold j that hypothesis i reaches, i major
        self.reach = depth.max(axis=1).astype(np.int64) if m else np.zeros(n, dtype=np.int64)
        self.first = np.concatenate([[0], np.cumsum(self.reach)])[:-1]  # column of x[i, 1]
        self.x_hyp = np.repeat(np.arange(n), self.reach)
        self.n_x = self.x_hyp.size
        x_column = np.arange(self.n_x)
        self.x_thr = x_column - self.first[self.x_hyp] + 1
        # y variables: (i, g, j) for every edge at every threshold
        e_hyp, e_obj = np.nonzero(depth > 0)
        copies = depth[e_hyp, e_obj].astype(np.int64)
        e_thr = np.concatenate([np.arange(1, d + 1) for d in copies]) if copies.size else np.zeros(0, dtype=np.int64)
        e_hyp, e_obj = np.repeat(e_hyp, copies), np.repeat(e_obj, copies)
        self.n_vars = self.n_x + e_hyp.size
        y_column = self.n_x + np.arange(e_hyp.size)

        # equality rows: link (i, j), then rank (j)
        ranked = np.flatnonzero(self.total > 0) + 1
        rank_row = np.full(k + 2, -1, dtype=np.int64)
        rank_row[ranked] = self.n_x + np.arange(ranked.size)
        counted = rank_row[self.x_thr] >= 0
        rows = [x_column, rank_row[self.x_thr[counted]], self.first[e_hyp] + e_thr - 1]
        columns = [x_column, x_column[counted], y_column]
        values = [np.full(self.n_x, -1), np.ones(counted.sum()), np.ones(y_column.size)]
        self.a_eq = _sparse(rows, columns, values, (self.n_x + ranked.size, self.n_vars))
        self.b_eq = np.concatenate([np.zeros(self.n_x, dtype=np.int64), self.total[ranked - 1].astype(np.int64)])

        # inequality rows: capacity (j, g), then precedence (i, j)
        slot, capacity_row = np.unique((e_thr - 1) * max(m, 1) + e_obj, return_inverse=True)
        inner = np.flatnonzero(self.x_thr < self.reach[self.x_hyp])  # x[i, j] with x[i, j + 1] present
        precedence_row = slot.size + np.arange(inner.size)
        rows = [capacity_row, precedence_row, precedence_row]
        columns = [y_column, inner + 1, inner]
        values = [np.ones(y_column.size), np.ones(inner.size), np.full(inner.size, -1)]
        self.a_ub = _sparse(rows, columns, values, (slot.size + inner.size, self.n_vars))
        self.b_ub = np.concatenate([np.ones(slot.size, dtype=np.int64), np.zeros(inner.size, dtype=np.int64)])

        self.a_eq_t, self.a_ub_t = csr_array(self.a_eq.T), csr_array(self.a_ub.T)
        cost = [self.weights[j - 1] * self.logits[i] for i, j in zip(self.x_hyp.tolist(), self.x_thr.tolist())]
        largest = max(map(abs, cost), default=0)
        self.dtype = np.int64 if largest * max(4 * self.n_vars, 1) < INT64_SAFE else object
        self.cost = np.array(cost + [0] * y_column.size, dtype=self.dtype)
        self.cost_float = np.array([c / self.scale for c in cost] + [0.0] * y_column.size)

    def column(self, i: int, j: int) -> int:
        """Column of ``x[i, j]``."""
        return int(self.first[i]) + j - 1

    # -- values ---------------------------------------------------------------------------------------------------
    def value(self, depth: np.ndarray) -> int:
        """Objective of a chain times ``scale``, exactly."""
        prefix = np.concatenate([[0], np.cumsum(self.weights)])
        return int(sum(int(prefix[d]) * z for d, z in zip(depth, self.logits)))

    def to_float(self, scaled: int) -> float:
        return float(Fraction(scaled, self.scale))

    # -- bounds ---------------------------------------------------------------------------------------------------
    def box(self, fixings: dict[tuple[int, int], int]) -> tuple[np.ndarray, np.ndarray]:
        """Variable bounds after branching decisions and what nesting implies from them."""
        low, high = np.zeros(self.n_vars, dtype=np.int64), np.ones(self.n_vars, dtype=np.int64)
        for (i, j), value in fixings.items():
            if value:  # in the basis at j, hence at every lower threshold
                low[self.column(i, 1) : self.column(i, j) + 1] = 1
            else:  # out at j, hence out at every higher threshold
                high[self.column(i, j) : self.column(i, int(self.reach[i])) + 1] = 0
        return low, high

    def validated_bound(self, dual: list[int], low: np.ndarray, high: np.ndarray, zero_cost: bool = False) -> int:
        """Upper bound times ``scale`` given by a dual vector on the grid, by weak duality in integers.

        For any ``y`` with nonnegative entries on the inequality rows,
        ``max c'v <= b'y + sum_k max(l_k r_k, h_k r_k)`` with ``r = c - A'y``.
        """
        n_eq = self.b_eq.size
        largest = max((abs(v) for v in dual), default=0)
        dtype = np.int64 if self.dtype is np.int64 and largest * 8 * (len(dual) + self.n_vars) < INT64_SAFE else object
        y = np.array(dual, dtype=dtype)
        y_eq, y_ub = y[:n_eq], y[n_eq:]
        if dtype is object:
            product = _object_product(self.a_eq_t, y_eq) + _object_product(self.a_ub_t, y_ub)
        else:
            product = self.a_eq_t @ y_eq + self.a_ub_t @ y_ub
        reduced = (0 if zero_cost else self.cost.astype(dtype)) - product
        head = int(np.dot(self.b_eq.astype(dtype), y_eq)) + int(np.dot(self.b_ub.astype(dtype), y_ub))
        return head + int(np.maximum(low * reduced, high * reduced).sum())

    def grid(self, eq: np.ndarray, ub: np.ndarray) -> list[int]:
        """Round a floating-point dual onto the grid; wrong-sign inequality entries become zero."""
        dual = [round(float(v) * self.scale) for v in eq] + [max(0, round(float(v) * self.scale)) for v in ub]
        return dual

    # -- solving --------------------------------------------------------------------------------------------------
    def solve(self, fixings: dict[tuple[int, int], int] | None = None) -> NodeSolution:
        """Solve the relaxation under branching decisions and validate its bound."""
        low, high = self.box(fixings or {})
        if (low > high).any():
            return NodeSolution(False, None, [], -1)
        result = linprog(
            -self.cost_float,
            A_ub=self.a_ub if self.b_ub.size else None,
            b_ub=self.b_ub if self.b_ub.size else None,
            A_eq=self.a_eq,
            b_eq=self.b_eq,
            bounds=np.column_stack([low, high]),
            method="highs-ds",
            options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
        )
        if result.status == 2:
            return self._infeasible(low, high)
        if result.x is None:
            raise RuntimeError(f"linear program failed: {result.message}")
        dual = self.grid(-result.eqlin.marginals, -result.ineqlin.marginals if self.b_ub.size else np.zeros(0))
        return NodeSolution(True, result.x[: self.n_x], dual, self.validated_bound(dual, low, high))

    def _infeasible(self, low: np.ndarray, high: np.ndarray) -> NodeSolution:
        """Prove a node empty: a dual vector whose bound on the zero objective is negative (Farkas)."""
        n_eq, n_ub = self.b_eq.size, self.b_ub.size
        a_eq = hstack([self.a_eq, eye_array(n_eq), -eye_array(n_eq), coo_array((n_eq, n_ub))]).tocsr()
        a_ub = hstack([self.a_ub, coo_array((n_ub, 2 * n_eq)), -eye_array(n_ub)]).tocsr()
        slack = 2 * n_eq + n_ub
        bounds = np.vstack([np.column_stack([low, high]).astype(float), np.tile([0.0, np.inf], (slack, 1))])
        cost = np.concatenate([np.zeros(self.n_vars), np.ones(slack)])
        result = linprog(cost, A_ub=a_ub, b_ub=self.b_ub, A_eq=a_eq, b_eq=self.b_eq, bounds=bounds, method="highs-ds")
        dual = self.grid(-result.eqlin.marginals, -result.ineqlin.marginals)
        bound = self.validated_bound(dual, low, high, zero_cost=True)
        if bound >= 0:
            raise RuntimeError("the node was reported empty but no exact certificate of emptiness was found")
        return NodeSolution(False, None, dual, bound)

    # -- reading solutions ------------------------------------------------------------------------------------------
    def fractional(self, x: np.ndarray, tolerance: float = 1e-6) -> list[tuple[int, int]]:
        """Fractional ``(i, j)``, the largest ``w_j |z_i|`` first (ties: earlier variable)."""
        found = np.flatnonzero((x > tolerance) & (x < 1 - tolerance))
        ranked = sorted(found.tolist(), key=lambda c: (-abs(int(self.cost[c])), c))
        return [(int(self.x_hyp[c]), int(self.x_thr[c])) for c in ranked]

    def fractional_levels(self, x: np.ndarray) -> np.ndarray:
        """``sum_j w_j x[i, j]``, the order that LP-order rounding hands to the oracle."""
        return np.bincount(self.x_hyp, weights=self.profile.omega[self.x_thr - 1] * x, minlength=self.graph.n_hypotheses)

    def chain(self, x: np.ndarray) -> np.ndarray:
        """Depth vector of an integral solution."""
        return np.bincount(self.x_hyp[x > 0.5], minlength=self.graph.n_hypotheses)


def _sparse(rows: list[np.ndarray], columns: list[np.ndarray], values: list[np.ndarray], shape: tuple[int, int]) -> csr_array:
    """Integer matrix from concatenated coordinate blocks."""
    data = np.concatenate(values).astype(np.int64)
    return csr_array(coo_array((data, (np.concatenate(rows), np.concatenate(columns))), shape=shape))


def _object_product(matrix: csr_array, vector: np.ndarray) -> np.ndarray:
    """Sparse integer matrix times a vector of Python integers."""
    out = np.zeros(matrix.shape[0], dtype=object)
    for row in range(matrix.shape[0]):
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        out[row] = sum(int(a) * int(vector[c]) for a, c in zip(matrix.data[start:stop], matrix.indices[start:stop]))
    return out
