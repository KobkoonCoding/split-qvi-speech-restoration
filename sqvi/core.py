"""Algorithm 1 of the paper (self-adaptive golden ratio hybrid projection) for split quasi-variational
inequalities with affine moving sets, written for finite-dimensional data.

A problem is a list of blocks i = 0..N. Block i gives the affine map x -> B_i A_i x - b_i (as `forward` and
its adjoint `adjoint`), the projection onto C_i and the transformed operator F_i. Block 0 has A_0 = I.
The limit is P_Omega(anchor) (anchor = 0 is the draft's Algorithm 1; see the corollary on the anchored variant in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Vector = np.ndarray
GOLDEN = (1.0 + 5.0**0.5) / 2.0


@dataclass(frozen=True)
class Block:
    forward: Callable[[Vector], Vector]  # x -> B_i A_i x - b_i
    adjoint: Callable[[Vector], Vector]  # v -> A_i^* B_i^* v
    project: Callable[[Vector], Vector]  # P_{C_i}
    operator: Callable[[Vector], Vector]  # F_i


@dataclass(frozen=True)
class Params:
    lam_bar: float = 1.0
    sigma: float = 0.5
    delta: float = 0.5
    averaging: float = 1.0 / GOLDEN  # c = 1/phi in u_n = (1 - c) x_n + c u_{n-1}
    max_backtracks: int = 60


@dataclass
class Counter:
    operator_calls: int = 0
    projections: int = 0


@dataclass
class Record:
    x: list[Vector] = field(default_factory=list)
    residual: list[float] = field(default_factory=list)  # R_n of the paper
    operator_calls: list[int] = field(default_factory=list)


def project_two_halfspaces(point: Vector, a1: Vector, b1: float, a2: Vector, b2: float) -> Vector:
    """Projection of `point` onto {z : <a1,z> <= b1} ∩ {z : <a2,z> <= b2} (assumed nonempty).

    The constraints are normalized first, and the KKT candidates (no constraint, one, both active) are compared;
    near the solution of Algorithm 1 the two normals become almost parallel, where a plain 2x2 solve fails.
    A zero normal means the whole space (the case g_n = 0, h_n = 0 of the paper).
    """
    rows = []
    for a, b in ((a1, b1), (a2, b2)):
        norm = float(np.linalg.norm(a))
        if norm > 0:
            rows.append((a / norm, b / norm))
    scale = 1.0 + float(np.linalg.norm(point))
    tol = 1e-12 * scale

    def feasible(z: Vector) -> bool:
        return all(n @ z <= beta + tol for n, beta in rows)

    candidates = [point]
    for n, beta in rows:
        candidates.append(point - max(0.0, n @ point - beta) * n)
    if len(rows) == 2:
        (n1, beta1), (n2, beta2) = rows
        cos = float(n1 @ n2)
        if 1.0 - cos * cos > 1e-15:
            r1, r2 = n1 @ point - beta1, n2 @ point - beta2
            det = 1.0 - cos * cos
            lam1, lam2 = (r1 - cos * r2) / det, (r2 - cos * r1) / det
            if lam1 >= 0 and lam2 >= 0:
                candidates.append(point - lam1 * n1 - lam2 * n2)
    feasible_points = [z for z in candidates if feasible(z)]
    if feasible_points:
        return min(feasible_points, key=lambda z: float(np.linalg.norm(z - point)))
    # Rounding with almost parallel normals: take the candidate with the smallest violation.
    return min(candidates, key=lambda z: max(float(n @ z - beta) for n, beta in rows))


def _step(block: Block, w: Vector, p: Params, count: Counter) -> tuple[Vector, Vector, float]:
    """Backtracking of Step 2 and direction of Step 3 for one block: returns (y, d, lambda)."""
    fw = block.operator(w)
    count.operator_calls += 1
    lam = p.lam_bar
    for _ in range(p.max_backtracks + 1):
        y = block.project(w - lam * fw)
        fy = block.operator(y)
        count.operator_calls += 1
        count.projections += 1
        gap = np.linalg.norm(w - y)
        if lam * np.linalg.norm(fw - fy) <= p.sigma * gap:
            return y, (w - y) - lam * (fw - fy), lam
        lam *= p.delta
    raise RuntimeError("backtracking did not terminate")


def run(
    blocks: list[Block],
    anchor: Vector,
    params: Params,
    iterations: int,
    callback: Callable[[int, Vector, Counter], None] | None = None,
) -> tuple[Vector, Record, Counter]:
    count, record = Counter(), Record()
    x, u_prev = anchor.copy(), anchor.copy()
    c = params.averaging
    for n in range(iterations):
        u = (1.0 - c) * x + c * u_prev
        g, h, res2 = np.zeros_like(x), 0.0, 0.0
        for block in blocks:
            w = block.forward(u)
            y, d, _ = _step(block, w, params, count)
            g = g + block.adjoint(d)
            h += d @ (w - y)
            res2 += (w - y) @ (w - y)
        # C_n = {z : <g, z> <= <g, u> - h},  Q_n = {z : <a - x_n, z> <= <a - x_n, x_n>}
        q = anchor - x
        x = project_two_halfspaces(anchor, g, g @ u - h, q, q @ x)
        u_prev = u
        record.residual.append(res2**0.5)
        record.operator_calls.append(count.operator_calls)
        if callback is not None:
            callback(n, x, count)
    return x, record, count
