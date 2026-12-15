"""Shared pieces of the two numerical examples: the kink operator, the box VI solution sets, the reference
projection P_Omega(a) for polyhedral Omega, and the runner that records ||x_n - p||, R_n and the bound of
Theorem 4.2."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.optimize import minimize

from sqvi import Block, Params, run

Vector = np.ndarray


def kink(t: Vector, tau: Vector) -> Vector:
    """psi_tau(t) = sgn(t) sqrt(max(|t| - tau, 0)): nondecreasing, 1/2-Hoelder, not Lipschitz at |t| = tau."""
    return np.sign(t) * np.sqrt(np.maximum(np.abs(t) - tau, 0.0))


@dataclass(frozen=True)
class KinkOperator:
    """F(v) = h(v) Psi(v - z), Psi_j(e) = psi_{tau_j}(e_j), h(v) = 1 / (1 + ||v - c||^2 / kappa).

    h > 0 and Psi is monotone, so F is pseudomonotone; F is not monotone (lemma in the numerical section of the paper)."""

    z: Vector
    tau: Vector
    c: Vector
    kappa: float

    def weight(self, v: Vector) -> float:
        e = v - self.c
        return 1.0 / (1.0 + float(e @ e) / self.kappa)

    def __call__(self, v: Vector) -> Vector:
        return self.weight(v) * kink(v - self.z, self.tau)

    def solution_box(self, lo: Vector, hi: Vector) -> tuple[Vector, Vector]:
        """VI(C, F) for the box C = [lo, hi]: the box [clip(z - tau), clip(z + tau)]."""
        return np.clip(self.z - self.tau, lo, hi), np.clip(self.z + self.tau, lo, hi)


def box_projector(lo: Vector, hi: Vector):
    return lambda v: np.clip(v, lo, hi)


def matrix_block(mat: Vector, shift: Vector, project, operator) -> Block:
    """Block for the affine map x -> mat @ x - shift, where mat = B_i A_i."""
    return Block(
        forward=lambda x: mat @ x - shift,
        adjoint=lambda v: mat.T @ v,
        project=project,
        operator=operator,
    )


# ---------------------------------------------------------------- reference projection onto a polyhedron


@dataclass(frozen=True)
class Polyhedron:
    """Omega = {x : lo <= R x <= hi} (rows with lo = hi are equalities)."""

    R: Vector
    lo: Vector
    hi: Vector

    def violation(self, x: Vector) -> float:
        r = self.R @ x
        return float(max(np.max(self.lo - r), np.max(r - self.hi), 0.0))


@dataclass(frozen=True)
class Certificate:
    x: Vector
    active_lower: np.ndarray  # boolean masks over the rows
    active_upper: np.ndarray
    multipliers: Vector  # x = a - R^T mu; mu >= 0 on rows active only at hi, <= 0 on rows active only at lo
    primal_violation: float
    sign_violation: float


def _active_masks(poly: Polyhedron, x: Vector, tol: float) -> tuple[np.ndarray, np.ndarray]:
    r = poly.R @ x
    scale = 1.0 + np.abs(r)
    return np.abs(r - poly.lo) <= tol * scale, np.abs(r - poly.hi) <= tol * scale


def kkt_certificate(poly: Polyhedron, anchor: Vector, guess: Vector, tol: float = 1e-7) -> Certificate:
    """Exact projection for the active set read off from `guess`, with the KKT check that certifies it.

    On the active rows R_A x = t_A; x = a - R_A^T mu solves R_A R_A^T mu = R_A a - t_A. The KKT conditions
    (feasibility, sign of mu) are sufficient for the convex QP, so a certificate with zero violations proves
    x = P_Omega(a)."""
    low, up = _active_masks(poly, guess, tol)
    act = low | up
    target = np.where(up, poly.hi, poly.lo)[act]
    ra = poly.R[act]
    mu_act, *_ = np.linalg.lstsq(ra @ ra.T, ra @ anchor - target, rcond=None)
    x = anchor - ra.T @ mu_act
    mu = np.zeros(poly.R.shape[0])
    mu[act] = mu_act
    only_up, only_low = up & ~low, low & ~up
    sign_violation = float(max(np.max(-mu[only_up], initial=0.0), np.max(mu[only_low], initial=0.0)))
    return Certificate(x, low, up, mu, poly.violation(x), sign_violation)


def project_osqp(poly: Polyhedron, anchor: Vector) -> Vector:
    n = anchor.size
    solver = osqp.OSQP()
    solver.setup(
        P=sp.identity(n, format="csc"),
        q=-anchor,
        A=sp.csc_matrix(poly.R),
        l=poly.lo,
        u=poly.hi,
        eps_abs=1e-12,
        eps_rel=1e-12,
        max_iter=200000,
        polishing=True,
        verbose=False,
    )
    return np.asarray(solver.solve().x)


def project_dual(poly: Polyhedron, anchor: Vector) -> Vector:
    """Independent second solver: the bound-constrained dual in (lambda^+, lambda^-) by L-BFGS-B."""
    m = poly.R.shape[0]
    ra = poly.R @ anchor

    def fun(lam: Vector) -> tuple[float, Vector]:
        mu = lam[:m] - lam[m:]
        rt = poly.R.T @ mu
        val = 0.5 * rt @ rt - mu @ ra + poly.hi @ lam[:m] - poly.lo @ lam[m:]
        gmu = poly.R @ rt - ra
        return val, np.concatenate([gmu + poly.hi, -gmu - poly.lo])

    res = minimize(fun, np.zeros(2 * m), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (2 * m),
                   options={"maxiter": 100000, "maxfun": 200000, "ftol": 1e-16, "gtol": 1e-13})
    return anchor - poly.R.T @ (res.x[:m] - res.x[m:])


# ---------------------------------------------------------------- runs


@dataclass(frozen=True)
class RunResult:
    calls: Vector  # operator evaluations after iteration n
    residual: Vector  # R_n
    error: Vector  # ||x_{n+1} - p||
    best_residual: Vector  # min_{k <= n} R_k
    bound: Vector  # right side of (4.x) for m = n + 1
    x_final: Vector
    projections: int

    @property
    def bound_holds(self) -> bool:
        return bool(np.all(self.best_residual <= self.bound * (1 + 1e-12)))

    @property
    def bound_ratio(self) -> float:
        return float(np.max(self.best_residual / self.bound))


def rate_bound(params: Params, lip: float, dist: float, m: Vector) -> Vector:
    """Theorem 4.2 for averaging coefficient c: (1+sigma) L ||p - a|| / ((1-sigma)(1-c) sqrt(m));
    for c = 1/phi the factor 1/(1-c) is phi^2 as in the draft."""
    s, c = params.sigma, params.averaging
    return (1 + s) * lip * dist / ((1 - s) * (1 - c) * np.sqrt(m))


def run_recorded(blocks: list[Block], anchor: Vector, p: Vector, params: Params, iterations: int,
                 lip: float, inner=None) -> RunResult:
    """Runs sqvi.run and records the error in the norm `inner` (default Euclidean)."""
    norm = (lambda v: float(np.sqrt(v @ v))) if inner is None else inner
    errors: list[float] = []
    x, rec, cnt = run(blocks, anchor, params, iterations, callback=lambda n, xn, c: errors.append(norm(xn - p)))
    res = np.asarray(rec.residual)
    m = np.arange(1, iterations + 1)
    return RunResult(
        calls=np.asarray(rec.operator_calls),
        residual=res,
        error=np.asarray(errors),
        best_residual=np.minimum.accumulate(res),
        bound=rate_bound(params, lip, norm(p - anchor), m),
        x_final=x,
        projections=cnt.projections,
    )
