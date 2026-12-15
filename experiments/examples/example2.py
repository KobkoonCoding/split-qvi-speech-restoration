"""Example 2: a split quasi-VI in H = L^2[0,1] whose transformed operator F_0 is pseudomonotone, uniformly
continuous on bounded sets and demiclosed at zero, while ||g F_0|| is not weakly lower semicontinuous along
sequences in C_0 for any continuous g > 0 (so in particular for g = 1).

Continuous data (block 0 on H = L^2[0,1], block 1 on H_1 = R^3):
  D_0 x = m x with m(t) = 2 + t, so B_0 x = beta x, beta(t) = -(1 + t), |beta| >= 1;
  b_0(t) = 2.6 sin(2 pi t);  C_0 = {v : |v(t)| <= 2 a.e.};
  F_0(v) = s (2 + sin(R / s)) 1 with s = <v, 1> - zeta, R = ||v - c_0 1||^2 (F_0 = 0 if s = 0),
  zeta = 0.3, c_0 = 0.5. The sign of F_0 is that of s, which gives pseudomonotonicity; the factor
  2 + sin(R/s) in [1, 3] oscillates near the slice s = 0 and cannot be removed by a continuous rescaling;
  A_1 x = (<x, a_j>)_{j=1..3}, a_j = 1_{W_j} / |W_j| (window means), D_1 = 1.5 Q (Q orthogonal);
  C_1 = [-1, 1]^3;  F_1 = KinkOperator (one pinned, one active, one slab coordinate);
  b_1 = B_1 A_1 x_star - s_star with s_star in VI(C_1, F_1), where x_star = (v_star + b_0) / beta and
  v_star(t) = cos(2 pi t) + zeta, so x_star is in Omega.
Discretization: piecewise constants on M equal cells with the orthonormal basis sqrt(M) 1_{cell}. All data are
in the discrete space or are replaced by their cell averages (Galerkin); beta and b_0 have exact cell averages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root

from sqvi import Block

from .common import KinkOperator, box_projector
from .example1 import orthogonal

R0 = 2.0  # radius of C_0
ZETA = 0.3
C0 = 0.5
AMP_B0 = 2.6
WINDOWS = ((0.125, 0.375), (0.375, 0.625), (0.5, 0.875))
D1_SCALE = 1.5
SEED = 7


def oscillation(s: float, R: float) -> float:
    """phi(s, R) = s (2 + sin(R / s)), extended by 0 at s = 0; |phi| <= 3|s| and phi has the sign of s."""
    return 0.0 if s == 0.0 else s * (2.0 + float(np.sin(R / s)))


def beta(t):
    return -(1.0 + t)


def b0(t):
    return AMP_B0 * np.sin(2 * np.pi * t)


def v_star(t):
    return np.cos(2 * np.pi * t) + ZETA


def x_star(t):
    return (v_star(t) + b0(t)) / beta(t)


def window(j: int) -> Callable[[np.ndarray], np.ndarray]:
    lo, hi = WINDOWS[j]
    return lambda t: ((t >= lo) & (t < hi)) / (hi - lo)


@dataclass(frozen=True)
class OutputBlock1:
    D: np.ndarray
    b: np.ndarray
    F: KinkOperator
    kind: np.ndarray

    @property
    def B(self) -> np.ndarray:
        return np.eye(3) - self.D


def output_block() -> OutputBlock1:
    """Block 1 data; b_1 uses the exact moments of x_star."""
    rng = np.random.default_rng(SEED)
    D = D1_SCALE * orthogonal(rng, 3)
    z = np.array([0.35, -1.6, -0.1])  # pinned, active (bound -1), slab
    tau = np.array([0.0, 0.2, 0.4])
    kind = np.array([0, 1, 2])
    s_star = np.array([0.35, -1.0, 0.1])
    F = KinkOperator(z=z, tau=tau, c=np.array([0.3, -0.2, 0.5]), kappa=0.75)
    moments = np.array([quad(x_star, lo, hi, epsabs=1e-14, epsrel=1e-14, limit=200)[0] / (hi - lo)
                        for lo, hi in WINDOWS])
    b = (np.eye(3) - D) @ moments - s_star
    return OutputBlock1(D=D, b=b, F=F, kind=kind)


# ------------------------------------------------------------------------------------------ discretization


@dataclass(frozen=True)
class Mesh:
    M: int

    @property
    def h(self) -> float:
        return 1.0 / self.M

    @property
    def edges(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.M + 1)

    @property
    def mid(self) -> np.ndarray:
        e = self.edges
        return 0.5 * (e[:-1] + e[1:])

    def coeffs_from_averages(self, avg: np.ndarray) -> np.ndarray:
        """Coefficients in the orthonormal basis sqrt(M) 1_cell of the piecewise constant with these averages."""
        return np.sqrt(self.h) * avg

    def averages(self, fun: Callable[[np.ndarray], np.ndarray], order: int = 6) -> np.ndarray:
        """Cell averages by Gauss-Legendre quadrature on each cell."""
        nodes, weights = np.polynomial.legendre.leggauss(order)
        e = self.edges
        t = 0.5 * (e[:-1, None] + e[1:, None]) + 0.5 * self.h * nodes[None, :]
        return (fun(t) * weights[None, :]).sum(axis=1) / 2.0


@dataclass(frozen=True)
class F0:
    """F_0(v) = phi(<v, phi1> - zeta, ||v - c||^2) phi1 on the coefficient space (phi1 = coefficients of 1)."""

    phi: np.ndarray
    c: np.ndarray

    def __call__(self, v: np.ndarray) -> np.ndarray:
        e = v - self.c
        return oscillation(float(self.phi @ v) - ZETA, float(e @ e)) * self.phi


@dataclass(frozen=True)
class Discrete:
    mesh: Mesh
    beta: np.ndarray  # cell averages of beta (diagonal of B_0)
    b0: np.ndarray  # coefficients of b_0
    radius: float  # bound of C_0 on coefficients: R0 sqrt(h)
    F0: F0
    A1: np.ndarray  # 3 x M, rows = coefficients of a_j (A_1 x = A1 @ x)
    out: OutputBlock1

    def blocks(self) -> list[Block]:
        beta_, b0_, rad = self.beta, self.b0, self.radius
        B1A1, b1 = self.out.B @ self.A1, self.out.b
        block0 = Block(forward=lambda x: beta_ * x - b0_, adjoint=lambda v: beta_ * v,
                       project=lambda v: np.clip(v, -rad, rad), operator=self.F0)
        block1 = Block(forward=lambda x: B1A1 @ x - b1, adjoint=lambda v: B1A1.T @ v,
                       project=box_projector(-np.ones(3), np.ones(3)), operator=self.out.F)
        return [block0, block1]

    def lipschitz_constant(self) -> float:
        return float(np.sqrt(np.max(np.abs(self.beta)) ** 2 + np.linalg.norm(self.out.B @ self.A1, 2) ** 2))

    def constraint_data(self) -> "Constraints":
        """Omega_h = {x : lo <= x <= hi, L_k <= <x, r_k> <= U_k} (k = 0 is the slice of VI(C_0, F_0))."""
        lo = (self.b0 + self.radius) / self.beta  # beta < 0 flips the bounds
        hi = (self.b0 - self.radius) / self.beta
        rows = np.vstack([self.beta * self.F0.phi, self.out.B @ self.A1])
        alpha, beta1 = self.out.F.solution_box(-np.ones(3), np.ones(3))
        L = np.concatenate([[ZETA + self.F0.phi @ self.b0], alpha + self.out.b])
        U = np.concatenate([[ZETA + self.F0.phi @ self.b0], beta1 + self.out.b])
        return Constraints(lo, hi, rows, L, U)


@dataclass(frozen=True)
class Constraints:
    lo: np.ndarray
    hi: np.ndarray
    rows: np.ndarray
    L: np.ndarray
    U: np.ndarray


def discretize(M: int) -> Discrete:
    mesh = Mesh(M)
    sq = np.sqrt(mesh.h)
    phi = sq * np.ones(M)
    e = mesh.edges
    b0_avg = AMP_B0 * (np.cos(2 * np.pi * e[:-1]) - np.cos(2 * np.pi * e[1:])) / (2 * np.pi * mesh.h)
    a_rows = np.vstack([sq * window(j)(mesh.mid) for j in range(3)])  # windows are unions of cells (M % 8 == 0)
    if M % 8:
        raise ValueError("M must be a multiple of 8 so that the windows are unions of cells")
    return Discrete(mesh=mesh, beta=beta(mesh.mid), b0=sq * b0_avg, radius=R0 * sq,
                    F0=F0(phi=phi, c=C0 * phi), A1=a_rows, out=output_block())


# ------------------------------------------------------------------- reference solution (semi-analytic KKT)


@dataclass(frozen=True)
class KKTSolution:
    nu: np.ndarray  # x = clip(sum_k nu_k r_k, lo, hi)
    active: np.ndarray  # per moment row: 0 inactive, -1 at L, +1 at U, 2 equality
    values: np.ndarray  # <x, r_k>
    sign_violation: float
    feasibility_violation: float


def _status(values: np.ndarray, L: np.ndarray, U: np.ndarray, tol: float) -> np.ndarray:
    st = np.zeros(values.size, dtype=int)
    st[np.abs(values - L) <= tol] = -1
    st[np.abs(values - U) <= tol] = 1
    st[np.abs(U - L) <= 1e-15] = 2
    return st


def solve_kkt(moments: Callable[[np.ndarray], np.ndarray], L: np.ndarray, U: np.ndarray,
              status: np.ndarray, nu0: np.ndarray) -> KKTSolution:
    """Solves <clip(s_nu), r_k> = target_k on the active rows (nu_k = 0 on the others) and checks KKT.

    `moments(nu)` returns the vector (<clip(s_nu), r_k>)_k. For min ||x||^2 the multiplier of a row active at its
    lower bound is >= 0 and that of a row active at its upper bound is <= 0."""
    act = status != 0
    target = np.where(status == 1, U, L)

    def eq(nu_act: np.ndarray) -> np.ndarray:
        nu = np.zeros(L.size)
        nu[act] = nu_act
        return (moments(nu) - target)[act]

    sol = root(eq, nu0[act], method="hybr", tol=1e-14)
    nu = np.zeros(L.size)
    nu[act] = sol.x
    vals = moments(nu)
    sign = max(float(np.max(-nu[status == -1], initial=0.0)), float(np.max(nu[status == 1], initial=0.0)))
    feas = float(max(np.max(L - vals), np.max(vals - U), 0.0))
    return KKTSolution(nu=nu, active=status, values=vals, sign_violation=sign, feasibility_violation=feas)


def discrete_moments(cons: Constraints) -> Callable[[np.ndarray], np.ndarray]:
    return lambda nu: cons.rows @ np.clip(cons.rows.T @ nu, cons.lo, cons.hi)


def discrete_solution(cons: Constraints, nu: np.ndarray) -> np.ndarray:
    return np.clip(cons.rows.T @ nu, cons.lo, cons.hi)


# continuum versions ---------------------------------------------------------------------------------------


def continuum_rows(out: OutputBlock1) -> list[Callable[[np.ndarray], np.ndarray]]:
    B = out.B
    rows = [lambda t: beta(t)]
    for j in range(3):
        rows.append(lambda t, j=j: sum(B[j, l] * window(l)(t) for l in range(3)))
    return rows


def continuum_bounds(t):
    return (b0(t) + R0) / beta(t), (b0(t) - R0) / beta(t)


def continuum_x(nu: np.ndarray, out: OutputBlock1) -> Callable[[np.ndarray], np.ndarray]:
    rows = continuum_rows(out)

    def x(t):
        t = np.asarray(t, dtype=float)
        s = sum(nu[k] * rows[k](t) for k in range(len(rows)))
        lo, hi = continuum_bounds(t)
        return np.clip(s, lo, hi)

    return x


BREAKS = sorted({0.0, 1.0, 0.5, *[e for w in WINDOWS for e in w]})


def integrate(fun: Callable[[float], float]) -> float:
    total = 0.0
    for a, b in zip(BREAKS[:-1], BREAKS[1:]):
        total += quad(fun, a, b, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    return total


def continuum_moments(out: OutputBlock1) -> Callable[[np.ndarray], np.ndarray]:
    rows = continuum_rows(out)

    def moments(nu: np.ndarray) -> np.ndarray:
        x = continuum_x(nu, out)
        return np.array([integrate(lambda t, k=k: float(x(t) * rows[k](t))) for k in range(len(rows))])

    return moments


def continuum_targets(out: OutputBlock1) -> tuple[np.ndarray, np.ndarray]:
    alpha, beta1 = out.F.solution_box(-np.ones(3), np.ones(3))
    shift0 = ZETA + integrate(lambda t: float(b0(t)))
    return np.concatenate([[shift0], alpha + out.b]), np.concatenate([[shift0], beta1 + out.b])
