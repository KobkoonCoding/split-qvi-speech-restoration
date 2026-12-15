"""Example 1: a split quasi-VI in R^n with two output spaces, moving sets with non-contractive displacements,
and transformed operators that are pseudomonotone but not monotone and uniformly continuous but not Lipschitz.

Data (block i = 0, 1, 2; H_0 = R^n, H_i = R^{m_i}; A_0 = I):
  D_i = s_i Q_i with Q_i orthogonal, so B_i = I - D_i satisfies ||B_i v|| >= |s_i - 1| ||v||;
  C_i = [-1, 1]^{m_i};
  F_i(v) = h_i(v) Psi_i(v - z_i) (KinkOperator), and G_i(y) = F_i(B_i y - b_i) is the operator of (2.2);
  b_i = B_i A_i x_star - s_star_i with s_star_i in VI(C_i, F_i), so x_star in Omega.
Each coordinate of each block has one of three kinds:
  pinned  tau = 0, z inside C_i     VI coordinate set {z}       (the kink of psi sits at the solution)
  active  z beyond a bound of C_i   VI coordinate set {+-1}     (F_i != 0 there: a genuine VI)
  slab    tau > 0                   VI coordinate set an interval
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sqvi import Block

from .common import KinkOperator, Polyhedron, box_projector, matrix_block

SCALES = (1.5, 0.6, 2.0)  # s_i: ||D_0|| = 1.5, ||D_1|| = 0.6, ||D_2|| = 2.0
KINDS = {"pinned": 0, "active": 1, "slab": 2}


@dataclass(frozen=True)
class Spec:
    n: int = 40
    m: tuple[int, int] = (20, 12)
    pinned: tuple[int, int, int] = (4, 3, 2)
    active: tuple[int, int, int] = (4, 3, 2)
    seed: int = 1


@dataclass(frozen=True)
class OutputData:
    A: np.ndarray  # A_i
    D: np.ndarray  # D_i
    b: np.ndarray  # b_i
    lo: np.ndarray  # C_i = [lo, hi]
    hi: np.ndarray
    F: KinkOperator  # transformed operator
    kind: np.ndarray  # 0 pinned, 1 active, 2 slab

    @property
    def B(self) -> np.ndarray:
        return np.eye(self.D.shape[0]) - self.D

    @property
    def BA(self) -> np.ndarray:
        return self.B @ self.A

    def G(self, y: np.ndarray) -> np.ndarray:
        """Operator of the original problem (2.2): G_i(y) = F_i(B_i y - b_i)."""
        return self.F(self.B @ y - self.b)

    def block(self) -> Block:
        return matrix_block(self.BA, self.b, box_projector(self.lo, self.hi), self.F)


@dataclass(frozen=True)
class Example1:
    spec: Spec
    outputs: tuple[OutputData, ...]
    x_star: np.ndarray

    def blocks(self) -> list[Block]:
        return [o.block() for o in self.outputs]

    def polyhedron(self) -> Polyhedron:
        """Omega of Lemma 2.5: B_i A_i x - b_i in VI(C_i, F_i) = [alpha_i, beta_i]."""
        rows, lo, hi = [], [], []
        for o in self.outputs:
            alpha, beta = o.F.solution_box(o.lo, o.hi)
            rows.append(o.BA)
            lo.append(alpha + o.b)
            hi.append(beta + o.b)
        return Polyhedron(np.vstack(rows), np.concatenate(lo), np.concatenate(hi))

    def lipschitz_constant(self) -> float:
        """L = (sum ||B_i A_i||^2)^(1/2) of Lemma 3.2."""
        return float(np.sqrt(sum(np.linalg.norm(o.BA, 2) ** 2 for o in self.outputs)))


def orthogonal(rng: np.random.Generator, k: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(k, k)))
    return q * np.sign(np.diag(r))


def _coordinates(rng: np.random.Generator, size: int, pinned: int, active: int):
    """Kinds, z, tau and a point s_star of the VI solution box, coordinate by coordinate."""
    kind = np.full(size, KINDS["slab"])
    perm = rng.permutation(size)
    kind[perm[:pinned]] = KINDS["pinned"]
    kind[perm[pinned:pinned + active]] = KINDS["active"]
    z, tau, s_star = np.empty(size), np.empty(size), np.empty(size)
    for j in range(size):
        if kind[j] == KINDS["pinned"]:
            z[j], tau[j] = rng.uniform(-0.6, 0.6), 0.0
            s_star[j] = z[j]
        elif kind[j] == KINDS["active"]:
            sign = rng.choice([-1.0, 1.0])
            tau[j] = rng.uniform(0.0, 0.3)
            z[j] = sign * (1.0 + tau[j] + rng.uniform(0.2, 0.8))
            s_star[j] = sign
        else:
            z[j], tau[j] = rng.uniform(-0.6, 0.6), rng.uniform(0.2, 0.5)
            a, b = np.clip(z[j] - tau[j], -1, 1), np.clip(z[j] + tau[j], -1, 1)
            s_star[j] = rng.uniform(a, b)
    return kind, z, tau, s_star


def build(spec: Spec = Spec()) -> Example1:
    rng = np.random.default_rng(spec.seed)
    n = spec.n
    x_star = rng.normal(size=n) + 1.0  # 0 is not in Omega
    dims = (n, *spec.m)
    outputs = []
    for i, k in enumerate(dims):
        A = np.eye(n) if i == 0 else rng.normal(size=(k, n)) / np.sqrt(n)
        D = SCALES[i] * orthogonal(rng, k)
        kind, z, tau, s_star = _coordinates(rng, k, spec.pinned[i], spec.active[i])
        c = rng.uniform(-1.0, 1.0, size=k)
        F = KinkOperator(z=z, tau=tau, c=c, kappa=0.25 * k)
        B = np.eye(k) - D
        b = B @ A @ x_star - s_star
        outputs.append(OutputData(A=A, D=D, b=b, lo=-np.ones(k), hi=np.ones(k), F=F, kind=kind))
    return Example1(spec=spec, outputs=tuple(outputs), x_star=x_star)
