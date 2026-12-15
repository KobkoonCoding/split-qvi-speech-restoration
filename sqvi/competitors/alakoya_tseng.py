"""Alakoya and Mewomo, Mathematics 11 (2023) 386, doi:10.3390/math11020386, Algorithm 1.

Relaxed inertial Tseng extragradient method. Strong limit: P_Omega(0), the minimum-norm solution.
Parameters: the list at the start of the paper's Section 6.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqvi.core import Block, Counter, Record

from .common import Callback, Sequence, Vector, as_split_vi, cq_point, drive, inertia, next_lambda, probe, residual_norm


@dataclass(frozen=True)
class TsengParams:
    theta: float = 1.50
    c: float = 0.10
    phi: float = 0.20
    lam1_shift: float = 1.25  # lambda_{1,i} = i + lam1_shift
    alpha: Sequence = lambda n: 1.0 / (3 * n + 2)
    eps: Sequence = lambda n: 5.0 / (3 * n + 2) ** 3
    xi: Sequence = lambda n: (n + 1) / (2 * n + 1)
    rho: Sequence = lambda n: 50.0 / n**2
    c_n: Sequence = lambda n: 0.0
    phi_n: Sequence = lambda n: 0.0


@dataclass(frozen=True)
class _State:
    x: Vector
    x_prev: Vector
    lams: tuple[float, ...]


def run_alakoya_tseng(
    blocks: list[Block],
    x0: Vector,
    params: TsengParams,
    iterations: int,
    callback: Callback | None = None,
    x1: Vector | None = None,
) -> tuple[Vector, Record, Counter]:
    """x0, x1 are the paper's two starting points (x1 = x0 if not given)."""
    blocks = as_split_vi(blocks, x0)
    delta = 1.0 / len(blocks)

    def step(index: int, s: _State, count: Counter) -> tuple[_State, float]:
        n = index + 1
        theta = inertia(s.x, s.x_prev, params.eps(n), params.theta)
        w = (1.0 - params.alpha(n)) * (s.x + theta * (s.x - s.x_prev))
        probes = [probe(b, w, lam, count) for b, lam in zip(blocks, s.lams)]
        v = sum(
            delta * cq_point(b, w, p.t, p.t - p.r, params.phi_n(n) + params.phi)  # u = t - r
            for b, p in zip(blocks, probes)
        )
        xi = params.xi(n)
        x_next = xi * w + (1.0 - xi) * v
        lams = tuple(
            next_lambda(p, lam, params.c_n(n) + params.c, params.rho(n)) for p, lam in zip(probes, s.lams)
        )
        return _State(x_next, s.x, lams), residual_norm(probes)

    start = _State(x0.copy() if x1 is None else x1.copy(), x0.copy(), tuple(i + params.lam1_shift for i in range(len(blocks))))
    return drive(step, start, iterations, callback)
