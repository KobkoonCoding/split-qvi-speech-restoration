"""Alakoya and Mewomo, Mediterr. J. Math. 20 (2023) 336, doi:10.1007/s00009-023-02535-7, Algorithm 3.1.

Mann-type inertial projection-and-contraction method. Strong limit: P_Omega(0), the minimum-norm
solution. Parameters: the list at the start of the paper's Section 6, and for the three vanishing
sequences the first value the paper lists for each (see Table 1 of the paper).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sqvi.core import Block, Counter, Record

from .common import (
    Callback,
    Probe,
    Sequence,
    Vector,
    as_split_vi,
    cq_point,
    drive,
    inertia,
    next_lambda,
    probe,
    residual_norm,
)


@dataclass(frozen=True)
class MannParams:
    theta: float = 0.99
    c: float = 0.97
    phi: float = 0.98
    kappa: float = 1.96  # k_i
    lam1_shift: float = 1.2  # lambda_{1,i} = i + lam1_shift
    alpha: Sequence = lambda n: 1.0 / (2 * n + 3)
    eps: Sequence = lambda n: 1.0 / (2 * n + 3) ** 3
    xi: Callable[[float], float] = lambda alpha: (1.0 - alpha) / 2.0
    rho: Sequence = lambda n: 10.0 / n**2
    c_n: Sequence = lambda n: 15.0 / n**0.1
    phi_n: Sequence = lambda n: 3.0 / (n + 1)
    kappa_n: Sequence = lambda n: 2.0 / (n + 1)


@dataclass(frozen=True)
class _State:
    x: Vector
    x_prev: Vector
    lams: tuple[float, ...]


def _contraction(p: Probe, factor: float) -> Vector:
    """z = t - beta r with beta = factor <t - y, r> / ||r||^2."""
    length = float(np.linalg.norm(p.r))
    if length == 0.0:
        return p.t
    unit = p.r / length
    return p.t - factor * float((p.t - p.y) @ unit) * unit


def run_alakoya_mann(
    blocks: list[Block],
    x0: Vector,
    params: MannParams,
    iterations: int,
    callback: Callback | None = None,
    x1: Vector | None = None,
) -> tuple[Vector, Record, Counter]:
    """x0, x1 are the paper's two starting points (x1 = x0 if not given)."""
    blocks = as_split_vi(blocks, x0)
    delta = 1.0 / len(blocks)

    def step(index: int, s: _State, count: Counter) -> tuple[_State, float]:
        n = index + 1
        w = s.x + inertia(s.x, s.x_prev, params.eps(n), params.theta) * (s.x - s.x_prev)
        probes = [probe(b, w, lam, count) for b, lam in zip(blocks, s.lams)]
        b_n = sum(
            delta * cq_point(b, w, p.t, _contraction(p, params.kappa + params.kappa_n(n)), params.phi_n(n) + params.phi)
            for b, p in zip(blocks, probes)
        )
        alpha = params.alpha(n)
        xi = params.xi(alpha)
        x_next = (1.0 - alpha - xi) * w + xi * b_n
        lams = tuple(
            next_lambda(p, lam, params.c_n(n) + params.c, params.rho(n)) for p, lam in zip(probes, s.lams)
        )
        return _State(x_next, s.x, lams), residual_norm(probes)

    start = _State(x0.copy() if x1 is None else x1.copy(), x0.copy(), tuple(i + params.lam1_shift for i in range(len(blocks))))
    return drive(step, start, iterations, callback)
