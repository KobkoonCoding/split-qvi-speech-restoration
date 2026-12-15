"""Agwu et al., Complex Anal. Oper. Theory 19 (2025) 182, doi:10.1007/s11785-025-01810-7, Algorithm 3.1.

Relaxed bi-inertial Tseng extragradient method. Strong limit: P_Omega(0), the minimum-norm solution.
Parameters: the list used in Experiments 1-3 of the paper. The printed formula for v_n has broken
indices; the weights used here follow Proposition 2.5 of the paper (see Table 1 of the paper).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sqvi.core import Block, Counter, Record

from .common import Callback, Sequence, Vector, as_split_vi, cq_point, drive, inertia, next_lambda, probe, residual_norm


@dataclass(frozen=True)
class AgwuParams:
    theta: float = 1.50
    sigma: float = 1.50
    varpi: float = 0.10
    nu: float = 0.20
    delta: float = 0.25  # delta_{n,i}
    mu1_shift: float = 1.25  # mu_{1,i} = i + mu1_shift
    alpha: Sequence = lambda n: 1.0 / (2 * n + 1) ** 0.5
    eps: Sequence = lambda n: 7.0 / n**1.1
    second_eps: Sequence = lambda n: 7.0 / n**1.1  # delta_n, bound of the second inertia
    xi: Callable[[float], float] = lambda alpha: 0.8 - alpha
    rho: Sequence = lambda n: 50.0 / n**2
    varpi_n: Sequence = lambda n: 0.0
    nu_n: Sequence = lambda n: 0.0


@dataclass(frozen=True)
class _State:
    x: Vector
    x_prev: Vector
    v_prev: Vector
    mus: tuple[float, ...]


def product_weights(delta: float, blocks: int) -> np.ndarray:
    """Weights of w_n, then of blocks 0, ..., N = blocks - 1; they sum to one (Proposition 2.5)."""
    keep = 1.0 - delta
    return np.array([delta] + [delta * keep**t for t in range(1, blocks)] + [keep**blocks])


def run_agwu(
    blocks: list[Block],
    x0: Vector,
    params: AgwuParams,
    iterations: int,
    callback: Callback | None = None,
    x1: Vector | None = None,
) -> tuple[Vector, Record, Counter]:
    """x0, x1 are the paper's two starting points (x1 = x0 if not given); v_0 = x0 as in Step 0."""
    blocks = as_split_vi(blocks, x0)
    weights = product_weights(params.delta, len(blocks))

    def step(index: int, s: _State, count: Counter) -> tuple[_State, float]:
        n = index + 1
        alpha = params.alpha(n)
        theta = inertia(s.x, s.x_prev, params.eps(n), params.theta)
        w = (1.0 - alpha) * (s.x + theta * (s.x - s.x_prev))
        probes = [probe(b, w, mu, count) for b, mu in zip(blocks, s.mus)]
        v = weights[0] * w + sum(
            weight * cq_point(b, w, p.t, p.t - p.r, params.nu_n(n) + params.nu)  # u = t - r
            for weight, b, p in zip(weights[1:], blocks, probes)
        )
        sigma = inertia(v, s.v_prev, params.second_eps(n), params.sigma)
        l_n = v + sigma * (v - s.v_prev)
        xi = params.xi(alpha)
        x_next = xi * l_n + (1.0 - xi) * v
        mus = tuple(
            next_lambda(p, mu, params.varpi_n(n) + params.varpi, params.rho(n)) for p, mu in zip(probes, s.mus)
        )
        return _State(x_next, s.x, v, mus), residual_norm(probes)

    start = _State(x0.copy() if x1 is None else x1.copy(), x0.copy(), x0.copy(), tuple(i + params.mu1_shift for i in range(len(blocks))))
    return drive(step, start, iterations, callback)
