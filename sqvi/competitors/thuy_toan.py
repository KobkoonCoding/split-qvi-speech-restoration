"""Thuy and Toan, Optimization 2026, doi:10.1080/02331934.2026.2660888, Algorithm 3.1, with
g = (1/2)||.||^2, so that every Bregman projection is the metric projection.

Two-step inertial, Tseng-type step, Armijo-type search for the step gamma of the split part, Halpern
anchor at x0. Strong limit: P_Omega(x0). Parameters: Example 4.1 of the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sqvi.core import Block, Counter, Record

from .common import Callback, Sequence, Vector, as_split_vi, drive, next_lambda, probe, residual_norm

MAX_TRIALS = 1000


@dataclass(frozen=True)
class ThuyToanParams:
    lam1: float = 1.0
    theta: float = 0.5
    mu: float = 1.3
    tau: float = 0.9
    nu: float = 0.9
    xi: float = 0.99
    a: float = 0.96
    alpha: Sequence = lambda k: 1.0 / (10.0 * (k + 1))
    eta: Sequence = lambda k: 1.0 / (k + 1) ** 2
    a_k: Sequence = lambda k: 1.0 / (3 * k + 1) ** 3
    rho: Sequence = lambda k: 1.0 / (k**5 + 1)


@dataclass(frozen=True)
class _State:
    x: Vector  # x_k
    x1: Vector  # x_{k-1}
    x2: Vector  # x_{k-2}
    lams: tuple[float, ...]


def output_weights(blocks: int) -> np.ndarray:
    """delta_0 = N/(N+1), delta_1 = 2/(N+1)^2, delta_j = 1/(N+1)^2 for j >= 2, with N = blocks - 1."""
    if blocks == 1:
        return np.ones(1)
    weights = np.full(blocks, 1.0 / blocks**2)
    weights[0] = (blocks - 1) / blocks
    weights[1] = 2.0 / blocks**2
    return weights


def armijo_gamma(mu: float, nu: float, tau: float, image_sq: float, direction_sq: float) -> float:
    """First gamma = mu nu^kappa with gamma * image_sq <= tau * direction_sq.

    For g = (1/2)||.||^2 and z = w - gamma d, the test (11) of the paper reads
    gamma * sum_j delta_j ||A_j d||^2 <= tau ||d||^2 (A_j the linear part), so no trial needs an
    operator value or a projection.
    """
    gamma = mu
    for _ in range(MAX_TRIALS):
        if gamma * image_sq <= tau * direction_sq:
            return gamma
        gamma *= nu
    raise RuntimeError("the Armijo search (11) did not terminate")


def run_thuy_toan(
    blocks: list[Block],
    x0: Vector,
    params: ThuyToanParams,
    iterations: int,
    callback: Callback | None = None,
) -> tuple[Vector, Record, Counter]:
    """x0 is the Halpern anchor; the two other starting points x1, x2 are taken equal to x0."""
    blocks = as_split_vi(blocks, x0)
    anchor = x0.copy()
    weights = output_weights(len(blocks))
    offsets = [b.forward(np.zeros_like(anchor)) for b in blocks]

    def step(n: int, s: _State, count: Counter) -> tuple[_State, float]:
        k = n + 2  # the paper's first iteration is k = 2
        spread = float(np.linalg.norm(s.x1 - s.x) + np.linalg.norm(s.x2 - s.x1))
        theta = params.theta if spread == 0.0 else min(params.theta, params.eta(k) / spread)
        w = s.x + theta * (s.x1 - s.x) + theta * (s.x2 - s.x1)
        probes = [probe(b, w, lam, count) for b, lam in zip(blocks, s.lams)]
        direction = sum(
            delta * b.adjoint(params.xi * p.r)  # A_j^*(t_j - u_j) with u_j = t_j - xi r_j
            for delta, b, p in zip(weights, blocks, probes)
        )
        image_sq = sum(
            delta * float(np.sum((b.forward(direction) - offset) ** 2))
            for delta, b, offset in zip(weights, blocks, offsets)
        )
        gamma = armijo_gamma(params.mu, params.nu, params.tau, image_sq, float(direction @ direction))
        alpha = params.alpha(k)
        x_next = alpha * anchor + (1.0 - alpha) * (w - gamma * direction)
        lams = tuple(
            next_lambda(p, lam, params.a_k(k) + params.a, params.rho(k)) for p, lam in zip(probes, s.lams)
        )
        return _State(x_next, s.x, s.x1, lams), residual_norm(probes)

    start = _State(anchor, anchor, anchor, (params.lam1,) * len(blocks))
    return drive(step, start, iterations, callback)
