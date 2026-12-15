"""The restoration problem as a split quasi-variational inequality with three blocks (the paper's problem (2.2)).

Block 0 (H = R^m, A_0 = I, B_0 = B the recording filter, D_0 = I - B, b_0 = 0): the clipping pattern.
    K(x) = C_0 + D_0 x, so x in K(x) iff B x in C_0, where C_0 is the box with
    [tau, inf) on the samples clipped at +tau, (-inf, -tau] on those clipped at -tau, [-tau, tau] on the other
    received samples and R on the lost samples. F_0 = 0.
Block 1 (H_1 = R^|U|, A_1 = S_U B, D_1 = 0, b_1 = 0): the received samples that are not clipped (U).
    C_1 = H_1, F_1(z) = (z - y_U) / (1 + ||z - y_U||^2 / s^2), the score of a multivariate Student t model.
    VI(H_1, F_1) = {y_U}.
Block 2 (H_2 = R^m, A_2 = I, D_2 = 0): the amplitude bound, C_2 = [-1, 1]^m, F_2 = 0.

Then Omega = {x in [-1,1]^m : B x in C_0, (B x)_U = y_U}; it contains the clean signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from sqvi import Block

from .chain import Observation

AMPLITUDE = 1.0


def student_t_score(r: np.ndarray, scale: float) -> np.ndarray:
    """r / (1 + ||r||^2 / s^2): the gradient of (s^2/2) log(1 + ||r||^2 / s^2)."""
    return r / (1.0 + (r @ r) / scale**2)


def clip_box(obs: Observation) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of C_0."""
    lower = np.where(obs.received, -obs.tau, -np.inf)
    upper = np.where(obs.received, obs.tau, np.inf)
    lower = np.where(obs.high, obs.tau, lower)
    upper = np.where(obs.high, np.inf, upper)
    upper = np.where(obs.low, -obs.tau, upper)
    lower = np.where(obs.low, -np.inf, lower)
    return lower, upper


def _zero(v: np.ndarray) -> np.ndarray:
    return np.zeros_like(v)


@dataclass(frozen=True)
class Problem:
    obs: Observation
    scale: float  # s of the Student t score
    blocks: list[Block]


def build(obs: Observation, scale: float) -> Problem:
    filt = obs.filter
    lower, upper = clip_box(obs)
    keep = obs.unclipped
    data = obs.y[keep]

    def lift(z: np.ndarray) -> np.ndarray:
        full = np.zeros(obs.y.size)
        full[keep] = z
        return full

    clipping = Block(
        forward=filt.apply,
        adjoint=filt.adjoint,
        project=lambda v: np.clip(v, lower, upper),
        operator=_zero,
    )
    received = Block(
        forward=lambda x: filt.apply(x)[keep],
        adjoint=lambda z: filt.adjoint(lift(z)),
        project=lambda z: z,
        operator=lambda z: student_t_score(z - data, scale),
    )
    amplitude = Block(
        forward=lambda x: x,
        adjoint=lambda v: v,
        project=lambda v: np.clip(v, -AMPLITUDE, AMPLITUDE),
        operator=_zero,
    )
    return Problem(obs=obs, scale=scale, blocks=[clipping, received, amplitude])


def filter_matrix(obs: Observation) -> sparse.csc_matrix:
    m, filt = obs.y.size, obs.filter
    return filt.gain * sparse.diags([np.ones(m), -filt.rho * np.ones(m - 1)], [0, -1], format="csc")


def norm_constant(obs: Observation) -> float:
    """An upper bound of L = (sum_i ||B_i A_i||^2)^{1/2} in the separation lemma: ||B|| <= g (1 + |rho|) by the
    triangle inequality, ||S_U B|| <= ||B|| and ||I|| = 1. The rate bound stays valid with any upper bound of L."""
    bound = obs.filter.norm_bound()
    return (2.0 * bound**2 + 1.0) ** 0.5


def violation(x: np.ndarray, obs: Observation) -> float:
    """Largest violation of the constraints that define Omega (0 for a point of Omega)."""
    v = obs.filter.apply(x)
    lower, upper = clip_box(obs)
    keep = obs.unclipped
    parts = [
        np.max(np.maximum(lower - v, 0.0)),
        np.max(np.maximum(v - upper, 0.0)),
        np.max(np.abs(v[keep] - obs.y[keep])),
        np.max(np.maximum(np.abs(x) - AMPLITUDE, 0.0)),
    ]
    return float(max(parts))
