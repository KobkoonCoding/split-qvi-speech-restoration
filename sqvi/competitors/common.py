"""Pieces shared by the four competitor methods.

All four start an iteration on block i the same way: t = forward(w), y = P_C(t - lambda F(t)) and the
direction r = t - y - lambda (F(t) - F(y)). The methods differ in how they use r. `Record.residual`
is sqrt(sum_i ||t_i - y_i||^2) at the point w where the method evaluates its own step.

The four papers solve: x in VI(C_0, F_0) with A_i x in VI(C_i, F_i), A_i linear and block 0 the space of x
itself. The offsets of affine `forward` maps move into the sets, which leaves every iterate unchanged. When
block 0 does not have the identity as linear part, `as_split_vi` adds the input block (H, F = 0), so that
all given blocks are output sets and the problem is the same, in the same variable x.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from sqvi.core import Block, Counter, Record

Vector = np.ndarray
Sequence = Callable[[int], float]
Callback = Callable[[int, Vector, Counter], None]


class HasIterate(Protocol):
    @property
    def x(self) -> Vector: ...


State = TypeVar("State", bound=HasIterate)


@dataclass(frozen=True)
class Probe:
    t: Vector
    y: Vector
    r: Vector
    gap: float  # ||t - y||
    operator_gap: float  # ||F(t) - F(y)||


def probe(block: Block, w: Vector, lam: float, count: Counter) -> Probe:
    if block is TRIVIAL_INPUT:
        return Probe(t=w, y=w, r=np.zeros_like(w), gap=0.0, operator_gap=0.0)
    t = block.forward(w)
    ft = block.operator(t)
    y = block.project(t - lam * ft)
    fy = block.operator(y)
    count.operator_calls += 2
    count.projections += 1
    return Probe(
        t=t,
        y=y,
        r=(t - y) - lam * (ft - fy),
        gap=float(np.linalg.norm(t - y)),
        operator_gap=float(np.linalg.norm(ft - fy)),
    )


def _identity(v: Vector) -> Vector:
    return v


# The input problem VI(H, 0). It has no operator and no projection, so it is never counted.
TRIVIAL_INPUT = Block(forward=_identity, adjoint=_identity, project=_identity, operator=np.zeros_like)


def as_split_vi(blocks: list[Block], x0: Vector) -> list[Block]:
    """The blocks as a problem of the papers' class: block 0 must have the identity as its linear part."""
    offset = blocks[0].forward(np.zeros_like(x0))
    probes = np.random.default_rng(0).standard_normal((2, x0.size))
    if offset.shape == x0.shape and all(np.allclose(blocks[0].forward(v) - offset, v) for v in probes):
        return blocks
    return [TRIVIAL_INPUT, *blocks]


def next_lambda(p: Probe, lam: float, factor: float, growth: float) -> float:
    """The non-monotone self-adaptive step size used by all four papers."""
    if p.operator_gap == 0.0:
        return lam + growth
    return min(factor * p.gap / p.operator_gap, lam + growth)


def inertia(x: Vector, x_prev: Vector, bound: float, cap: float) -> float:
    """The largest inertial weight allowed: min(cap, bound / ||x - x_prev||)."""
    distance = float(np.linalg.norm(x - x_prev))
    return cap if distance == 0.0 else min(cap, bound / distance)


def cq_point(block: Block, w: Vector, t: Vector, u: Vector, factor: float) -> Vector:
    """w + eta A^*(u - t) with eta = factor ||t - u||^2 / ||A^*(t - u)||^2 (eta = 0 if A^*(t - u) = 0)."""
    direction = block.adjoint(t - u)
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        return w
    return w - factor * (float(np.linalg.norm(t - u)) / length) ** 2 * direction


def residual_norm(probes: list[Probe]) -> float:
    return float(np.sqrt(sum(p.gap**2 for p in probes)))


def drive(
    step: Callable[[int, State, Counter], tuple[State, float]],
    state: State,
    iterations: int,
    callback: Callback | None,
) -> tuple[Vector, Record, Counter]:
    """Run `step(n, state, count) -> (new_state, residual)` for n = 0, 1, ..."""
    count, record = Counter(), Record()
    for n in range(iterations):
        state, residual = step(n, state, count)
        if not np.all(np.isfinite(state.x)):
            raise FloatingPointError(f"the iterate is not finite after iteration {n}")
        record.residual.append(residual)
        record.operator_calls.append(count.operator_calls)
        if callback is not None:
            callback(n, state.x, count)
    return state.x, record, count
