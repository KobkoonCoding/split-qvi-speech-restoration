"""Tests of Algorithm 1 on problems whose limit P_Omega(anchor) is known in closed form."""
import numpy as np
import pytest

from sqvi import Block, Params, project_two_halfspaces, run


def box(lo: float, hi: float):
    return lambda v: np.clip(v, lo, hi)


def identity_block(project, operator) -> Block:
    return Block(forward=lambda x: x, adjoint=lambda v: v, project=project, operator=operator)


def test_two_halfspace_projection_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        point, a1, a2 = rng.normal(size=(3, 3))
        b1, b2 = rng.normal(size=2)
        z = project_two_halfspaces(point, a1, b1, a2, b2)
        assert a1 @ z <= b1 + 1e-9 and a2 @ z <= b2 + 1e-9
        # optimality: no feasible random point is closer
        cand = z + 0.05 * rng.normal(size=(500, 3))
        ok = (cand @ a1 <= b1) & (cand @ a2 <= b2)
        assert np.all(np.linalg.norm(cand[ok] - point, axis=1) >= np.linalg.norm(z - point) - 1e-9)


def test_feasibility_problem_limit_is_projection_of_anchor() -> None:
    # Omega = {x in [-1,1]^n : x_1 + ... + x_n >= 1} through a split block; F_i = 0.
    n = 6
    ones = np.ones(n)
    split = Block(
        forward=lambda x: np.array([ones @ x]),
        adjoint=lambda v: v[0] * ones,
        project=lambda v: np.maximum(v, 1.0),
        operator=lambda v: np.zeros_like(v),
    )
    blocks = [identity_block(box(-1, 1), lambda v: np.zeros_like(v)), split]
    anchor = np.array([-2.0, 0.3, 0.1, -0.5, 0.0, 0.2])
    x, record, _ = run(blocks, anchor, Params(), 3000)
    # closed form: P onto box ∩ halfspace via the KKT shift t: x = clip(anchor + t, -1, 1), sum = 1
    lo, hi = 0.0, 5.0
    for _ in range(100):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if np.clip(anchor + t, -1, 1).sum() < 1 else (lo, t)
    expected = np.clip(anchor + hi, -1, 1)
    assert np.linalg.norm(x - expected) < 1e-4
    assert record.residual[-1] < 1e-4


def test_moving_set_quasi_vi_matches_reduction() -> None:
    # K(x) = C + D x with D = d I, F(x) = x - z: transformed operator F(v) = B^{-1}v - z on C, B = (1 - d) I.
    d, z = 0.4, np.array([2.0, -0.3, 0.5])
    blk = Block(
        forward=lambda x: (1 - d) * x,
        adjoint=lambda v: (1 - d) * v,
        project=box(-0.5, 0.5),
        operator=lambda v: v / (1 - d) - z,
    )
    # solution: v = P_C((1-d) z) is the unique VI solution, x = v / (1 - d)
    expected = np.clip((1 - d) * z, -0.5, 0.5) / (1 - d)
    errors = [np.linalg.norm(run([blk], np.zeros(3), Params(), n)[0] - expected) for n in (100, 1000, 5000)]
    assert errors[2] < 3e-5 and errors[2] < errors[1] < errors[0]


@pytest.mark.parametrize("averaging", [0.0, 1 / ((1 + 5**0.5) / 2)])
def test_residual_bound_of_theorem_4_2(averaging: float) -> None:
    n = 5
    blocks = [identity_block(box(-1, 1), lambda v: v**3 - 0.5)]
    params = Params(averaging=averaging)
    x, record, _ = run(blocks, np.zeros(n), params, 400)
    p = np.full(n, 0.5 ** (1 / 3))
    assert np.linalg.norm(x - p) < 1e-4
    sigma, c = params.sigma, averaging
    for m in (10, 50, 200, 400):
        bound = (1 + sigma) * 1.0 * np.linalg.norm(p) / ((1 - sigma) * (1 - c) * m**0.5)
        assert min(record.residual[:m]) <= bound + 1e-12
