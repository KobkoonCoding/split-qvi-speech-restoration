"""Tests of the four published competitor methods on problems whose limit is known in closed form.

Parameter values are the ones of each paper (Table 1 of the paper). All four methods converge
strongly: Thuy-Toan to P_Omega(x0), the other three to the minimum-norm solution P_Omega(0). Their
anchor weights alpha_n give slow rates, so the limit point is also checked with alpha_n = 1/(n+1),
which every one of the four theorems allows.
"""
from dataclasses import replace

import numpy as np
import pytest

from sqvi import Block
from sqvi.competitors import (
    AgwuParams,
    MannParams,
    ThuyToanParams,
    TsengParams,
    run_agwu,
    run_alakoya_mann,
    run_alakoya_tseng,
    run_thuy_toan,
)
from sqvi.competitors.agwu import product_weights
from sqvi.competitors.common import TRIVIAL_INPUT, as_split_vi
from sqvi.competitors.thuy_toan import armijo_gamma, output_weights

# name -> (run, paper parameters, anchored at x0?)
METHODS = {
    "thuy_toan": (run_thuy_toan, ThuyToanParams(), True),
    "alakoya_mann": (run_alakoya_mann, MannParams(), False),
    "alakoya_tseng": (run_alakoya_tseng, TsengParams(), False),
    "agwu": (run_agwu, AgwuParams(), False),
}
ANCHOR = np.array([-2.0, 0.3, 0.1, -0.5, 0.0, 0.2])
# Alakoya-Mewomo's published c_{n,i} = 15/n^0.1 keeps their step far above 1/L for any practical n. The
# value 0 is used only to check the implementation where the published one stalls.
MANN_ZERO_C = replace(MannParams(), c_n=lambda n: 0.0)
# Error bounds after 10000 iterations with the paper parameters: (feasibility, quasi-VI). The error
# decays like the anchor weight allows: about 1/n (Thuy-Toan, Mann), n^(-1/3) (Tseng, alpha = 1/(3n+2))
# and n^(-1/2) (Agwu, alpha = (2n+1)^(-1/2)).
PAPER_TOL = {
    "thuy_toan": (1e-4, 2e-3),
    "alakoya_mann": (2e-2, 2e-4),
    "alakoya_tseng": (1.5e-1, 5e-3),
    "agwu": (5e-2, 2.5e-1),
}


def box(lo: float, hi: float):
    return lambda v: np.clip(v, lo, hi)


def identity_block(project, operator) -> Block:
    return Block(forward=lambda x: x, adjoint=lambda v: v, project=project, operator=operator)


def feasibility_blocks(n: int = 6) -> list[Block]:
    """Omega = {x in [-1,1]^n : x_1 + ... + x_n >= 1}; the halfspace is a split block, F_i = 0."""
    ones = np.ones(n)
    split = Block(
        forward=lambda x: np.array([ones @ x]),
        adjoint=lambda v: v[0] * ones,
        project=lambda v: np.maximum(v, 1.0),
        operator=lambda v: np.zeros_like(v),
    )
    return [identity_block(box(-1, 1), lambda v: np.zeros_like(v)), split]


def projection_on_omega(point: np.ndarray) -> np.ndarray:
    """Closed form through the KKT shift t: x = clip(point + t, -1, 1) with sum(x) = 1."""
    if np.clip(point, -1, 1).sum() >= 1:
        return np.clip(point, -1, 1)
    lo, hi = 0.0, 5.0
    for _ in range(100):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if np.clip(point + t, -1, 1).sum() < 1 else (lo, t)
    return np.clip(point + hi, -1, 1)


def fast_anchor(params):
    return replace(params, alpha=lambda n: 1.0 / (n + 1))


@pytest.mark.parametrize("name", METHODS)
def test_feasibility_limit_is_the_point_named_by_the_theorem(name: str) -> None:
    run, params, anchored = METHODS[name]
    expected = projection_on_omega(ANCHOR if anchored else np.zeros(6))
    other = projection_on_omega(np.zeros(6) if anchored else ANCHOR)
    x, _, _ = run(feasibility_blocks(), ANCHOR, fast_anchor(params), 50000 if name == "agwu" else 5000)
    assert np.linalg.norm(x - expected) < 2e-2
    assert np.linalg.norm(x - expected) < 0.1 * np.linalg.norm(x - other)


@pytest.mark.parametrize("name", METHODS)
def test_feasibility_with_paper_parameters_approaches_omega_and_limit(name: str) -> None:
    run, params, anchored = METHODS[name]
    expected = projection_on_omega(ANCHOR if anchored else np.zeros(6))
    runs = [run(feasibility_blocks(), ANCHOR, params, n) for n in (100, 1000, 10000)]
    errors = [np.linalg.norm(x - expected) for x, _, _ in runs]
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < PAPER_TOL[name][0]


def quasi_vi_errors(run, params, lengths) -> list[float]:
    """K(x) = C + D x with D = d I, F(x) = x - z: transformed operator F(v) = B^{-1}v - z on C, B = (1 - d) I."""
    d, z = 0.4, np.array([2.0, -0.3, 0.5])
    blk = Block(
        forward=lambda x: (1 - d) * x,
        adjoint=lambda v: (1 - d) * v,
        project=box(-0.5, 0.5),
        operator=lambda v: v / (1 - d) - z,
    )
    expected = np.clip((1 - d) * z, -0.5, 0.5) / (1 - d)
    return [float(np.linalg.norm(run([blk], np.zeros(3), params, n)[0] - expected)) for n in lengths]


@pytest.mark.parametrize("name", METHODS)
def test_moving_set_quasi_vi_matches_reduction(name: str) -> None:
    run, params, _ = METHODS[name]
    params = MANN_ZERO_C if name == "alakoya_mann" else params
    errors = quasi_vi_errors(run, params, (100, 1000, 10000))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < PAPER_TOL[name][1]


def test_mann_published_c_n_stalls_on_the_quasi_vi() -> None:
    """With the published c_n the iterates oscillate and stay away from the solution, while c = 0 reaches 1e-4 by
    n = 10000. The oscillation depends on rounding, so only a lower bound on the error is checked."""
    errors = quasi_vi_errors(run_alakoya_mann, MannParams(), (1000, 10000))
    assert min(errors) > 1e-2


def counted_blocks(blocks: list[Block], tally: dict[str, int]) -> list[Block]:
    def wrap(key: str, fn):
        def inner(v):
            tally[key] += 1
            return fn(v)

        return inner

    return [
        Block(b.forward, b.adjoint, wrap("projections", b.project), wrap("operator", b.operator))
        for b in blocks
    ]


def stretched_blocks() -> list[Block]:
    """A split block with ||A_1|| = 5, so that the Armijo test of Thuy-Toan rejects the first trials."""
    ones = np.ones(4)
    stretched = Block(
        forward=lambda x: 5.0 * x,
        adjoint=lambda v: 5.0 * v,
        project=box(-1, 1),
        operator=lambda v: v - 0.5 * ones,
    )
    return [identity_block(box(-1, 1), lambda v: v - 2.0 * ones), stretched]


@pytest.mark.parametrize("name", METHODS)
def test_counter_equals_actual_evaluations(name: str) -> None:
    run, params, _ = METHODS[name]
    tally = {"operator": 0, "projections": 0}
    _, record, count = run(counted_blocks(stretched_blocks(), tally), np.zeros(4), params, 25)
    assert count.operator_calls == tally["operator"] == 2 * 2 * 25
    assert count.projections == tally["projections"] == 2 * 25
    assert record.operator_calls == [4 * (n + 1) for n in range(25)]
    assert len(record.residual) == 25


@pytest.mark.parametrize("name", METHODS)
def test_callback_sees_every_iterate(name: str) -> None:
    run, params, _ = METHODS[name]
    seen: list[tuple[int, np.ndarray]] = []
    x, _, _ = run(stretched_blocks(), np.zeros(4), params, 5, callback=lambda n, x, c: seen.append((n, x.copy())))
    assert [n for n, _ in seen] == [0, 1, 2, 3, 4]
    np.testing.assert_array_equal(seen[-1][1], x)


@pytest.mark.parametrize("name", METHODS)
def test_start_point_is_not_modified(name: str) -> None:
    run, params, _ = METHODS[name]
    x0 = ANCHOR.copy()
    run(feasibility_blocks(), x0, params, 10)
    np.testing.assert_array_equal(x0, ANCHOR)


def test_armijo_gamma_is_the_first_trial_that_passes() -> None:
    # smallest kappa with mu nu^kappa * 25 <= 0.9 * 1, the trials before it are rejected
    gamma = armijo_gamma(mu=1.3, nu=0.9, tau=0.9, image_sq=25.0, direction_sq=1.0)
    assert gamma * 25.0 <= 0.9 < gamma / 0.9 * 25.0
    assert armijo_gamma(mu=1.3, nu=0.9, tau=0.9, image_sq=0.0, direction_sq=0.0) == 1.3


def test_thuy_toan_weights_reproduce_the_paper_examples() -> None:
    np.testing.assert_allclose(output_weights(11), [10 / 11, 2 / 121] + [1 / 121] * 9)  # Example 4.1
    np.testing.assert_allclose(output_weights(2), [0.5, 0.5])  # Example 4.3
    np.testing.assert_allclose(output_weights(1), [1.0])


def test_agwu_product_weights_sum_to_one() -> None:
    weights = product_weights(0.25, blocks=4)
    np.testing.assert_allclose(weights, [0.25, 0.1875, 0.140625, 0.10546875, 0.31640625])
    assert weights.sum() == pytest.approx(1.0)


def test_block_zero_that_is_not_the_identity_gets_an_input_block() -> None:
    x0 = np.zeros(4)
    shifted = Block(lambda x: x - 2.0, lambda v: v, box(-1, 1), lambda v: v)
    scaled = Block(lambda x: 0.6 * x, lambda v: 0.6 * v, box(-1, 1), lambda v: v)
    wide = Block(lambda x: x[:2], lambda v: np.concatenate([v, 0 * v]), box(-1, 1), lambda v: v)
    assert as_split_vi([shifted], x0) == [shifted]
    assert as_split_vi([scaled], x0) == [TRIVIAL_INPUT, scaled]
    assert as_split_vi([wide], x0) == [TRIVIAL_INPUT, wide]


@pytest.mark.parametrize("name", METHODS)
def test_input_block_is_the_zero_problem_on_the_whole_space_and_is_not_counted(name: str) -> None:
    run, params, _ = METHODS[name]
    scaled = Block(lambda x: 0.6 * x - 0.1, lambda v: 0.6 * v, box(-0.5, 0.5), lambda v: v - 1.0)
    explicit = identity_block(lambda v: v, lambda v: np.zeros_like(v))
    x_added, _, added = run([scaled], np.ones(3), params, 40)
    x_given, _, given = run([explicit, scaled], np.ones(3), params, 40)
    np.testing.assert_allclose(x_added, x_given, rtol=0, atol=1e-13)
    assert (added.operator_calls, added.projections) == (80, 40)
    assert (given.operator_calls, given.projections) == (160, 80)


def test_runaway_iterates_and_endless_searches_raise() -> None:
    cubic = identity_block(lambda v: v, lambda v: 1e200 * v**3)
    with pytest.raises(FloatingPointError), np.errstate(all="ignore"):
        run_alakoya_tseng([cubic], np.full(2, 1e60), TsengParams(), 5)
    with pytest.raises(RuntimeError):
        armijo_gamma(mu=1.3, nu=0.9, tau=0.9, image_sq=np.inf, direction_sq=1.0)


# ---------------------------------------------------------------- the papers' own examples


def iterations_to_stop(run, blocks, x0, x1, params, tol: float, cap: int = 1000) -> int:
    """First n with ||x_{n+1} - x_n|| < tol (the stopping rule of the papers), or cap + 1."""
    iterates = [x1]
    run(blocks, x0, params, cap, callback=lambda n, x, c: iterates.append(x.copy()), x1=x1)
    steps = np.linalg.norm(np.diff(np.array(iterates), axis=0), axis=1)
    hits = np.nonzero(steps < tol)[0]
    return int(hits[0]) + 1 if hits.size else cap + 1


def antidiagonal(m: int) -> np.ndarray:
    matrix = np.zeros((m, m))
    for j in range(m):
        matrix[j, m - 1 - j] = -1.0 if m - 1 - j > j else 1.0
    return matrix


def scaled_block(scale: float, project, operator) -> Block:
    return Block(lambda x: scale * x, lambda v: scale * v, project, operator)


# theta = sigma = 0 switches Agwu's two inertial steps off (admissible, but not their published values)
AGWU_NO_INERTIA = replace(AgwuParams(), theta=0.0, sigma=0.0)


def test_agwu_experiment_1_reaches_the_reported_order_only_without_inertia() -> None:
    # Example 5.1, reported 12, 25, 26, 38 iterations for m = 20, 40, 60, 80 (N = 3, random starts)
    rng = np.random.default_rng(0)
    for m in (20, 40, 60, 80):
        k = antidiagonal(m)
        blocks = [scaled_block(1.0 if i == 0 else 3 / (i + 1), lambda v: v, lambda v, k=k: k @ v) for i in range(4)]
        x0, x1 = rng.uniform(-1, 1, m), rng.uniform(-1, 1, m)
        assert iterations_to_stop(run_agwu, blocks, x0, x1, AGWU_NO_INERTIA, 1e-3) <= 40
    assert iterations_to_stop(run_agwu, blocks, x0, x1, AgwuParams(), 1e-3) > 1000


def test_agwu_experiment_2_reaches_the_reported_count_only_without_inertia() -> None:
    # Example 5.2 case I, reported 40 iterations
    blocks = [
        scaled_block(
            2 / (i + 2),
            lambda v, i=i: np.clip(v, -1 - i, 2 + i),
            lambda v, i=i: (i + 1) * np.array([-v[0] * np.exp(v[1]), v[1]]),
        )
        for i in range(6)
    ]
    with np.errstate(over="ignore"):
        x0, x1 = np.array([2.0, 1.0]), np.array([0.0, 3.0])
        taken = iterations_to_stop(run_agwu, blocks, x0, x1, AGWU_NO_INERTIA, 1e-3)
        published = iterations_to_stop(run_agwu, blocks, x0, x1, AgwuParams(), 1e-3)
    assert 30 <= taken <= 50
    assert published > 1000


def test_mann_main_example_stops_only_with_vanishing_c_n() -> None:
    # Example 6.1: S = N N^T + skew + diagonal; the paper states no c_{n,i} for it
    rng = np.random.default_rng(1)
    m = 25
    n_mat, q_mat = rng.uniform(-3, 3, (m, m)), rng.uniform(-3, 3, (m, m))
    s_mat = n_mat @ n_mat.T + (q_mat - q_mat.T) / 2 + np.diag(rng.uniform(0, 3, m))
    blocks = [
        scaled_block(3 / (i + 3), lambda v, i=i: np.clip(v, -(i + 2), i + 2), lambda v: s_mat @ v) for i in range(5)
    ]
    x0, x1 = rng.uniform(-1, 1, m), rng.uniform(-1, 1, m)
    assert iterations_to_stop(run_alakoya_mann, blocks, x0, x1, MANN_ZERO_C, 1e-3) <= 1000
    assert iterations_to_stop(run_alakoya_mann, blocks, x0, x1, MannParams(), 1e-3) > 1000


# ---------------------------------------------------------------- iterate-by-iterate reference


def reference_problem() -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(A, b, M, q) of three blocks with offsets and F(v) = M v + q + tanh(v)/10, solvable inside the boxes."""
    rng = np.random.default_rng(0)
    x_star = rng.uniform(-0.3, 0.3, size=5)
    data = []
    for i, rows in enumerate((5, 3, 7)):
        a_mat = np.eye(5) if i == 0 else rng.normal(size=(rows, 5))
        b = np.zeros(5) if i == 0 else a_mat @ x_star - rng.uniform(-0.5, 0.5, size=rows)
        g, k = rng.normal(size=(rows, rows)), rng.normal(size=(rows, rows))
        m_mat = g @ g.T / rows + (k - k.T)
        y_star = a_mat @ x_star - b
        data.append((a_mat, b, m_mat, -m_mat @ y_star - 0.1 * np.tanh(y_star)))
    return data


DATA = reference_problem()


def ref_t(i: int, x: np.ndarray) -> np.ndarray:
    return DATA[i][0] @ x - DATA[i][1]


def ref_f(i: int, v: np.ndarray) -> np.ndarray:
    return DATA[i][2] @ v + DATA[i][3] + 0.1 * np.tanh(v)


def ref_probe(i: int, w: np.ndarray, lam: float):
    """t, y, F(t) - F(y)."""
    t = ref_t(i, w)
    y = np.clip(t - lam * ref_f(i, t), -1, 1)
    return t, y, ref_f(i, t) - ref_f(i, y)


def ref_lambda(t, y, df, lam: float, factor: float, rho: float) -> float:
    size = np.linalg.norm(df)
    return lam + rho if size == 0 else min(factor * np.linalg.norm(t - y) / size, lam + rho)


def ref_cq(i: int, w, u, factor: float):
    t = ref_t(i, w)
    g = DATA[i][0].T @ (t - u)
    return w if np.linalg.norm(g) == 0 else w - factor * (t - u) @ (t - u) / (g @ g) * g


def ref_inertia(cap: float, bound: float, a, b) -> float:
    d = np.linalg.norm(a - b)
    return cap if d == 0 else min(cap, bound / d)


def ref_mann(x0: np.ndarray, iterations: int) -> list[np.ndarray]:
    x, xp, lam, out = x0, x0, [i + 1.2 for i in range(3)], []
    for n in range(1, iterations + 1):
        alpha = 1 / (2 * n + 3)
        w = x + ref_inertia(0.99, 1 / (2 * n + 3) ** 3, x, xp) * (x - xp)
        total = 0
        for i in range(3):
            t, y, df = ref_probe(i, w, lam[i])
            r = t - y - lam[i] * df
            beta = 0 if r @ r == 0 else (1.96 + 2 / (n + 1)) * ((t - y) @ r) / (r @ r)
            total = total + ref_cq(i, w, t - beta * r, 3 / (n + 1) + 0.98) / 3
            lam[i] = ref_lambda(t, y, df, lam[i], 15 / n**0.1 + 0.97, 10 / n**2)
        xi = (1 - alpha) / 2
        x, xp = (1 - alpha - xi) * w + xi * total, x
        out.append(x)
    return out


def ref_tseng(x0: np.ndarray, iterations: int) -> list[np.ndarray]:
    x, xp, lam, out = x0, x0, [i + 1.25 for i in range(3)], []
    for n in range(1, iterations + 1):
        theta = ref_inertia(1.5, 5 / (3 * n + 2) ** 3, x, xp)
        w = (1 - 1 / (3 * n + 2)) * (x + theta * (x - xp))
        v = 0
        for i in range(3):
            t, y, df = ref_probe(i, w, lam[i])
            v = v + ref_cq(i, w, y + lam[i] * df, 0.2) / 3
            lam[i] = ref_lambda(t, y, df, lam[i], 0.1, 50 / n**2)
        xi = (n + 1) / (2 * n + 1)
        x, xp = xi * w + (1 - xi) * v, x
        out.append(x)
    return out


def ref_agwu(x0: np.ndarray, iterations: int) -> list[np.ndarray]:
    x, xp, vp, mu, out = x0, x0, x0, [i + 1.25 for i in range(3)], []
    weights = (0.25 * 0.75, 0.25 * 0.75**2, 0.75**3)
    for n in range(1, iterations + 1):
        alpha = 1 / (2 * n + 1) ** 0.5
        w = (1 - alpha) * (x + ref_inertia(1.5, 7 / n**1.1, x, xp) * (x - xp))
        v = 0.25 * w
        for i in range(3):
            t, y, df = ref_probe(i, w, mu[i])
            v = v + weights[i] * ref_cq(i, w, y + mu[i] * df, 0.2)
            mu[i] = ref_lambda(t, y, df, mu[i], 0.1, 50 / n**2)
        ell = v + ref_inertia(1.5, 7 / n**1.1, v, vp) * (v - vp)
        xi = 0.8 - alpha
        x, xp, vp = xi * ell + (1 - xi) * v, x, v
        out.append(x)
    return out


def ref_thuy(x0: np.ndarray, iterations: int) -> list[np.ndarray]:
    """The Armijo test is evaluated as printed, with z recomputed for every trial."""
    x, x1, x2, lam, out = x0, x0, x0, [1.0] * 3, []
    delta = (2 / 3, 2 / 9, 1 / 9)
    for k in range(2, iterations + 2):
        spread = np.linalg.norm(x1 - x) + np.linalg.norm(x2 - x1)
        theta = 0.5 if spread == 0 else min(0.5, 1 / (k + 1) ** 2 / spread)
        w = x + theta * (x1 - x) + theta * (x2 - x1)
        pull = []
        for i in range(3):
            t, y, df = ref_probe(i, w, lam[i])
            pull.append(0.99 * (t - y - lam[i] * df))
            lam[i] = ref_lambda(t, y, df, lam[i], 1 / (3 * k + 1) ** 3 + 0.96, 1 / (k**5 + 1))
        gamma = 1.3
        while True:
            z = sum(delta[i] * (w - gamma * DATA[i][0].T @ pull[i]) for i in range(3))
            image = sum(delta[i] * 0.5 * np.sum((ref_t(i, z) - ref_t(i, w)) ** 2) for i in range(3))
            if gamma * image <= 0.9 * 0.5 * np.sum((z - w) ** 2):
                break
            gamma *= 0.9
        alpha = 1 / (10 * (k + 1))
        x, x1, x2 = alpha * x0 + (1 - alpha) * z, x, x1
        out.append(x)
    return out


@pytest.mark.parametrize(
    "run, params, reference",
    [
        (run_thuy_toan, ThuyToanParams(), ref_thuy),
        (run_alakoya_mann, MannParams(), ref_mann),
        (run_alakoya_tseng, TsengParams(), ref_tseng),
        (run_agwu, AgwuParams(), ref_agwu),
    ],
    ids=METHODS,
)
def test_iterates_match_an_independent_reference(run, params, reference) -> None:
    blocks = [
        Block(
            lambda x, i=i: ref_t(i, x),
            lambda v, i=i: DATA[i][0].T @ v,
            box(-1, 1),
            lambda v, i=i: ref_f(i, v),
        )
        for i in range(3)
    ]
    x0 = np.array([1.5, -2.0, 0.7, 2.2, -0.4])
    seen: list[np.ndarray] = []
    run(blocks, x0, params, 30, callback=lambda n, x, c: seen.append(x.copy()))
    np.testing.assert_allclose(seen, reference(x0, 30), rtol=1e-10, atol=1e-10)
