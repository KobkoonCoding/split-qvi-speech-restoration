"""Tests of the voice restoration model (sqvi/speech): operators, assumptions, reference solutions, Algorithm 1."""
from __future__ import annotations

import numpy as np
import pytest

from sqvi import GOLDEN, Params, run
from sqvi.speech import chain, data, metrics, model, prior, reference, spade

RNG_SEED = 7


def synthetic_speech(m: int, seed: int = 0) -> np.ndarray:
    """A sum of decaying harmonic bursts with peak 0.95, enough to exercise clipping and packet loss."""
    rng = np.random.default_rng(seed)
    t = np.arange(m)
    x = np.zeros(m)
    for start in range(0, m, 400):
        f0 = rng.uniform(0.01, 0.04)
        env = np.exp(-((t - start - 200) / 120.0) ** 2)
        x += env * sum(rng.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6)) for k in (1, 2, 3))
    return 0.95 * x / np.max(np.abs(x))


@pytest.fixture(scope="module")
def instance() -> tuple[np.ndarray, chain.Observation]:
    x = synthetic_speech(1600)
    spec = chain.ChainSpec(filter=chain.Filter.two_tap(0.5), clip_share=0.05, loss_share=0.1, packet=80)
    obs = chain.record(x, spec, np.random.default_rng(RNG_SEED))
    return x, obs


FILTERS = (chain.Filter.two_tap(0.5), chain.Filter.two_tap(0.8), chain.Filter.pre_emphasis(0.68))


@pytest.mark.parametrize("filt", FILTERS)
def test_filter_adjoint_inverse_and_norm(filt: chain.Filter) -> None:
    rng = np.random.default_rng(0)
    x, v = rng.normal(size=(2, 500))
    assert abs(filt.apply(x) @ v - x @ filt.adjoint(v)) < 1e-10
    assert np.allclose(filt.inverse(filt.apply(x)), x)
    dense = np.array([filt.apply(e) for e in np.eye(60)]).T
    assert np.linalg.norm(dense, 2) <= filt.norm_bound() + 1e-12


def test_moving_set_is_the_filter_constraint(instance) -> None:
    # x in K(x) = C_0 + D_0 x with D_0 = I - B  <=>  B x in C_0, and D_0 = (1 - g) I + g rho S is not zero.
    x, obs = instance
    filt = obs.filter
    shift = np.concatenate([[0.0], x[:-1]])
    d0x = (1 - filt.gain) * x + filt.gain * filt.rho * shift
    assert np.linalg.norm(d0x) > 0
    lower, upper = model.clip_box(obs)
    assert np.all((x - d0x >= lower - 1e-12) & (x - d0x <= upper + 1e-12))
    assert np.allclose(x - d0x, filt.apply(x))


def test_clean_signal_lies_in_omega(instance) -> None:
    x, obs = instance
    assert model.violation(x, obs) <= 1e-12
    assert obs.high.any() and obs.low.any() and (~obs.received).any()


def test_block_adjoints(instance) -> None:
    _, obs = instance
    problem = model.build(obs, scale=1.0)
    rng = np.random.default_rng(1)
    for block in problem.blocks:
        x = rng.normal(size=obs.y.size)
        v = rng.normal(size=block.forward(x).size)
        assert abs(block.forward(x) @ v - x @ block.adjoint(v)) < 1e-9


def test_student_t_score_is_pseudomonotone_not_monotone() -> None:
    rng = np.random.default_rng(2)
    scale, y = 0.5, rng.normal(size=6)
    op = lambda z: model.student_t_score(z - y, scale)  # noqa: E731
    for _ in range(20000):
        u, w = y + 2.0 * rng.normal(size=(2, 6))
        if op(u) @ (w - u) >= 0:
            assert op(w) @ (w - u) >= -1e-12
    # a non-monotone pair on a ray from y beyond the scale
    e = np.eye(6)[0]
    u, w = y + 2.0 * scale * e, y + 4.0 * scale * e
    assert (op(u) - op(w)) @ (u - w) < 0


def test_student_t_score_is_one_lipschitz() -> None:
    rng = np.random.default_rng(3)
    for _ in range(5000):
        u, w = rng.normal(size=(2, 4)) * rng.uniform(0.01, 10)
        scale = rng.uniform(0.1, 3)
        gap = np.linalg.norm(model.student_t_score(u, scale) - model.student_t_score(w, scale))
        assert gap <= np.linalg.norm(u - w) + 1e-12


def test_clarabel_and_osqp_agree(instance) -> None:
    x, obs = instance
    a = prior.anchor(obs, prior.PriorSpec(order=16, context=200))
    p1 = reference.closest(obs, a)
    p2 = reference.closest_osqp(obs, a)
    assert model.violation(p1, obs) < 1e-8
    assert np.linalg.norm(p1 - p2) <= 1e-6 * np.linalg.norm(p1 - a) + 1e-9


def test_reference_is_the_projection(instance) -> None:
    # Projection characterization: <a - p, z - p> <= 0 for points z of Omega (the clean signal and P_Omega(0)).
    x, obs = instance
    a = prior.anchor(obs, prior.PriorSpec(order=16, context=200))
    p = reference.closest(obs, a)
    for z in (x, reference.closest(obs, np.zeros_like(x)), 0.5 * (x + p)):
        assert (a - p) @ (z - p) <= 1e-7


def test_algorithm_one_reaches_the_reference_and_the_rate_bound(instance) -> None:
    x, obs = instance
    a = prior.anchor(obs, prior.PriorSpec(order=16, context=200))
    p = reference.closest(obs, a)
    problem = model.build(obs, scale=0.1 * np.linalg.norm(obs.y[obs.unclipped]))
    params = Params()
    xn, record, _ = run(problem.blocks, a, params, 3000)
    assert np.linalg.norm(xn - p) <= 1e-3 * np.linalg.norm(p - a)
    lip = model.norm_constant(obs)
    best = np.minimum.accumulate(record.residual)
    m = np.arange(1, best.size + 1)
    bound = GOLDEN**2 * (1 + params.sigma) * lip * np.linalg.norm(p - a) / ((1 - params.sigma) * np.sqrt(m))
    assert np.all(best <= bound)


def test_metrics() -> None:
    rng = np.random.default_rng(4)
    s = rng.normal(size=1000)
    noise = 0.1 * rng.normal(size=1000)
    assert abs(metrics.snr(s + noise, s) - 20 * np.log10(np.linalg.norm(s) / np.linalg.norm(noise))) < 1e-12
    assert metrics.si_sdr(3.0 * s + 1e-6 * noise, s) > 100  # scaling does not count as distortion


def test_ar_fill_recovers_a_sinusoid() -> None:
    t = np.arange(2000)
    s = np.sin(2 * np.pi * 0.013 * t) + 0.5 * np.sin(2 * np.pi * 0.031 * t)
    missing = np.zeros(2000, dtype=bool)
    missing[900:940] = True
    filled = prior.ar_fill(np.where(missing, 0.0, s), missing, order=32, context=400)
    err = filled[missing] - s[missing]
    # the autocorrelation fit over 400 samples is not exact for sinusoids, but it is far better than a zero fill
    assert np.max(np.abs(err)) < 0.1
    assert np.linalg.norm(err) < 0.05 * np.linalg.norm(s[missing])


def test_recordings_avoid_earlier_papers() -> None:
    recs = data.recordings()
    assert not {r.speaker for r in recs} & data.EXCLUDED
    roles = {r.role: set() for r in recs}
    for r in recs:
        roles[r.role].add(r.speaker)
    assert not roles["evaluation"] & roles["tuning"]
    assert {r.sex for r in recs if r.role == "evaluation"} == {"M", "F"}


def test_ar_fill_of_a_run_at_the_start_stays_small() -> None:
    # regression: a lost run at the very start of an utterance was filled with values of order 1e8 before the fix
    rec = next(r for r in data.recordings() if r.speaker == "3575")
    x = data.load(rec.path)[:4000]
    missing = np.zeros(4000, dtype=bool)
    missing[:489] = True
    filled = prior.ar_fill(np.where(missing, 0.0, x), missing, order=32, context=400)
    assert np.max(np.abs(filled[missing])) < 10 * np.max(np.abs(x[:600]))


def test_least_squares_baseline_is_consistent_and_keeps_the_concealment(instance) -> None:
    x, obs = instance
    a = prior.anchor(obs, prior.PriorSpec(order=16, context=200))
    ls = reference.smoothest(obs, a)
    assert model.violation(ls, obs) < 1e-8
    assert np.max(np.abs(ls[~obs.received] - a[~obs.received])) < 1e-8
    # it is the smoothest such point: another point of the same set (the one closest to the clean signal) is not smoother
    from scipy import sparse

    base = reference.constraints(obs)
    lost = np.flatnonzero(~obs.received)
    cons = reference.Constraints(sparse.vstack([base.eq_matrix, sparse.identity(x.size, format="csr")[lost]], format="csc"),
                                 np.concatenate([base.eq_rhs, a[lost]]), base.ineq_matrix, base.ineq_rhs)
    other = reference._clarabel_qp(sparse.identity(x.size, format="csc"), -x, cons)
    d2 = lambda v: np.diff(obs.filter.apply(v), 2)  # noqa: E731
    assert model.violation(other, obs) < 1e-8
    assert np.sum(d2(ls) ** 2) <= np.sum(d2(other) ** 2) + 1e-9


def test_pinned_recordings_follow_the_rule() -> None:
    # the rule needs the whole test-clean subset; a partial copy (cluster) skips this check
    candidates = ("2830", "4077", "3570", "3575", "5105", "3729")
    if not all((data.ROOT / data.SUBSET / s).is_dir() for s in candidates):
        pytest.skip("full LibriSpeech test-clean not available")
    derived = [(r.role, r.sex, r.speaker, r.utterance) for r in data.derive_recordings()]
    assert derived == list(data.PINNED)
    assert all(r.path.exists() for r in data.recordings())


def test_spade_frame_is_parseval() -> None:
    frame = spade.Frame(48, 96)
    x = np.random.default_rng(1).standard_normal(48)
    c = frame.analysis(x)
    assert frame.norm(c) == pytest.approx(np.linalg.norm(x))
    assert np.allclose(frame.synthesis(c), x)


def test_spade_hard_threshold_keeps_k_pairs() -> None:
    frame = spade.Frame(64, 128)
    x = np.cos(2 * np.pi * 5 * np.arange(64) / 64) + 0.1 * np.random.default_rng(2).standard_normal(64)
    z = spade.hard_threshold(frame.analysis(x), 3)
    assert np.count_nonzero(z) == 3
    assert np.isrealobj(frame.synthesis(z))


def test_spade_output_is_consistent_and_declips_a_tone() -> None:
    m, tau = 4000, 0.5
    t = np.arange(m)
    x = 0.9 * np.sin(2 * np.pi * 0.013 * t) + 0.3 * np.sin(2 * np.pi * 0.031 * t)
    y = np.clip(x, -tau, tau)
    high, low = x > tau, x < -tau
    reliable = ~(high | low)
    free = np.zeros(m, dtype=bool)
    free[2000:2040] = True  # free samples, as lost samples are treated
    reliable &= ~free
    high &= ~free
    low &= ~free
    out, report = spade.declip(y, reliable, high, low, tau, spade.SpadeSpec(window=400, hop=100))
    assert np.allclose(out[reliable], y[reliable])
    assert np.all(out[high] >= tau - 1e-9) and np.all(out[low] <= -tau + 1e-9)
    assert report.blocks > 0 and report.capped == 0
    clipped = high | low
    assert metrics.snr(out[clipped], x[clipped]) > metrics.snr(y[clipped], x[clipped]) + 10.0


def test_spade_prior_differs_from_ar_only_on_clipped_samples(instance) -> None:
    _, obs = instance
    spec = prior.PriorSpec(clipped="spade")
    est = prior.recorded_estimate(obs, spec)
    assert np.allclose(est[obs.unclipped], obs.y[obs.unclipped])
    assert np.all(est[~obs.received] == 0.0)
    assert np.all(est[obs.high] >= obs.tau - 1e-9) and np.all(est[obs.low] <= -obs.tau + 1e-9)
    a = prior.anchor(obs, spec)
    assert np.all(np.abs(a) <= 1.0)


def test_projection_never_lowers_the_snr_of_a_prior(instance) -> None:
    """For x in Omega and p = P_Omega(a): ||p - x||^2 <= ||a - x||^2 - ||a - p||^2."""
    x, obs = instance
    for kind in ("spline", "ar", "spade"):
        a = prior.anchor(obs, prior.PriorSpec(clipped=kind))
        p = reference.closest(obs, a)
        slack = np.sum((a - x) ** 2) - np.sum((a - p) ** 2) - np.sum((p - x) ** 2)
        assert slack >= -1e-8 * np.sum((a - x) ** 2)
        assert metrics.snr(p, x) >= metrics.snr(a, x) - 1e-9
