"""Tests of the two numerical examples (role A): the assumptions (A1)-(A5) of Theorem 4.1, the reference limits,
and runs of Algorithm 1 in its general form."""
import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.examples import checks
from experiments.examples import example1 as e1
from experiments.examples import example2 as e2
from experiments.examples.common import KinkOperator, kink, run_recorded
from experiments.examples.reference import reference1, reference2, reference2_continuum
from sqvi import GOLDEN, Params

RESULTS = Path(__file__).resolve().parents[1] / "results" / "examples"


@pytest.fixture(scope="module")
def ex1():
    return e1.build()


@pytest.fixture(scope="module")
def ref1(ex1):
    return reference1(ex1)


@pytest.fixture(scope="module")
def disc2():
    return e2.discretize(1024)


@pytest.fixture(scope="module")
def ref2(disc2):
    return reference2(disc2)


# --------------------------------------------------------------------------------------- the kink operator


def test_kink_function_is_nondecreasing_and_holder() -> None:
    t = np.linspace(-3, 3, 20001)
    for tau in (0.0, 0.3):
        v = kink(t, np.full_like(t, tau))
        assert np.all(np.diff(v) >= 0)
        s, u = np.random.default_rng(0).uniform(-3, 3, size=(2, 5000))
        lhs = np.abs(kink(s, tau) - kink(u, tau))
        assert np.all(lhs <= np.sqrt(2 * np.abs(s - u)) + 1e-12)


def test_vi_solution_box_of_kink_operator() -> None:
    rng = np.random.default_rng(1)
    F = KinkOperator(z=np.array([0.2, 1.7, -0.4]), tau=np.array([0.0, 0.1, 0.5]), c=np.zeros(3), kappa=1.0)
    lo, hi = -np.ones(3), np.ones(3)
    alpha, beta = F.solution_box(lo, hi)
    assert np.allclose(alpha, [0.2, 1.0, -0.9]) and np.allclose(beta, [0.2, 1.0, 0.1])
    for _ in range(500):  # points of the box are VI solutions: v = P_C(v - F(v))
        v = rng.uniform(alpha, beta)
        assert np.allclose(np.clip(v - F(v), lo, hi), v, atol=1e-14)
    for _ in range(500):  # points of C outside the box are not
        v = rng.uniform(lo, hi)
        if np.any(v < alpha - 1e-3) or np.any(v > beta + 1e-3):
            assert np.linalg.norm(np.clip(v - F(v), lo, hi) - v) > 0


# ----------------------------------------------------------------------------------------------- Example 1


def test_example1_data_satisfy_a1_a4(ex1) -> None:
    assert len(ex1.outputs) == 3  # N = 2 output spaces
    norms = [np.linalg.norm(o.D, 2) for o in ex1.outputs]
    assert all(nrm > 0 for nrm in norms) and max(norms) >= 1.0  # moving sets, not contractions
    for o, s in zip(ex1.outputs, e1.SCALES):
        assert np.linalg.svd(o.B, compute_uv=False)[-1] >= abs(s - 1) - 1e-12  # B_i invertible
        assert np.all(o.lo < o.hi)
    for o in ex1.outputs[1:]:
        assert np.linalg.matrix_rank(o.A) == o.A.shape[0]


def test_example1_operators_pseudomonotone_not_monotone_not_lipschitz(ex1, ref1) -> None:
    rng = np.random.default_rng(2)
    for o in ex1.outputs:
        F = o.F
        tested, violated = checks.pseudomonotone_violations(F, rng, F.z.size, 3000, 1.5)
        assert tested == 3000 and violated == 0
        _, _, val = checks.nonmonotone_pair(F, F.c, kink(F.c - F.z, F.tau))
        assert val < 0
        j = int(np.flatnonzero(o.kind == e1.KINDS["pinned"])[0])
        v0 = o.BA @ ref1.p - o.b
        v0[j] = F.z[j]
        q = checks.lipschitz_quotients(F, v0, np.eye(F.z.size)[j])
        assert q[-1] > 1e3 * q[1]  # grows like s^(-1/2) from s = 1e-2 to 1e-10


def test_example1_reference_limit_is_certified(ex1, ref1) -> None:
    assert ex1.polyhedron().violation(ex1.x_star) < 1e-12  # (A5)
    cert = ref1.certificate
    assert cert.primal_violation < 1e-12 and cert.sign_violation == 0.0
    assert ref1.same_active_set and ref1.dist_osqp < 1e-10 and ref1.dist_dual < 1e-5
    assert np.linalg.norm(ref1.p) > 1.0  # 0 is not in Omega
    for o in ex1.outputs:  # p solves the original problem (2.2) with G_i(y) = F_i(B_i y - b_i)
        member, gap = checks.qvi_gap(o, o.A @ ref1.p)
        assert member < 1e-12 and gap > -1e-6


def test_example1_constraints_active_at_solution() -> None:
    s = checks.check_example1(write=False)
    assert s.bound_active_nonzero_F == sum(e1.Spec().active)
    assert s.kink_at_solution >= sum(e1.Spec().pinned)
    assert s.active_rows >= 10


@pytest.mark.parametrize("averaging", [1.0 / GOLDEN, 0.0])
def test_algorithm1_on_example1(ex1, ref1, averaging) -> None:
    p = ref1.p
    r = run_recorded(ex1.blocks(), np.zeros(ex1.spec.n), p, Params(averaging=averaging), 3000,
                     ex1.lipschitz_constant())
    assert r.bound_holds
    assert r.error[-1] < 0.1 * r.error[9] and r.error[-1] / np.linalg.norm(p) < 2e-2
    assert np.all(np.linalg.norm(r.x_final) <= np.linalg.norm(p) + 1e-9)


# ----------------------------------------------------------------------------------------------- Example 2


def test_example2_operator_f0(disc2) -> None:
    F0 = disc2.F0
    x, y, val = checks.nonmonotone_explicit(disc2)
    assert val == pytest.approx(-1.9e-3, abs=1e-6)  # not monotone
    small = e2.discretize(64).F0
    assert checks.local_lipschitz(small, 1e-5) > 500 * checks.local_lipschitz(small, 1e-2)  # not Lipschitz
    tested, violated = checks.pseudomonotone_violations(F0, np.random.default_rng(3), disc2.mesh.M, 2000, 0.1)
    assert tested == 2000 and violated == 0
    u = np.random.default_rng(5).normal(size=disc2.mesh.M) * 0.05
    for s in (0.3, 1e-3, -1e-3, -0.3):  # the sign of F_0 is the sign of <v, 1> - zeta; |F_0| in [|s|, 3|s|]
        v = u + (e2.ZETA + s - F0.phi @ u) * F0.phi
        val = float(F0(v) @ F0.phi)
        assert np.sign(val) == np.sign(s) and abs(s) - 1e-15 <= abs(val) <= 3 * abs(s) + 1e-15


def test_example2_norm_not_weakly_lsc_along_sequence_in_c0() -> None:
    d = e2.discretize(8192)
    mesh = d.mesh
    v, vks = checks.wlsc_points(mesh, 0.1, (3, 16, 128))
    g = mesh.coeffs_from_averages(mesh.averages(e2.x_star))
    for vk in vks:
        assert np.max(np.abs(vk)) <= d.radius  # v_k in C_0
        assert np.linalg.norm(d.F0(vk)) / np.linalg.norm(d.F0(v)) == pytest.approx(1 / 3, abs=1e-6)
    weak = [abs(g @ (vk - v)) for vk in vks]
    assert weak[2] < weak[0] and weak[2] < 1e-3  # v_k -> v weakly


def test_example2_violating_pairs_converge_to_the_slice() -> None:
    rows = checks.family_rows()
    for s, t, r, dv, dvk, a_v, a_vk, sup in rows:
        assert t * t <= 2 * np.pi * s + 1e-15 and a_v == pytest.approx(3.0) and a_vk == pytest.approx(1.0)
        assert sup < e2.R0  # inside C_0
    assert rows[-1][4] < 3e-3  # ||v_{s,k} - zeta 1|| -> 0 as s -> 0


def test_example2_vi_set_of_block0_is_the_slice(disc2) -> None:
    rng = np.random.default_rng(4)
    rad, F0 = disc2.radius, disc2.F0
    for _ in range(50):
        v = rng.uniform(-rad, rad, disc2.mesh.M) * 0.5
        v_slice = v + (e2.ZETA - F0.phi @ v) * F0.phi  # <v, 1> = zeta, still in C_0
        assert np.allclose(np.clip(v_slice - F0(v_slice), -rad, rad), v_slice, atol=1e-8)  # sqrt of roundoff
        v_off = v_slice + 0.05 * F0.phi
        assert np.linalg.norm(np.clip(v_off - F0(v_off), -rad, rad) - v_off) > 1e-3


def test_example2_reference_two_ways(disc2, ref2) -> None:
    assert ref2.dist_osqp < 1e-8
    assert ref2.kkt.sign_violation == 0.0 and ref2.kkt.feasibility_violation < 1e-12
    cont = reference2_continuum(ref2.kkt.active, ref2.kkt.nu)
    assert cont.sign_violation == 0.0 and cont.feasibility_violation < 1e-10
    assert np.max(np.abs(cont.nu - ref2.kkt.nu)) < 1e-6
    xs = disc2.mesh.coeffs_from_averages(disc2.mesh.averages(e2.x_star))
    assert np.max(np.abs(disc2.beta * xs - disc2.b0)) <= disc2.radius  # x_star satisfies the C_0 constraint


def test_algorithm1_on_example2_is_mesh_independent() -> None:
    errors = []
    for M in (128, 1024):
        d = e2.discretize(M)
        p = reference2(d).p
        r = run_recorded(d.blocks(), np.zeros(M), p, Params(), 1500, d.lipschitz_constant())
        assert r.bound_holds
        errors.append(r.error[-1] / np.linalg.norm(p))
    assert max(errors) < 2e-2 and max(errors) / min(errors) < 3.0


# ------------------------------------------------------------------------------------------ stored results


def _rows(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("name", ["ex1_runs.csv", "ex2_runs.csv"])
def test_stored_runs_satisfy_the_rate_bound(name: str) -> None:
    rows = _rows(name)
    assert rows and all(r["bound_holds"] == "1" for r in rows)
