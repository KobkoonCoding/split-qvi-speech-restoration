"""Scripted assumption checks of both examples. Writes CSV files to results/examples/ and returns summaries.

Each check is numerical evidence for a statement proved in the numerical section of the paper:
  - a pair (x, y) with <F(x) - F(y), x - y> < 0 (F is not monotone);
  - pseudomonotonicity on random pairs (no violation; proved for h > 0 times a monotone map);
  - the difference quotient ||F(v + s e) - F(v)|| / s at a kink, growing like s^(-1/2) (not Lipschitz);
  - ||D_i|| >= 1 for some i and sigma_min(B_i) > 0;
  - Omega contains x_star and the reference limit p satisfies the original problem (2.2);
  - the constraints active at p;
  - Example 2: a sequence in C_0 converging weakly along which ||F_0|| drops to half its limit value.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import example1 as e1
from . import example2 as e2
from .common import KinkOperator
from .reference import (continuum_norm2, continuum_projection_coeffs, reference1, reference2,
                        reference2_continuum)

RESULTS = Path(__file__).resolve().parents[2] / "results" / "examples"
STEPS = tuple(10.0 ** -k for k in range(1, 11))


def write_csv(name: str, header: list[str], rows: list[list]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


# ------------------------------------------------------------------------------------- operator properties


def nonmonotone_pair(F, center: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """y = center, x = center + t d with d = direction / ||direction||; the t on a grid with the most negative
    normalized value <F(x) - F(y), x - y> / ||x - y||^2. Returns (x, y, <F(x) - F(y), x - y>)."""
    d = direction / np.linalg.norm(direction)
    fy = F(center)
    best_t, best_q = 0.0, np.inf
    for t in np.linspace(0.05, 10.0, 400):
        q = float((F(center + t * d) - fy) @ d) / t
        if q < best_q:
            best_t, best_q = t, q
    x = center + best_t * d
    return x, center.copy(), float((F(x) - fy) @ (x - center))


def pseudomonotone_violations(F, rng: np.random.Generator, dim: int, pairs: int, scale: float) -> tuple[int, int]:
    """Counts (tested, violated) pairs of the implication <F(x), y - x> >= 0 => <F(y), y - x> >= 0.
    When the premise fails for (x, y) it holds for (x, 2x - y), so every sampled pair gives a test."""
    tested = violated = 0
    for _ in range(pairs):
        x, y = scale * rng.normal(size=(2, dim))
        if F(x) @ (y - x) < 0:
            y = 2 * x - y
        tested += 1
        violated += int(F(y) @ (y - x) < -1e-14)
    return tested, violated


def lipschitz_quotients(F, v0: np.ndarray, e: np.ndarray) -> list[float]:
    f0 = F(v0)
    return [float(np.linalg.norm(F(v0 + s * e) - f0) / s) for s in STEPS]


# ------------------------------------------------------------------------------------------------ Example 1


@dataclass(frozen=True)
class Summary1:
    ex: e1.Example1
    p: np.ndarray
    norm_p: float
    active_rows: int
    total_rows: int
    bound_active_nonzero_F: int  # coordinates with v_i(p) on the boundary of C_i and F_i(v_i(p))_j != 0
    kink_at_solution: int  # coordinates with |v_i(p)_j - z_ij| = tau_ij (F_i not Lipschitz there)
    nonmonotone: tuple[float, ...]  # most negative <F_i(x) - F_i(y), x - y> per block
    pseudo_violations: int
    pseudo_tested: int
    quotient_growth: tuple[float, ...]  # quotient at s = 1e-10 divided by quotient at s = 1e-2, per block
    qvi_gap: float  # min over blocks of the original QVI gap at p (>= -tol means p solves (2.2))
    membership: float  # max violation of A_i p in Q_i(A_i p)
    dist_osqp: float
    dist_dual: float
    same_active_set: bool
    primal_violation: float
    sign_violation: float
    xstar_violation: float
    norms_D: tuple[float, ...]
    min_sv_B: tuple[float, ...]


def qvi_gap(o: e1.OutputData, q: np.ndarray) -> tuple[float, float]:
    """For the original data: membership violation of q in Q_i(q) = C_i + D_i q + b_i, and
    min_{w in Q_i(q)} <G_i(q), w - q> (w - q = z - (B_i q - b_i) with z in C_i, a box)."""
    v = o.B @ q - o.b
    member = float(max(np.max(o.lo - v), np.max(v - o.hi), 0.0))
    g = o.G(q)
    return member, float(np.sum(np.minimum(g * o.lo, g * o.hi)) - g @ v)


def check_example1(spec: e1.Spec = e1.Spec(), write: bool = True) -> Summary1:
    ex = e1.build(spec)
    ref = reference1(ex)
    p = ref.p
    rng = np.random.default_rng(12345)
    pair_rows, quot_rows, act_rows = [], [], []
    nonmono, growth = [], []
    tested = violated = 0
    bound_nonzero = kinks = 0
    member, gap = 0.0, np.inf
    for i, o in enumerate(ex.outputs):
        F: KinkOperator = o.F
        k = F.z.size
        x, y, val = nonmonotone_pair(F, F.c, kink(F.c - F.z, F.tau) if np.any(kink(F.c - F.z, F.tau)) else F.z - F.c)
        nonmono.append(val)
        pair_rows += [[i, j, x[j], y[j], val] for j in range(k)]
        t, v = pseudomonotone_violations(F, rng, k, 20000, 1.5)
        tested, violated = tested + t, violated + v
        # kink at the solution: a pinned coordinate (tau = 0), evaluated at v_i(p) with that coordinate = z
        vp = o.BA @ p - o.b
        j = int(np.flatnonzero(o.kind == e1.KINDS["pinned"])[0])
        v0 = vp.copy()
        v0[j] = F.z[j] + F.tau[j]
        q = lipschitz_quotients(F, v0, np.eye(k)[j])
        growth.append(q[-1] / q[1])
        quot_rows += [[i, j, s, qs] for s, qs in zip(STEPS, q)]
        Fp = F(vp)
        tol = 1e-9
        at_bound = (np.abs(vp - o.lo) <= tol) | (np.abs(vp - o.hi) <= tol)
        at_kink = np.abs(np.abs(vp - F.z) - F.tau) <= tol
        bound_nonzero += int(np.sum(at_bound & (np.abs(Fp) > 1e-8)))
        kinks += int(np.sum(at_kink))
        act_rows += [[i, jj, int(o.kind[jj]), vp[jj], o.lo[jj], o.hi[jj], F.z[jj], F.tau[jj], Fp[jj],
                      int(at_bound[jj]), int(at_kink[jj])] for jj in range(k)]
        m_i, g_i = qvi_gap(o, o.A @ p)
        member, gap = max(member, m_i), min(gap, g_i)
    cert = ref.certificate
    summary = Summary1(
        ex=ex, p=p, norm_p=float(np.linalg.norm(p)),
        active_rows=int(np.sum(cert.active_lower | cert.active_upper)), total_rows=cert.active_lower.size,
        bound_active_nonzero_F=bound_nonzero, kink_at_solution=kinks, nonmonotone=tuple(nonmono),
        pseudo_violations=violated, pseudo_tested=tested, quotient_growth=tuple(growth), qvi_gap=gap,
        membership=member, dist_osqp=ref.dist_osqp, dist_dual=ref.dist_dual, same_active_set=ref.same_active_set,
        primal_violation=cert.primal_violation, sign_violation=cert.sign_violation,
        xstar_violation=ex.polyhedron().violation(ex.x_star),
        norms_D=tuple(float(np.linalg.norm(o.D, 2)) for o in ex.outputs),
        min_sv_B=tuple(float(np.linalg.svd(o.B, compute_uv=False)[-1]) for o in ex.outputs),
    )
    if write:
        tag = f"n{spec.n}_s{spec.seed}"
        write_csv(f"ex1_{tag}_nonmonotone_pairs.csv", ["block", "coord", "x", "y", "inner_product"], pair_rows)
        write_csv(f"ex1_{tag}_lipschitz_quotient.csv", ["block", "coord", "s", "quotient"], quot_rows)
        write_csv(f"ex1_{tag}_active.csv", ["block", "coord", "kind", "v_p", "lo", "hi", "z", "tau", "F_v_p",
                                            "at_bound", "at_kink"], act_rows)
        write_csv(f"ex1_{tag}_assumptions.csv", ["item", "value"], summary_rows1(summary))
    return summary


def kink(t, tau):
    from .common import kink as _k
    return _k(t, tau)


def summary_rows1(s: Summary1) -> list[list]:
    rows = [["norm_p", s.norm_p], ["active_rows", s.active_rows], ["total_rows", s.total_rows],
            ["bound_active_nonzero_F", s.bound_active_nonzero_F], ["kink_at_solution", s.kink_at_solution],
            ["pseudo_tested", s.pseudo_tested], ["pseudo_violations", s.pseudo_violations],
            ["qvi_gap_min", s.qvi_gap], ["membership_violation", s.membership], ["dist_osqp", s.dist_osqp],
            ["dist_dual", s.dist_dual], ["same_active_set", int(s.same_active_set)],
            ["kkt_primal_violation", s.primal_violation], ["kkt_sign_violation", s.sign_violation],
            ["xstar_violation", s.xstar_violation], ["lipschitz_L", s.ex.lipschitz_constant()]]
    for i in range(len(s.norms_D)):
        rows += [[f"normD_{i}", s.norms_D[i]], [f"minsvB_{i}", s.min_sv_B[i]],
                 [f"nonmonotone_{i}", s.nonmonotone[i]], [f"quotient_growth_{i}", s.quotient_growth[i]]]
    return rows


# ------------------------------------------------------------------------------------------------ Example 2


@dataclass(frozen=True)
class Summary2:
    nu: np.ndarray  # continuum multipliers
    status: np.ndarray
    norm_p: float
    kkt_sign_violation: float
    kkt_feasibility: float
    nu_mesh_gap: float  # max |nu_h - nu| at the finest mesh
    dist_osqp: float  # finest mesh
    nonmonotone: float  # <F_0(x) - F_0(y), x - y> for the explicit pair (-1.9e-3 in L^2)
    pair: tuple[float, float]  # (||x - y||, unused)
    lipschitz_growth: float  # local Lipschitz constant on [s, 2s] at s = 1e-6 divided by that at s = 1e-2
    wlsc_ratio: float  # max_k ||F_0(v_k)|| / ||F_0(v)|| on the finest mesh (1/3 in L^2)
    weak_test_max: float  # max |<v_k - v, g>| over test functions g at the largest k
    sup_vk: float
    measure_C0_active: float
    pseudo_violations: int
    pseudo_tested: int
    xstar_violation: float
    F1_at_bound_nonzero: int


# The violating family of Example 2 (continuum, exact): z = zeta 1 and, for s > 0,
#   v_s = (zeta + s) 1 + t_s e,  e = sqrt2 cos(2 pi .),  R(v_s) / s = pi/2 + 2 pi m_s  (so 2 + sin = 3),
#   v_{s,k} = v_s + r_s psi_k,  psi_k = sqrt2 cos(k pi .) (k >= 3),  r_s^2 = pi s  (so 2 + sin -> 1).
SHIFT = e2.ZETA - e2.C0  # <z - c_0 1, 1>


def family(s: float) -> tuple[float, float]:
    """(t_s, r_s) of the violating family; t_s^2 <= 2 pi s and r_s^2 = pi s."""
    base = (s + SHIFT) ** 2  # ||(zeta + s - c_0) 1||^2
    m = max(0, int(np.ceil((base / s - np.pi / 2) / (2 * np.pi))))
    t2 = s * (np.pi / 2 + 2 * np.pi * m) - base
    return float(np.sqrt(t2)), float(np.sqrt(np.pi * s))


def family_rows() -> list[list]:
    """Exact L^2 values: ||v_s - z||, sup_k ||v_{s,k} - z||, a(v_s) and lim_k a(v_{s,k}), sup |v_{s,k}|."""
    rows = []
    for s in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        t, r = family(s)
        R = (s + SHIFT) ** 2 + t * t
        rows.append([s, t, r, float(np.hypot(s, t)), float(np.sqrt(s * s + t * t + r * r)),
                     2 + np.sin(R / s), 2 + np.sin((R + r * r) / s),
                     abs(e2.ZETA) + s + np.sqrt(2) * (t + r)])
    return rows


def cos_coeffs(mesh: e2.Mesh, freq: float) -> np.ndarray:
    """Coefficients of sqrt2 cos(freq pi t) (exact cell averages)."""
    e = mesh.edges
    avg = np.sqrt(2) * (np.sin(freq * np.pi * e[1:]) - np.sin(freq * np.pi * e[:-1])) / (freq * np.pi * mesh.h)
    return mesh.coeffs_from_averages(avg)


def wlsc_points(mesh: e2.Mesh, s: float, ks: tuple[int, ...]) -> tuple[np.ndarray, list[np.ndarray]]:
    t, r = family(s)
    phi = np.sqrt(mesh.h) * np.ones(mesh.M)
    v = (e2.ZETA + s) * phi + t * cos_coeffs(mesh, 2)
    return v, [v + r * cos_coeffs(mesh, k) for k in ks]


def constant_profile(F0, s: float) -> float:
    """phi(s, (s + zeta - c_0)^2): the value of F_0 at the constant function (zeta + s) 1, as a multiple of 1."""
    return float(F0((e2.ZETA + s) * F0.phi) @ F0.phi)


def local_lipschitz(F0, s: float) -> float:
    """Largest difference quotient of the profile on [s, 2s] (a lower bound of the local Lipschitz constant);
    about 50 samples per period of sin(R/s), at least 20001."""
    periods = (0.2 - s) ** 2 / (2 * s) / (2 * np.pi)
    grid = np.linspace(s, 2 * s, max(20001, int(50 * periods)))
    vals = np.array([constant_profile(F0, g) for g in grid])
    return float(np.max(np.abs(np.diff(vals)) / np.diff(grid)))


def nonmonotone_explicit(d: e2.Discrete) -> tuple[np.ndarray, np.ndarray, float]:
    """y = v_{0.1} (2 + sin = 3) and x = (zeta + 0.11) 1 + t' e with R(x) / 0.11 = 3 pi / 2 (2 + sin = 1).
    In L^2: <F_0(x) - F_0(y), x - y> = (0.11 - 0.3) * 0.01 = -1.9e-3."""
    mesh = d.mesh
    e = cos_coeffs(mesh, 2)
    y, _ = wlsc_points(mesh, 0.1, ())
    s2 = 0.11
    t2 = np.sqrt((s2 * 1.5 * np.pi - (s2 + SHIFT) ** 2) / float(e @ e))
    x = (e2.ZETA + s2) * d.F0.phi + t2 * e
    return x, y, float((d.F0(x) - d.F0(y)) @ (x - y))


def check_example2(M_fine: int = 8192, write: bool = True) -> Summary2:
    d = e2.discretize(M_fine)
    ref = reference2(d)
    cont = reference2_continuum(ref.kkt.active, ref.kkt.nu)
    mesh = d.mesh
    sq = np.sqrt(mesh.h)
    small = e2.discretize(64)
    x_pair, y_pair, nonmono = nonmonotone_explicit(d)
    lips = [[s, local_lipschitz(small.F0, s)] for s in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)]
    # norm not weakly lsc: v = v_{0.1}, v_k = v + r psi_k on the fine mesh
    ks = (3, 4, 8, 16, 32, 64, 128)
    v, vks = wlsc_points(mesh, 0.1, ks)
    tests = {"x_star": mesh.coeffs_from_averages(mesh.averages(e2.x_star)), "b_0": d.b0, "window_1": d.A1[0],
             "t": mesh.coeffs_from_averages(mesh.averages(lambda t: t))}
    wl_rows, ratios = [], []
    for k, vk in zip(ks, vks):
        ratio = float(np.linalg.norm(d.F0(vk)) / np.linalg.norm(d.F0(v)))
        ratios.append(ratio)
        wl_rows.append([k, float(np.max(np.abs(vk)) / sq), float(np.linalg.norm(d.F0(vk))),
                        float(np.linalg.norm(d.F0(v))), ratio, *[float(g @ (vk - v)) for g in tests.values()]])
    weak_max = max(abs(val) for val in wl_rows[-1][5:])
    rng = np.random.default_rng(7)
    tested, violated = pseudomonotone_violations(small.F0, rng, 64, 20000, 1.0)
    t2, v2 = pseudomonotone_violations(small.out.F, rng, 3, 20000, 1.5)
    tt = (np.arange(2_000_000) + 0.5) / 2_000_000
    xc = e2.continuum_x(cont.nu, e2.output_block())(tt)
    lo, hi = e2.continuum_bounds(tt)
    measure = float(np.mean((np.abs(xc - lo) < 1e-12) | (np.abs(xc - hi) < 1e-12)))
    out = d.out
    v1 = out.B @ (d.A1 @ ref.p) - out.b
    at_bound = (np.abs(np.abs(v1) - 1) < 1e-9) & (np.abs(out.F(v1)) > 1e-8)
    xs = mesh.coeffs_from_averages(mesh.averages(e2.x_star))
    vstar0 = d.beta * xs - d.b0
    summary = Summary2(
        nu=cont.nu, status=cont.active, norm_p=float(np.sqrt(continuum_norm2(cont.nu))),
        kkt_sign_violation=max(cont.sign_violation, ref.kkt.sign_violation),
        kkt_feasibility=max(cont.feasibility_violation, ref.kkt.feasibility_violation),
        nu_mesh_gap=float(np.max(np.abs(ref.kkt.nu - cont.nu))), dist_osqp=ref.dist_osqp,
        nonmonotone=nonmono, pair=(float(np.linalg.norm(x_pair - y_pair)), 0.0), lipschitz_growth=lips[-1][1] / lips[0][1],
        wlsc_ratio=max(ratios), weak_test_max=weak_max, sup_vk=max(r[1] for r in wl_rows),
        measure_C0_active=measure, pseudo_violations=violated + v2, pseudo_tested=tested + t2,
        xstar_violation=float(max(np.max(np.abs(vstar0)) / sq - e2.R0, 0.0)),
        F1_at_bound_nonzero=int(np.sum(at_bound)),
    )
    if write:
        write_csv("ex2_wlsc_sequence.csv", ["k", "sup_abs_vk", "norm_F0_vk", "norm_F0_v", "ratio",
                                            *[f"weak_{k}" for k in tests]], wl_rows)
        write_csv("ex2_rescaling_family.csv", ["s", "t_s", "r_s", "dist_v_z", "dist_vk_z_sup", "a_v", "a_vk_limit",
                                               "sup_abs_vk"], family_rows())
        write_csv("ex2_lipschitz_local.csv", ["s", "local_lipschitz_on_s_2s"], lips)
        write_csv("ex2_nonmonotone_pair.csv", ["coeff", "x", "y"], [[j, x_pair[j], y_pair[j]] for j in range(M_fine)])
        write_csv("ex2_assumptions.csv", ["item", "value"], summary_rows2(summary))
    return summary


def summary_rows2(s: Summary2) -> list[list]:
    rows = [["norm_p", s.norm_p], ["kkt_sign_violation", s.kkt_sign_violation],
            ["kkt_feasibility", s.kkt_feasibility], ["nu_mesh_gap", s.nu_mesh_gap], ["dist_osqp", s.dist_osqp],
            ["nonmonotone", s.nonmonotone], ["pair_distance", s.pair[0]],
            ["lipschitz_growth", s.lipschitz_growth], ["wlsc_ratio", s.wlsc_ratio],
            ["weak_test_max", s.weak_test_max], ["sup_vk", s.sup_vk], ["measure_C0_active", s.measure_C0_active],
            ["pseudo_tested", s.pseudo_tested], ["pseudo_violations", s.pseudo_violations],
            ["xstar_violation", s.xstar_violation], ["F1_at_bound_nonzero", s.F1_at_bound_nonzero],
            ["norm_D0", 3.0], ["min_abs_beta", 1.0]]
    rows += [[f"nu_{k}", s.nu[k]] for k in range(s.nu.size)]
    rows += [[f"status_{k}", int(s.status[k])] for k in range(s.status.size)]
    return rows


if __name__ == "__main__":
    s1 = check_example1()
    for row in summary_rows1(s1):
        print(*row)
    s2 = check_example2()
    for row in summary_rows2(s2):
        print(*row)
