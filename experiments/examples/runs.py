"""Runs of Algorithm 1 (sqvi.run) on both examples, with c = 1/phi and c = 0. Writes CSV files to
results/examples/. Run: python -X utf8 -m experiments.examples.runs"""
from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

from sqvi import GOLDEN, Params

from . import example1 as e1
from . import example2 as e2
from .checks import write_csv
from .common import RunResult, run_recorded
from .reference import continuum_norm2, continuum_projection_coeffs, reference1, reference2, reference2_continuum

ITERATIONS = 20000
AVERAGING = {"phi": 1.0 / GOLDEN, "zero": 0.0}
BUDGETS = (10_000, 100_000, 300_000)  # operator evaluations
DIMS = (40, 100, 200)
SEEDS = (1, 2, 3, 4, 5)
MESHES = (128, 512, 2048, 8192)
TRACE_POINTS = 200


def spec_for(n: int, seed: int) -> e1.Spec:
    m = (n // 2, round(0.3 * n))
    counts = (round(0.1 * n), round(0.15 * m[0]), round(0.15 * m[1]))
    return e1.Spec(n=n, m=m, pinned=counts, active=counts, seed=seed)


def error_at_budget(r: RunResult, budget: int) -> float:
    """||x_{n+1} - p|| for the last iteration whose total evaluation count is within the budget."""
    k = int(np.searchsorted(r.calls, budget, side="right")) - 1
    return float(r.error[k]) if k >= 0 else float("nan")


def trace_rows(r: RunResult, scale: float) -> list[list]:
    idx = np.unique(np.round(np.logspace(0, np.log10(r.error.size), TRACE_POINTS)).astype(int)) - 1
    return [[k + 1, int(r.calls[k]), r.error[k] / scale, r.residual[k], r.best_residual[k], r.bound[k]]
            for k in idx]


TRACE_HEADER = ["iteration", "evaluations", "rel_error", "residual", "best_residual", "bound"]


# ---------------------------------------------------------------------------------------------- Example 1


def job1(args: tuple[int, int, str]) -> list:
    n, seed, key = args
    ex = e1.build(spec_for(n, seed))
    ref = reference1(ex)
    p, norm_p = ref.p, float(np.linalg.norm(ref.p))
    r = run_recorded(ex.blocks(), np.zeros(n), p, Params(averaging=AVERAGING[key]), ITERATIONS,
                     ex.lipschitz_constant())
    if n == DIMS[0] and seed == SEEDS[0]:
        write_csv(f"ex1_trace_n{n}_s{seed}_{key}.csv", TRACE_HEADER, trace_rows(r, norm_p))
    act = int(np.sum(ref.certificate.active_lower | ref.certificate.active_upper))
    return [n, seed, key, norm_p, act, ref.certificate.active_lower.size,
            r.calls[-1] / ITERATIONS, *[error_at_budget(r, b) / norm_p for b in BUDGETS],
            float(r.error[-1] / norm_p), float(r.residual.min()), r.bound_ratio, int(r.bound_holds)]


HEADER1 = ["n", "seed", "c", "norm_p", "active_rows", "rows", "evals_per_iter",
           *[f"rel_err_at_{b}" for b in BUDGETS], "rel_err_final", "min_residual", "max_bound_ratio",
           "bound_holds"]


# ---------------------------------------------------------------------------------------------- Example 2


@dataclass(frozen=True)
class Continuum:
    nu: np.ndarray
    status: np.ndarray
    norm2: float


def continuum_reference() -> Continuum:
    ref = reference2(e2.discretize(MESHES[-1]))
    cont = reference2_continuum(ref.kkt.active, ref.kkt.nu)
    return Continuum(cont.nu, cont.active, continuum_norm2(cont.nu))


def job2(args: tuple[int, str, Continuum]) -> list:
    M, key, cont = args
    d = e2.discretize(M)
    ref = reference2(d)
    ph, norm_ph = ref.p, float(np.linalg.norm(ref.p))
    php = continuum_projection_coeffs(cont.nu, d.mesh)  # P_h p
    tail2 = max(cont.norm2 - float(php @ php), 0.0)  # ||p - P_h p||^2
    r = run_recorded(d.blocks(), np.zeros(M), ph, Params(averaging=AVERAGING[key]), ITERATIONS,
                     d.lipschitz_constant())
    write_csv(f"ex2_trace_M{M}_{key}.csv", TRACE_HEADER, trace_rows(r, norm_ph))
    err_cont = float(np.sqrt(np.sum((r.x_final - php) ** 2) + tail2))  # ||x_N - p||_{L^2}
    ph_vs_p = float(np.sqrt(np.sum((ph - php) ** 2) + tail2))  # ||p_h - p||_{L^2}
    return [M, key, norm_ph, ph_vs_p, float(np.max(np.abs(ref.kkt.nu - cont.nu))), r.calls[-1] / ITERATIONS,
            *[error_at_budget(r, b) / norm_ph for b in BUDGETS], float(r.error[-1] / norm_ph), err_cont,
            float(r.residual.min()), r.bound_ratio, int(r.bound_holds)]


HEADER2 = ["M", "c", "norm_p_h", "dist_p_h_p", "nu_gap", "evals_per_iter", *[f"rel_err_at_{b}" for b in BUDGETS],
           "rel_err_final", "err_to_continuum", "min_residual", "max_bound_ratio", "bound_holds"]


def solution_profile(cont: Continuum, points: int = 1001) -> None:
    t = np.linspace(0, 1, points)
    x = e2.continuum_x(cont.nu, e2.output_block())(t)
    lo, hi = e2.continuum_bounds(t)
    write_csv("ex2_solution_profile.csv", ["t", "p", "lower", "upper"],
              [[a, b, c, d] for a, b, c, d in zip(t, x, lo, hi)])


def main() -> None:
    cont = continuum_reference()
    solution_profile(cont)
    jobs1 = [(n, s, k) for n in DIMS for s in SEEDS for k in AVERAGING]
    jobs2 = [(M, k, cont) for M in MESHES for k in AVERAGING]
    with Pool(min(14, len(jobs1))) as pool:
        rows1 = pool.map(job1, jobs1)
        rows2 = pool.map(job2, jobs2)
    write_csv("ex1_runs.csv", HEADER1, rows1)
    write_csv("ex2_runs.csv", HEADER2, rows2)
    write_csv("ex2_continuum.csv", ["item", "value"],
              [[f"nu_{k}", v] for k, v in enumerate(cont.nu)] + [["norm_p", np.sqrt(cont.norm2)]]
              + [[f"status_{k}", int(s)] for k, s in enumerate(cont.status)])


if __name__ == "__main__":
    main()
