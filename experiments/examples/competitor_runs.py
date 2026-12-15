"""Example 1 with the published methods of sqvi/competitors at their papers' parameter values (defaults of the
parameter classes; sources in Table 1 of the paper). Writes results/examples/ex1_competitors.csv and traces.
Run after runs.py: python -X utf8 -m experiments.examples.competitor_runs"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from sqvi.competitors import (AgwuParams, MannParams, ThuyToanParams, TsengParams, run_agwu, run_alakoya_mann,
                              run_alakoya_tseng, run_thuy_toan)

from . import example1 as e1
from .checks import write_csv
from .reference import reference1
from .runs import BUDGETS, DIMS, SEEDS, TRACE_POINTS, spec_for

METHODS = {
    "thuy_toan": (run_thuy_toan, ThuyToanParams),
    "alakoya_mann": (run_alakoya_mann, MannParams),
    "alakoya_tseng": (run_alakoya_tseng, TsengParams),
    "agwu": (run_agwu, AgwuParams),
}
EVALUATIONS = BUDGETS[-1]  # every method runs until this many operator evaluations


def job(args: tuple[int, int, str]) -> list:
    n, seed, name = args
    ex = e1.build(spec_for(n, seed))
    p = reference1(ex).p
    norm_p = float(np.linalg.norm(p))
    errors, calls = [], []

    def record(k: int, x: np.ndarray, count) -> None:
        errors.append(float(np.linalg.norm(x - p)) / norm_p)
        calls.append(count.operator_calls)

    per_iteration = 2 * len(ex.outputs)  # two evaluations per block and iteration (Table 1 of the paper)
    fn, params = METHODS[name]
    fn(ex.blocks(), np.zeros(n), params(), EVALUATIONS // per_iteration, callback=record)
    err, cnt = np.asarray(errors), np.asarray(calls)
    if cnt[-1] < EVALUATIONS:
        raise RuntimeError(f"{name}: only {cnt[-1]} evaluations, budget {EVALUATIONS}")
    at = [float(err[int(np.searchsorted(cnt, b, side="right")) - 1]) for b in BUDGETS]
    if n == DIMS[0] and seed == SEEDS[0]:
        idx = np.unique(np.round(np.logspace(0, np.log10(err.size), TRACE_POINTS)).astype(int)) - 1
        write_csv(f"ex1_trace_n{n}_s{seed}_{name}.csv", ["iteration", "evaluations", "rel_error"],
                  [[k + 1, int(cnt[k]), err[k]] for k in idx])
    return [n, seed, name, cnt[-1] / err.size, *at]


HEADER = ["n", "seed", "method", "evals_per_iter", *[f"rel_err_at_{b}" for b in BUDGETS]]


def main() -> None:
    jobs = [(n, s, m) for n in DIMS for s in SEEDS for m in METHODS]
    with Pool(14) as pool:
        rows = pool.map(job, jobs)
    write_csv("ex1_competitors.csv", HEADER, rows)


if __name__ == "__main__":
    main()
