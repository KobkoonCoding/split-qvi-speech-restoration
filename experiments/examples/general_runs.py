"""Comparison on both general examples in the layout of the authors' earlier paper: every method (Algorithm 1 with
c = 1/phi and the four published methods at their papers' parameter values) runs until BUDGET operator evaluations;
we record the evaluations needed to reach relative errors 1e-1 and 1e-2 and the error on a common evaluation grid.

Problems: Example 1 with n in DIMS and five instances each; Example 2 on the meshes MESHES.
Writes results/examples/general_summary.csv and general_curves.csv.
Run: python -X utf8 -m experiments.examples.general_runs
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from sqvi import GOLDEN, Params, run
from sqvi.competitors import (AgwuParams, MannParams, ThuyToanParams, TsengParams, run_agwu, run_alakoya_mann,
                              run_alakoya_tseng, run_thuy_toan)

from . import example1 as e1
from . import example2 as e2
from .checks import write_csv
from .reference import reference1, reference2
from .runs import SEEDS, spec_for

BUDGET = 300_000
LEVELS = (1e-1, 1e-2)
DIMS = (100, 200)
MESHES = (512, 2048)
GRID = np.unique(np.round(np.logspace(1, np.log10(BUDGET), 60)).astype(int))
COMPETITORS = {
    "TT": (run_thuy_toan, ThuyToanParams),
    "AM1": (run_alakoya_mann, MannParams),
    "AM2": (run_alakoya_tseng, TsengParams),
    "ASU": (run_agwu, AgwuParams),
}
METHODS = ("Algorithm 1", *COMPETITORS)


def problem(kind: str, size: int, seed: int):
    if kind == "ex1":
        ex = e1.build(spec_for(size, seed))
        return ex.blocks(), reference1(ex).p
    d = e2.discretize(size)
    return d.blocks(), reference2(d).p


def job(args: tuple[str, int, int, str]) -> tuple[list, list[list]]:
    kind, size, seed, method = args
    blocks, p = problem(kind, size, seed)
    norm_p = float(np.linalg.norm(p))
    errors, calls = [], []

    def record(err: float, count: int) -> None:
        errors.append(err / norm_p)
        calls.append(count)

    x0 = np.zeros_like(p)
    if method == "Algorithm 1":
        iterations = BUDGET  # the callback stops the run at the evaluation budget

        def cb(n, xn, cnt):
            record(float(np.linalg.norm(xn - p)), cnt.operator_calls)
            if cnt.operator_calls >= BUDGET:
                raise StopIteration

        try:
            run(blocks, x0, Params(averaging=1.0 / GOLDEN), iterations, callback=cb)
        except StopIteration:
            pass
    else:
        fn, params = COMPETITORS[method]
        per_iteration = 2 * len(blocks)
        fn(blocks, x0, params(), BUDGET // per_iteration, callback=lambda k, x, cnt: record(
            float(np.linalg.norm(x - p)), cnt.operator_calls))
    err, cnt = np.asarray(errors), np.asarray(calls)
    reach = []
    for level in LEVELS:
        hit = np.nonzero(err <= level)[0]
        reach.append(int(cnt[hit[0]]) if hit.size else "")
    idx = np.searchsorted(cnt, GRID, side="right") - 1
    curve = [float(err[k]) if k >= 0 else float("nan") for k in idx]
    key = [kind, size, seed, method]
    return [*key, int(cnt[-1]), float(err[-1]), *reach], [[*key, int(g), e] for g, e in zip(GRID, curve)]


def main() -> None:
    jobs = [("ex1", n, s, m) for n in DIMS for s in SEEDS for m in METHODS]
    jobs += [("ex2", M, 0, m) for M in MESHES for m in METHODS]
    with Pool() as pool:
        out = pool.map(job, jobs)
    write_csv("general_summary.csv", ["example", "size", "seed", "method", "evaluations", "rel_err_final",
                                      *[f"evals_to_{lv:g}" for lv in LEVELS]], [row for row, _ in out])
    write_csv("general_curves.csv", ["example", "size", "seed", "method", "evaluations", "rel_error"],
              [r for _, rows in out for r in rows])


if __name__ == "__main__":
    main()
