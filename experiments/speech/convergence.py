"""Algorithm 1 on the evaluation instances with c = 1/phi and with c = 0, and the reference solution checked three ways.

For each instance: p by Clarabel (interior point), by OSQP (operator splitting with polishing) and as the last iterate
of a long run of Algorithm 1 (c = 1/phi). Every run records ||x_n - p|| / ||a - p||, the residual R_n of the paper and
the operator evaluations, and checks the rate bound of Theorem 4.2 (with ||p|| replaced by ||p - a||) at every n.

Writes results/speech/convergence_curves.csv, convergence_summary.csv, reference_check.csv and caches the last iterate.
"""
from __future__ import annotations

import csv
import dataclasses
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import (WORKERS, CACHE, GOLDEN, RESULTS, chosen, instances, load, problem, rate_bound, reference_point,
                    reference_status)
from sqvi import run
from sqvi.speech import model, reference

ITERATIONS = 20000
AVERAGING = {"golden": 1 / GOLDEN, "none": 0.0}
LEVELS_ERR = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)


def checkpoints(n: int) -> np.ndarray:
    return np.unique(np.concatenate([np.arange(1, 101), np.round(np.logspace(2, np.log10(n), 200)).astype(int)]))


def one_run(index: int, mode: str) -> dict:
    loaded = load(instances("evaluation")[index])
    p = reference_point(loaded)
    params, factor = chosen()
    params = dataclasses.replace(params, averaging=AVERAGING[mode])
    base = float(np.linalg.norm(p - loaded.anchor))
    err, calls = np.full(ITERATIONS, np.nan), np.full(ITERATIONS, -1, dtype=np.int64)

    def watch(n, x, count):
        err[n] = np.linalg.norm(x - p) / base
        calls[n] = count.operator_calls

    x, record, _ = run(problem(loaded, factor).blocks, loaded.anchor, params, ITERATIONS, callback=watch)
    residual = np.array(record.residual)
    best = np.minimum.accumulate(residual)
    m = np.arange(1, ITERATIONS + 1)
    bound = rate_bound(params, model.norm_constant(loaded.obs), base, m)
    np.save(CACHE / f"x_{mode}_{loaded.instance.name}.npy", x)
    np.savez(CACHE / f"curve_{mode}_{loaded.instance.name}.npz", err=err, calls=calls, residual=residual, bound=bound)
    summary = {"instance": loaded.instance.name, "averaging": mode, "c": params.averaging, "iterations": ITERATIONS,
               "calls_total": int(calls[-1]), "err_final": float(err[-1]),
               "bound_holds": bool(np.all(best <= bound)), "max_best_over_bound": float(np.max(best / bound))}
    for level in LEVELS_ERR:
        hit = np.flatnonzero(err <= level)
        summary[f"iters_{level:g}"] = int(hit[0] + 1) if hit.size else ""
        summary[f"calls_{level:g}"] = int(calls[hit[0]]) if hit.size else ""
    curve = [{"instance": loaded.instance.name, "averaging": mode, "n": int(k), "calls": int(calls[k - 1]),
              "err": float(err[k - 1]), "residual": float(residual[k - 1]), "best_residual": float(best[k - 1]),
              "bound": float(bound[k - 1])} for k in checkpoints(ITERATIONS)]
    return {"summary": summary, "curve": curve}


def reference_row(index: int) -> dict:
    loaded = load(instances("evaluation")[index])
    p = reference_point(loaded)
    p_osqp, osqp_status = reference.closest_osqp_with_status(loaded.obs, loaded.anchor)
    p_alg = np.load(CACHE / f"x_golden_{loaded.instance.name}.npy")
    base = float(np.linalg.norm(p - loaded.anchor))
    return {"instance": loaded.instance.name, "m": loaded.clean.size, "dist_anchor_p": base,
            "rel_dist_anchor_p": base / float(np.linalg.norm(p)),
            "osqp_vs_clarabel": float(np.linalg.norm(p_osqp - p)) / base,
            "alg1_vs_clarabel": float(np.linalg.norm(p_alg - p)) / base,
            "alg1_vs_osqp": float(np.linalg.norm(p_alg - p_osqp)) / base,
            "violation_clarabel": model.violation(p, loaded.obs), "violation_osqp": model.violation(p_osqp, loaded.obs),
            "violation_alg1": model.violation(p_alg, loaded.obs),
            "clean_in_omega": model.violation(loaded.clean, loaded.obs) == 0.0,
            "clarabel_status": reference_status(loaded), "osqp_status": osqp_status}


def write(path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def refresh_references() -> None:
    """Without new runs of Algorithm 1: keep the rows of the current evaluation instances in the summary and curve
    files, and recompute reference_check.csv (Clarabel, OSQP and the cached last iterate)."""
    names = {inst.name for inst in instances("evaluation")}
    for name in ("convergence_summary.csv", "convergence_curves.csv"):
        with open(RESULTS / name, encoding="utf8") as f:
            rows = [r for r in csv.DictReader(f) if r["instance"] in names]
        write(RESULTS / name, rows)
    count = len(instances("evaluation"))
    for i in range(count):
        reference_point(load(instances("evaluation")[i]))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        write(RESULTS / "reference_check.csv", list(pool.map(reference_row, range(count))))


def main() -> None:
    count = len(instances("evaluation"))
    for i in range(count):  # cache the Clarabel solutions before the workers start
        reference_point(load(instances("evaluation")[i]))
    jobs = [(i, mode) for i in range(count) for mode in AVERAGING]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        out = list(pool.map(one_run, *zip(*jobs, strict=True)))
        refs = list(pool.map(reference_row, range(count)))
    write(RESULTS / "convergence_summary.csv", [o["summary"] for o in out])
    write(RESULTS / "convergence_curves.csv", [row for o in out for row in o["curve"]])
    write(RESULTS / "reference_check.csv", refs)


if __name__ == "__main__":
    import sys

    refresh_references() if "--references-only" in sys.argv else main()
