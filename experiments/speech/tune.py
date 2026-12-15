"""Choices made on the tuning instances (speakers not used in the evaluation).

Stage 1, the prior estimate: clipped samples by spline or AR, AR order 16 or 32, lost samples interpolated in the
speech or in the recorded domain. Criterion: the largest median SNR of
p = P_Omega(a) (computed by Clarabel). Writes results/speech/tuning_prior.csv and tuning_prior.json.

Stage 2, Algorithm 1 (lam_bar, sigma, delta) and the Student t factor. Criterion: the median, over the four tuning instances, of the operator evaluations needed to reach
||x_n - p|| <= 1e-3 ||a - p||, within a budget of BUDGET evaluations (ties: the same at 1e-2). The averaging
coefficient stays c = 1/phi. Writes results/speech/tuning.csv and results/speech/tuning_choice.json.
"""
from __future__ import annotations

import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from common import (WORKERS, CHOICE_FILE, GOLDEN, PRIOR_FILE, PRIOR_VARIANTS, RESULTS, Params, instances, load, problem,
                    reference_point)
from sqvi.speech import metrics, reference
from sqvi import run

BUDGET = 10000
CRITERION = ("median over the tuning instances of the operator evaluations to reach ||x_n - p|| <= 1e-3 ||a - p|| "
             "(budget 10000; ties: the same at 1e-2, then grid order); c = 1/phi fixed")
LEVELS_ERR = (1e-2, 1e-3)
GRID = {
    "lam_bar": (0.5, 1.0, 2.0),
    "sigma": (0.3, 0.5, 0.7, 0.9),
    "delta": (0.5, 0.8),
    "scale_factor": (0.03, 0.1, 0.3),
}


class _Done(Exception):
    pass


@lru_cache(maxsize=None)
def _setup(index: int):
    inst = instances("tuning")[index]
    loaded = load(inst)
    return loaded, reference_point(loaded)


def calls_to_levels(index: int, values: dict) -> dict:
    loaded, p = _setup(index)
    params = Params(lam_bar=values["lam_bar"], sigma=values["sigma"], delta=values["delta"], averaging=1 / GOLDEN)
    prob = problem(loaded, values["scale_factor"])
    base = float(np.linalg.norm(p - loaded.anchor))
    reached: dict[float, int] = {}

    def watch(n, x, count):
        err = np.linalg.norm(x - p) / base
        for level in LEVELS_ERR:
            if level not in reached and err <= level:
                reached[level] = count.operator_calls
        if len(reached) == len(LEVELS_ERR) or count.operator_calls >= BUDGET:
            raise _Done

    try:
        run(prob.blocks, loaded.anchor, params, 10 * BUDGET, callback=watch)
    except _Done:
        pass
    row = {"instance": loaded.instance.name, **values}
    for level in LEVELS_ERR:
        row[f"calls_{level:g}"] = reached.get(level, "")
    return row


def prior_row(index: int, variant: int) -> dict:
    spec = PRIOR_VARIANTS[variant]
    loaded = load(instances("tuning")[index], spec)
    p = reference.closest(loaded.obs, loaded.anchor)
    return {"instance": loaded.instance.name, "clipped": spec.clipped, "order": spec.order, "lost": spec.lost,
            "snr_prior": metrics.snr(loaded.anchor, loaded.clean), "snr_p": metrics.snr(p, loaded.clean)}


def choose_prior() -> None:
    count = len(instances("tuning"))
    jobs = [(i, v) for v in range(len(PRIOR_VARIANTS)) for i in range(count)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(prior_row, *zip(*jobs, strict=True)))
    write_csv("tuning_prior.csv", rows)

    def median_snr(spec) -> float:
        return float(np.median([r["snr_p"] for r in rows
                                if (r["clipped"], r["order"], r["lost"]) == (spec.clipped, spec.order, spec.lost)]))

    best = max(PRIOR_VARIANTS, key=median_snr)
    PRIOR_FILE.write_text(json.dumps({"clipped": best.clipped, "order": best.order, "lost": best.lost,
                                      "median_snr_p": median_snr(best)}, indent=1), encoding="utf8")


def write_csv(name: str, rows: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    choose_prior()
    names = [dict(zip(GRID, combo, strict=True)) for combo in itertools.product(*GRID.values())]
    count = len(instances("tuning"))
    for i in range(count):  # fill the cache of reference points before the workers read it
        _setup(i)
    jobs = [(i, v) for v in names for i in range(count)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(calls_to_levels, *zip(*jobs, strict=True)))
    write_csv("tuning.csv", rows)

    def score(values: dict) -> tuple[float, float]:
        mine = [r for r in rows if all(r[k] == v for k, v in values.items())]
        med = [float(np.median([float(r[f"calls_{lv:g}"]) if r[f"calls_{lv:g}"] != "" else np.inf for r in mine]))
               for lv in reversed(LEVELS_ERR)]
        return med[0], med[1]

    best = min(names, key=score)
    s3, s2 = score(best)
    CHOICE_FILE.write_text(json.dumps({**best, "median_calls_1e-3": s3, "median_calls_1e-2": s2,
                                       "criterion": CRITERION}, indent=1),
                           encoding="utf8")


if __name__ == "__main__":
    main()
