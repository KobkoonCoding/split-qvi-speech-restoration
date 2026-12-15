"""Wall-clock time on one core: 100 iterations of Algorithm 1 (c = 1/phi, the tuned parameters) against one solve of
P_Omega(a) by Clarabel and by OSQP, for every evaluation instance. Each time is the median of REPEATS = 3 runs.
Writes results/speech/timing.csv. Run with one thread per process (OMP_NUM_THREADS=1 and the like).
"""
from __future__ import annotations

import csv
import platform
import time

import numpy as np

from common import RESULTS, chosen, instances, load, problem
from sqvi import run
from sqvi.speech import reference

ITERATIONS = 100
REPEATS = 3


def median_time(task) -> float:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        task()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main() -> None:
    params, factor = chosen()
    rows = []
    for inst in instances("evaluation"):
        loaded = load(inst)
        blocks = problem(loaded, factor).blocks
        rows.append({
            "instance": inst.name, "m": loaded.clean.size, "machine": platform.node(),
            "alg1_100_s": median_time(lambda: run(blocks, loaded.anchor, params, ITERATIONS)),
            "clarabel_s": median_time(lambda: reference.closest(loaded.obs, loaded.anchor)),
            "osqp_s": median_time(lambda: reference.closest_osqp(loaded.obs, loaded.anchor)),
        })
    with open(RESULTS / "timing.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
