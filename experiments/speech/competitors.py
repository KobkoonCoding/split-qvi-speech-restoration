"""The four published methods of sqvi/competitors on the speech instances, at their papers' parameter values
(Table 1 of the paper); nothing is tuned.

All methods solve the same blocks in the shifted variable z = x - a and start from z = 0, that is from x = a. With the
shift, Thuy-Toan (limit P_Omega(x0)) and the other three methods (limit P_Omega(0) in their variable) all aim at
p = P_Omega(a), the limit of Algorithm 1. A run stops when ||x - p|| <= 1e-3 ||a - p|| or after CAP operator
evaluations, whichever comes first. Writes results/speech/competitor_summary.csv and caches the error curves.
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import WORKERS, CACHE, RESULTS, chosen, instances, load, problem, reference_point
from sqvi import Block
from sqvi.competitors import (AgwuParams, MannParams, ThuyToanParams, TsengParams, run_agwu, run_alakoya_mann,
                              run_alakoya_tseng, run_thuy_toan)

METHODS = {
    "thuy_toan": (run_thuy_toan, ThuyToanParams),
    "alakoya_mann": (run_alakoya_mann, MannParams),
    "alakoya_tseng": (run_alakoya_tseng, TsengParams),
    "agwu": (run_agwu, AgwuParams),
}
LEVELS_ERR = (1e-1, 1e-2, 1e-3)
TARGET = 1e-3
CAP = 50_000
CALLS_PER_ITERATION = 6  # 2 operator calls per block and 3 blocks


class _Done(Exception):
    pass


def shifted(blocks: list[Block], a: np.ndarray) -> list[Block]:
    def make(block: Block) -> Block:
        return Block(forward=lambda z: block.forward(z + a), adjoint=block.adjoint, project=block.project,
                     operator=block.operator)

    return [make(b) for b in blocks]


def one_run(index: int, method: str) -> dict:
    """One method on one instance; resumable: a finished job leaves its row next to its curve."""
    name = instances("evaluation")[index].name
    done = CACHE / f"row_{method}_{name}.json"
    if done.exists() and (CACHE / f"curve_{method}_{name}.npz").exists():
        return json.loads(done.read_text(encoding="utf8"))
    loaded = load(instances("evaluation")[index])
    p = reference_point(loaded)
    _, factor = chosen()
    blocks = shifted(problem(loaded, factor).blocks, loaded.anchor)
    base = float(np.linalg.norm(p - loaded.anchor))
    err, calls = [], []
    status = "cap"

    def watch(n, z, count):
        nonlocal status
        err.append(float(np.linalg.norm(z + loaded.anchor - p)) / base)
        calls.append(count.operator_calls)
        if err[-1] <= TARGET:
            status = "target"
            raise _Done
        if count.operator_calls >= CAP:
            raise _Done

    runner, params = METHODS[method]
    try:
        runner(blocks, np.zeros_like(loaded.anchor), params(), CAP // CALLS_PER_ITERATION + 10, callback=watch)
    except _Done:
        pass
    except (FloatingPointError, RuntimeError, ValueError) as exc:  # reported, not hidden
        status = f"error: {exc}"
    err_a, calls_a = np.array(err), np.array(calls)
    np.savez(CACHE / f"curve_{method}_{loaded.instance.name}.npz", err=err_a, calls=calls_a)
    row = {"instance": loaded.instance.name, "averaging": method, "calls_total": int(calls_a[-1]) if calls else 0,
           "err_final": float(err_a[-1]) if err else float("nan"), "status": status}
    for level in LEVELS_ERR:
        hit = np.flatnonzero(err_a <= level)
        row[f"calls_{level:g}"] = int(calls_a[hit[0]]) if hit.size else ""
    done.write_text(json.dumps(row), encoding="utf8")
    print(f"done {method} {name} {status} err={row['err_final']:.3g}", file=sys.stderr, flush=True)
    return row


def main() -> None:
    count = len(instances("evaluation"))
    for i in range(count):  # fill the reference cache before the workers read it
        reference_point(load(instances("evaluation")[i]))
    jobs = [(i, m) for i in range(count) for m in METHODS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(one_run, *zip(*jobs, strict=True)))
    with open(RESULTS / "competitor_summary.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
