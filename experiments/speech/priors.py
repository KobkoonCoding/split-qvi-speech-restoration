"""Quality of Algorithm 1's limit for three prior estimates (spline, AR, A-SPADE declipping), against the observed
playback, P_Omega(0) and least-squares declipping.

For x_clean in Omega and p = P_Omega(a), ||p - x||^2 <= ||a - x||^2 - ||a - p||^2, so p is never further from the clean
signal than a. This script measures, for each instance and prior a:
- SNR and SI-SDR of a, of Algorithm 1's output after ITERATIONS iterations from a, and of the Clarabel solution;
- the distance of Algorithm 1's output to the Clarabel solution, relative to ||a - p||;
- the slack of the inequality above (for the Clarabel solution and for Algorithm 1's output), relative to ||a - x||^2.
The baselines (observed, P_Omega(0), LS declipping with the lost samples from the AR prior and from the A-SPADE prior)
are computed once per instance. Every signal also gets its SNR on the received and on the lost samples.

Usage: python priors.py tuning|evaluation   -> results/speech/priors_<role>.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import RESULTS, WORKERS, chosen, instances, load, problem, prior_spec, reference_point, reference_status
from sqvi import run
from sqvi.speech import chain, metrics, model, prior, reference, spade

ITERATIONS = 20000  # as in convergence.py
PRIORS = {"spline": "spline", "ar": "ar", "aspade": "spade"}


def _spec(kind: str) -> prior.PriorSpec:
    base = prior_spec()  # AR order and context chosen on the tuning recordings; used for the packet concealment
    return prior.PriorSpec(clipped=kind, order=base.order, context=base.context, tolerance=base.tolerance,
                           lost=base.lost)


def _scores(sig: np.ndarray, clean: np.ndarray, received: np.ndarray) -> dict:
    """SNR and SI-SDR (dB) on the whole signal, and SNR on the received and on the lost samples."""
    return {"snr": metrics.snr(sig, clean), "si_sdr": metrics.si_sdr(sig, clean),
            "snr_received": metrics.snr_on(sig, clean, received), "snr_lost": metrics.snr_on(sig, clean, ~received)}


def _slack(a: np.ndarray, p: np.ndarray, x: np.ndarray) -> float:
    """(||a - x||^2 - ||a - p||^2 - ||p - x||^2) / ||a - x||^2; nonnegative when p = P_Omega(a) and x in Omega."""
    total = float(np.sum((a - x) ** 2))
    return (total - float(np.sum((a - p) ** 2)) - float(np.sum((p - x) ** 2))) / total


def prior_rows(role: str, index: int, name: str) -> list[dict]:
    inst = instances(role)[index]
    started = time.perf_counter()
    loaded = load(inst, _spec(PRIORS[name]))
    report = None
    if name == "aspade":
        _, report = spade.declip(loaded.obs.y, loaded.obs.unclipped, loaded.obs.high, loaded.obs.low, loaded.obs.tau)
    prior_seconds = time.perf_counter() - started
    clean, a = loaded.clean, loaded.anchor
    p = reference_point(loaded)
    params, factor = chosen()
    x_alg, _, _ = run(problem(loaded, factor).blocks, a, params, ITERATIONS)
    gap = float(np.linalg.norm(a - p))
    common = {"instance": inst.name, "speaker": inst.recording.speaker, "sex": inst.recording.sex,
              "level": inst.level, "prior": name}
    extra = {"rel_dist_alg_clarabel": float(np.linalg.norm(x_alg - p)) / gap if gap > 0 else 0.0,
             "rel_gap": gap / float(np.linalg.norm(a - clean)),
             "slack_clarabel": _slack(a, p, clean), "slack_alg": _slack(a, x_alg, clean),
             "violation_alg": model.violation(x_alg, loaded.obs), "clarabel_status": reference_status(loaded),
             "prior_seconds": prior_seconds,
             "spade_blocks": report.blocks if report else "", "spade_iter_max": report.iterations_max if report else "",
             "spade_iter_mean": report.iterations_mean if report else "", "spade_capped": report.capped if report else ""}
    return [{**common, "signal": signal, **_scores(sig, clean, loaded.obs.received), **extra}
            for signal, sig in (("prior", a), ("alg1", x_alg), ("clarabel", p))]


def _least_squares(obs: chain.Observation, concealment: np.ndarray) -> np.ndarray:
    """LS declipping with the lost samples fixed to `concealment`; NaN if its constraint set is empty."""
    try:
        return reference.smoothest(obs, concealment)
    except RuntimeError:
        return np.full_like(concealment, np.nan)


def baseline_rows(role: str, index: int) -> list[dict]:
    """Observed, P_Omega(0), and LS declipping with the lost samples taken from the AR prior and from the A-SPADE
    prior (so that LS can use the same concealment as Algorithm 1 from either prior)."""
    inst = instances(role)[index]
    loaded = load(inst, _spec("ar"))
    with_spade = load(inst, _spec("spade"))
    common = {"instance": inst.name, "speaker": inst.recording.speaker, "sex": inst.recording.sex,
              "level": inst.level, "prior": ""}
    out = {"observed": chain.observed_playback(loaded.obs),
           "min_energy": reference.closest(loaded.obs, np.zeros_like(loaded.clean)),
           "least_squares": _least_squares(loaded.obs, loaded.anchor),
           "least_squares_spade": _least_squares(loaded.obs, with_spade.anchor)}
    return [{**common, "signal": key, **_scores(sig, loaded.clean, loaded.obs.received)} for key, sig in out.items()]


def _job(args: tuple) -> list[dict]:
    role, index, name = args
    return baseline_rows(role, index) if name is None else prior_rows(role, index, name)


def main(role: str) -> None:
    if role not in ("tuning", "evaluation"):
        raise SystemExit("usage: priors.py tuning|evaluation")
    jobs = [(role, i, name) for i in range(len(instances(role))) for name in [*PRIORS, None]]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = [row for part in pool.map(_job, jobs) for row in part]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = RESULTS / f"priors_{role}.csv"
    with open(path, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    settings = {"iterations": ITERATIONS, "spade": spade.SpadeSpec().__dict__, "priors": PRIORS}
    (RESULTS / f"priors_{role}.json").write_text(json.dumps(settings, indent=1), encoding="utf8")
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
