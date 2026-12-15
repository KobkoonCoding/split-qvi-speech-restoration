"""Restoration quality on the evaluation instances: SNR and SI-SDR (dB) of
- the observed playback (inverse filter of the received recording, silence in the gaps),
- the prior estimate a,
- two classical consistent restorations: the minimum-energy point P_Omega(0), and least-squares declipping (least
  energy of the second difference of T x over Omega; Harvilla and Stern 2014) with the lost samples taken from a,
- the output of Algorithm 1 after EARLY iterations and the limit p = P_Omega(a).
Also the SNR on the lost packets only. Writes results/speech/quality.csv; caches the baseline signals.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import WORKERS, CACHE, RESULTS, chosen, instances, load, problem, reference_point
from sqvi import run
from sqvi.speech import chain, metrics, reference

EARLY = 100


def _least_squares(loaded) -> np.ndarray:
    """The LS declipping baseline; if its constraint set is empty (possible in principle: the samples after a gap
    follow from the concealed ones by T^{-1} and could leave [-1, 1]), the row is reported as NaN."""
    try:
        return reference.smoothest(loaded.obs, loaded.anchor)
    except RuntimeError:
        return np.full_like(loaded.clean, np.nan)


def signals(index: int) -> tuple[str, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    loaded = load(instances("evaluation")[index])
    params, factor = chosen()
    early, _, _ = run(problem(loaded, factor).blocks, loaded.anchor, params, EARLY)
    out = {
        "observed": chain.observed_playback(loaded.obs),
        "prior": loaded.anchor,
        "min_energy": reference.closest(loaded.obs, np.zeros_like(loaded.clean)),
        "least_squares": _least_squares(loaded),
        "alg1_early": early,
        "restored": reference_point(loaded),
    }
    np.savez(CACHE / f"signals_{loaded.instance.name}.npz", clean=loaded.clean, **out)
    return loaded.instance.name, out, loaded.clean, ~loaded.obs.received


def rows_for(index: int) -> list[dict]:
    name, out, clean, lost = signals(index)
    inst = instances("evaluation")[index]
    return [{"instance": name, "speaker": inst.recording.speaker, "sex": inst.recording.sex, "level": inst.level,
             "signal": key, "snr": metrics.snr(sig, clean), "si_sdr": metrics.si_sdr(sig, clean),
             "snr_lost": metrics.snr_on(sig, clean, lost)} for key, sig in out.items()]


def main() -> None:
    count = len(instances("evaluation"))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = [row for part in pool.map(rows_for, range(count)) for row in part]
    with open(RESULTS / "quality.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
