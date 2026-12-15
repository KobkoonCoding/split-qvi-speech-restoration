"""Anchor test on the tuning instances only (speakers 5105 and 3729, both levels).

Candidate: the least-squares declipping output with the same AR concealment of the lost packets, used as the anchor.
That output lies in Omega, so with it P_Omega(anchor) = anchor. It is adopted only if the median SNR and the median
SI-SDR over the four tuning instances both improve on p = P_Omega(a) with the current prior a. Writes
results/speech/anchor_test.csv and anchor_test.json. The reported speakers are never used here.
"""
from __future__ import annotations

import csv
import json

import numpy as np

from common import RESULTS, instances, load, reference_point
from sqvi.speech import metrics, model, reference


def main() -> None:
    rows = []
    for inst in instances("tuning"):
        loaded = load(inst)
        p = reference_point(loaded)
        ls = reference.smoothest(loaded.obs, loaded.anchor)
        rows.append({"instance": inst.name,
                     "snr_p": metrics.snr(p, loaded.clean), "si_sdr_p": metrics.si_sdr(p, loaded.clean),
                     "snr_ls_anchor": metrics.snr(ls, loaded.clean), "si_sdr_ls_anchor": metrics.si_sdr(ls, loaded.clean),
                     "ls_violation": model.violation(ls, loaded.obs)})
    with open(RESULTS / "anchor_test.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    med = {k: float(np.median([r[k] for r in rows])) for k in ("snr_p", "si_sdr_p", "snr_ls_anchor", "si_sdr_ls_anchor")}
    adopt = med["snr_ls_anchor"] > med["snr_p"] and med["si_sdr_ls_anchor"] > med["si_sdr_p"]
    (RESULTS / "anchor_test.json").write_text(json.dumps({**med, "adopt_ls_anchor": adopt,
                                                          "rule": "adopt only if both medians improve"}, indent=1),
                                              encoding="utf8")


if __name__ == "__main__":
    main()
