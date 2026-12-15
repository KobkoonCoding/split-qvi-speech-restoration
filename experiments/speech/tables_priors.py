"""Table and macros of the prior study (priors.py): tab_speech_priors.tex (evaluation recordings) and
numbers_speech_priors.tex (evaluation, plus SpPrTune* macros from the tuning recordings). Called from tables.py when
results/speech/priors_evaluation.csv exists.

LS declipping is run with the lost samples taken from the AR prior and from the A-SPADE prior. Every comparison with
LS uses the stronger of the two in each problem, separately for SNR and for SI-SDR.
"""
from __future__ import annotations

import numpy as np

from common import instances

PRIOR_LABEL = {"spline": "spline", "ar": "AR", "aspade": "A-SPADE"}
PRIOR_MACRO = {"spline": "Spline", "ar": "Ar", "aspade": "Spade"}
LS_ROWS = ("least_squares", "least_squares_spade")
BASELINES = (("observed", "Observed"), ("min_energy", "$P_\\Omega(0)$"),
             ("least_squares", "LS declipping, AR concealment"),
             ("least_squares_spade", "LS declipping, A-SPADE concealment"))
LEVEL_NAME = {"moderate": "Moderate", "severe": "Severe"}


def _ordered(role: str = "evaluation") -> list:
    return sorted(instances(role), key=lambda inst: (inst.level != "moderate", inst.recording.speaker))


def _row(rows: list[dict], name: str, signal: str, prior: str = "") -> dict:
    return next(r for r in rows if r["instance"] == name and r["signal"] == signal and r["prior"] == prior)


def table_rows(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    """(label, one row per problem) for each line of the table, in order."""
    order = _ordered()
    lines = [(label, [_row(rows, inst.name, key) for inst in order]) for key, label in BASELINES]
    for prior, label in PRIOR_LABEL.items():
        lines.append((f"Prior $a$ ({label})", [_row(rows, inst.name, "prior", prior) for inst in order]))
        lines.append((f"Algorithm~1 from {label} $a$", [_row(rows, inst.name, "alg1", prior) for inst in order]))
    return lines


def priors_table(rows: list[dict], fmt, bold, speaker_label) -> str:
    order = _ordered()
    lines = table_rows(rows)
    best = [max(float(cells[j]["snr"]) for _, cells in lines) for j in range(len(order))]
    head = ["\\begin{tabular}{@{}l" + "c" * len(order) + "@{}}", "\\toprule",
            " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LEVEL_NAME[lv]}}}" for lv in ("moderate", "severe")) + "\\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "Signal & " + " & ".join(speaker_label(inst) for inst in order) + "\\\\", "\\midrule"]
    body = []
    for k, (label, cells) in enumerate(lines):
        if k == len(BASELINES) or (k > len(BASELINES) and (k - len(BASELINES)) % 2 == 0):
            body.append("\\addlinespace[2pt]")
        texts = []
        for j, r in enumerate(cells):
            snr, si = float(r["snr"]), float(r["si_sdr"])
            text = f"{fmt(snr)} ({fmt(si)})"
            texts.append(bold(text) if snr == best[j] else text)
        body.append(f"{label} & " + " & ".join(texts) + "\\\\")
    return "\n".join(head + body + ["\\bottomrule", "\\end{tabular}", ""])


def _values(rows: list[dict], order: list, signal: str, prior: str = "", field: str = "snr") -> np.ndarray:
    return np.array([float(_row(rows, inst.name, signal, prior)[field]) for inst in order])


def strongest_ls(rows: list[dict], order: list, field: str) -> np.ndarray:
    """Per problem, the larger value of `field` of the two LS declipping rows."""
    return np.max([_values(rows, order, key, field=field) for key in LS_ROWS], axis=0)


def _versus_ls(rows: list[dict], order: list, prefix: str, fmt, macro, count_phrase) -> list[str]:
    """Macros comparing each prior's Algorithm 1 output (and the A-SPADE prior alone) with the stronger LS."""
    total = len(order)
    ls, ls_si = strongest_ls(rows, order, "snr"), strongest_ls(rows, order, "si_sdr")
    lines = []
    for prior, short in PRIOR_MACRO.items():
        diff = _values(rows, order, "alg1", prior) - ls
        diff_si = _values(rows, order, "alg1", prior, "si_sdr") - ls_si
        lines += [macro(f"{prefix}{short}VsLsMin", fmt(diff.min())), macro(f"{prefix}{short}VsLsMax", fmt(diff.max())),
                  macro(f"{prefix}{short}VsLsSiMin", fmt(diff_si.min())),
                  macro(f"{prefix}{short}VsLsSiMax", fmt(diff_si.max())),
                  macro(f"{prefix}{short}BeatsLsText", count_phrase(int(np.sum(diff > 0)), total)),
                  macro(f"{prefix}{short}BeatsLsSiText", count_phrase(int(np.sum(diff_si > 0)), total)),
                  macro(f"{prefix}{short}BelowLsMin", fmt(-diff.max())),
                  macro(f"{prefix}{short}BelowLsMax", fmt(-diff.min()))]
    alone = _values(rows, order, "prior", "aspade") - ls
    alone_si = _values(rows, order, "prior", "aspade", "si_sdr") - ls_si
    lines += [macro(f"{prefix}SpadePriorVsLsMin", fmt(alone.min())), macro(f"{prefix}SpadePriorVsLsMax", fmt(alone.max())),
              macro(f"{prefix}SpadePriorVsLsSiMin", fmt(alone_si.min())),
              macro(f"{prefix}SpadePriorVsLsSiMax", fmt(alone_si.max()))]
    return lines


def priors_numbers(rows: list[dict], tuning: list[dict] | None, fmt, macro, count_phrase) -> str:
    order = _ordered()
    lines = []
    for prior, short in PRIOR_MACRO.items():
        gain = _values(rows, order, "alg1", prior) - _values(rows, order, "prior", prior)
        si_gain = _values(rows, order, "alg1", prior, "si_sdr") - _values(rows, order, "prior", prior, "si_sdr")
        lines += [macro(f"SpPr{short}GainMin", fmt(gain.min())), macro(f"SpPr{short}GainMax", fmt(gain.max())),
                  macro(f"SpPr{short}SiGainMin", fmt(si_gain.min())), macro(f"SpPr{short}SiGainMax", fmt(si_gain.max()))]
    lines += _versus_ls(rows, order, "SpPr", fmt, macro, count_phrase)
    if tuning is not None:
        lines += _versus_ls(tuning, _ordered("tuning"), "SpPrTune", fmt, macro, count_phrase)
    prior_rows = [r for r in rows if r["prior"] and r["signal"] == "prior"]
    slack = np.array([float(r["slack_clarabel"]) for r in prior_rows])
    slack_alg = np.array([float(r["slack_alg"]) for r in prior_rows])
    dist = np.array([float(r["rel_dist_alg_clarabel"]) for r in prior_rows])
    snr_diff = np.array([abs(float(_row(rows, r["instance"], "alg1", r["prior"])["snr"])
                             - float(_row(rows, r["instance"], "clarabel", r["prior"])["snr"])) for r in prior_rows])
    spade = [r for r in prior_rows if r["prior"] == "aspade"]
    lines += [macro("SpPrSlackMin", sci_text(slack.min())), macro("SpPrSlackAlgMin", sci_text(slack_alg.min())),
              macro("SpPrDistMax", sci_text(dist.max())), macro("SpPrSnrDiffMax", sci_text(snr_diff.max())),
              macro("SpPrRuns", str(len(prior_rows))),
              macro("SpPrSpadeIterMax", str(max(int(r["spade_iter_max"]) for r in spade))),
              macro("SpPrSpadeCapped", str(sum(int(r["spade_capped"]) for r in spade)))]
    return "\n".join(lines) + "\n"


def sci_text(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$" if int(exponent) != 0 else f"${mantissa}$"


SNR_ROWS = (("observed", "", "Observed"), ("min_energy", "", "$P_\\Omega(0)$"),
            ("prior", "ar", "Prior estimate $a$"), ("alg1", "ar", "Algorithm~1"))


def snr_table(rows: list[dict], fmt, bold, speaker_label) -> str:
    """SNR of the observed signal, P_Omega(0), the AR prior and Algorithm 1 from it (the layout of the authors'
    earlier papers): one column per problem, bold for the largest value of each column."""
    order = _ordered()
    lines = [(label, _values(rows, order, signal, prior)) for signal, prior, label in SNR_ROWS]
    best = np.max([vals for _, vals in lines], axis=0)
    head = ["\\begin{tabular}{@{}l" + "c" * len(order) + "@{}}", "\\toprule",
            " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LEVEL_NAME[lv]}}}" for lv in ("moderate", "severe")) + "\\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
            "Signal & " + " & ".join(speaker_label(inst) for inst in order) + "\\\\", "\\midrule"]
    body = [f"{label} & " + " & ".join(bold(fmt(v)) if v == best[j] else fmt(v) for j, v in enumerate(vals)) + "\\\\"
            for label, vals in lines]
    return "\n".join(head + body + ["\\bottomrule", "\\end{tabular}", ""])


def snr_numbers(rows: list[dict], fmt, macro) -> str:
    """Gains of Algorithm 1 from the AR prior over the observed signal and over the prior, in dB."""
    order = _ordered()
    alg = _values(rows, order, "alg1", "ar")
    over_obs = alg - _values(rows, order, "observed")
    over_prior = alg - _values(rows, order, "prior", "ar")
    min_energy = _values(rows, order, "min_energy")
    min_energy_over_obs = min_energy - _values(rows, order, "observed")
    over_min_energy = alg - min_energy
    return "\n".join([macro("SpSnrObsGainMin", fmt(over_obs.min())), macro("SpSnrObsGainMax", fmt(over_obs.max())),
                      macro("SpSnrPriorGainMin", fmt(over_prior.min())), macro("SpSnrPriorGainMax", fmt(over_prior.max())),
                      macro("SpSnrMinEnergyGainMin", fmt(min_energy_over_obs.min())),
                      macro("SpSnrMinEnergyGainMax", fmt(min_energy_over_obs.max())),
                      macro("SpSnrOverMinEnergyMin", fmt(over_min_energy.min())),
                      macro("SpSnrOverMinEnergyMax", fmt(over_min_energy.max()))]) + "\n"
