"""LaTeX tables and number macros of the speech section, written from the CSV files in results/speech only.

Outputs (all in results/speech): tab_speech_setup.tex, tab_speech_quality.tex, tab_speech_cost.tex,
tab_speech_reference.tex, numbers_speech.tex (\\newcommand macros used in the paper).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from common import CACHE, CHOICE_FILE, LEVELS, RESULTS, data, instances, load
import tables_priors

SIGNALS = (("observed", "Observed"), ("prior", "Prior $a$"), ("min_energy", "$P_\\Omega(0)$"),
           ("least_squares", "LS declip."), ("restored", "Restored $p$"))
LEVEL_NAME = {"moderate": "Moderate", "severe": "Severe"}


def read(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def fmt(value: float, digits: int = 2) -> str:
    text = f"{abs(value):.{digits}f}"
    negative = value < 0 and float(text) != 0.0  # no "-0.00"
    return f"$-{text}$" if negative else f"${text}$"


def bold(text: str) -> str:
    """Bold for cells whose numbers are typeset in math mode."""
    return "{\\boldmath " + text + "}"


def thousands(value: int) -> str:
    text = f"{value:,}".replace(",", "\\,")
    return f"${text}$"


def sci(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    if int(exponent) == 0:
        return f"${mantissa}$"
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def speaker_label(inst) -> str:
    return f"{'male' if inst.recording.sex == 'M' else 'female'} {inst.recording.speaker}"


def write_manifest() -> None:
    """recordings.csv: every recording used (evaluation and tuning) with the SHA-1 of its FLAC file."""
    rows = []
    for rec in data.recordings():
        rows.append({"role": rec.role, "sex": rec.sex, "speaker": rec.speaker, "utterance": rec.utterance,
                     "sha1": hashlib.sha1(rec.path.read_bytes()).hexdigest()})
    with open(RESULTS / "recordings.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup_table() -> tuple[str, dict]:
    lines, stats = [], {"m": [], "clip": [], "lost": []}
    for inst in instances("evaluation"):
        loaded = load(inst)
        obs = loaded.obs
        clip = float((obs.high | obs.low).mean() * 100)
        lost = float((~obs.received).mean() * 100)
        stats["m"].append(loaded.clean.size)
        stats["clip"].append(clip)
        stats["lost"].append(lost)
        lines.append(f"{speaker_label(inst)} & {inst.recording.utterance} & {LEVEL_NAME[inst.level]} & "
                     f"{thousands(loaded.clean.size)} & {fmt(obs.tau, 3)} & {fmt(clip, 1)} & {fmt(lost, 1)}\\\\")
    head = ("\\begin{tabular}{@{}lllrrrr@{}}\n\\toprule\nSpeaker & Utterance & Level & $m$ & $\\tau$ & "
            "Clipped (\\%) & Lost (\\%)\\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", stats


def quality_table(rows: list[dict]) -> str:
    out = ["\\begin{tabular}{@{}ll" + "c" * len(SIGNALS) + "@{}}", "\\toprule",
           "Level & Speaker & " + " & ".join(label for _, label in SIGNALS) + "\\\\", "\\midrule"]
    for level in LEVELS:
        first = True
        for inst in instances("evaluation"):
            if inst.level != level:
                continue
            mine = {r["signal"]: r for r in rows if r["instance"] == inst.name}
            best = max(float(mine[k]["snr"]) for k, _ in SIGNALS)
            cells = []
            for key, _ in SIGNALS:
                snr, si = float(mine[key]["snr"]), float(mine[key]["si_sdr"])
                text = f"{fmt(snr)} ({fmt(si)})"
                cells.append(bold(text) if snr == best else text)
            out.append(f"{LEVEL_NAME[level] if first else ''} & {speaker_label(inst)} & " + " & ".join(cells) + "\\\\")
            first = False
        out.append("\\addlinespace[2pt]")
    out[-1] = "\\bottomrule"
    return "\n".join(out + ["\\end{tabular}", ""])


def cost_table(summary: list[dict], methods: list[tuple[str, str]], levels: tuple[str, ...]) -> str:
    cols = len(methods) * len(levels)
    out = ["\\begin{tabular}{@{}ll" + "r" * cols + "@{}}", "\\toprule",
           " & & " + " & ".join(f"\\multicolumn{{{len(methods)}}}{{c}}{{$10^{{{int(round(np.log10(float(lv))))}}}$}}"
                                 for lv in levels) + "\\\\",
           " & ".join(["Level", "Speaker"] + [label for _ in levels for _, label in methods]) + "\\\\", "\\midrule"]
    for level in LEVELS:
        first = True
        for inst in instances("evaluation"):
            if inst.level != level:
                continue
            cells = []
            for lv in levels:
                values = {}
                for key, _ in methods:
                    row = next(r for r in summary if r["instance"] == inst.name and r["averaging"] == key)
                    values[key] = int(row[f"calls_{lv}"]) if row[f"calls_{lv}"] != "" else None
                low = min(v for v in values.values() if v is not None) if any(values.values()) else None
                for key, _ in methods:
                    v = values[key]
                    text = "--" if v is None else thousands(v)
                    cells.append(bold(text) if v is not None and v == low else text)
            out.append(f"{LEVEL_NAME[level] if first else ''} & {speaker_label(inst)} & " + " & ".join(cells) + "\\\\")
            first = False
        out.append("\\addlinespace[2pt]")
    out[-1] = "\\bottomrule"
    return "\n".join(out + ["\\end{tabular}", ""])


def reference_table(refs: list[dict]) -> str:
    out = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule",
           "Level & Speaker & OSQP & Algorithm 1 & Violation (Alg.~1)\\\\", "\\midrule"]
    for level in LEVELS:
        first = True
        for inst in instances("evaluation"):
            if inst.level != level:
                continue
            r = next(x for x in refs if x["instance"] == inst.name)
            worst = float(r["violation_alg1"])
            out.append(f"{LEVEL_NAME[level] if first else ''} & {speaker_label(inst)} & {sci(float(r['osqp_vs_clarabel']))}"
                       f" & {sci(float(r['alg1_vs_clarabel']))} & {sci(worst)}\\\\")
            first = False
        out.append("\\addlinespace[2pt]")
    out[-1] = "\\bottomrule"
    return "\n".join(out + ["\\end{tabular}", ""])


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def count_phrase(count: int, total: int) -> str:
    """'all four' when count == total, else 'k of the n'."""
    word = WORDS.get(total, str(total))
    return f"all {word}" if count == total else f"{count} of the {word}"


def same_order(quality: list[dict]) -> int:
    """Number of problems in which SI-SDR ranks the five signals of the quality table as SNR does."""
    count = 0
    for name in dict.fromkeys(r["instance"] for r in quality):
        mine = {r["signal"]: r for r in quality if r["instance"] == name}
        keys = [k for k, _ in SIGNALS]
        count += sorted(keys, key=lambda k: float(mine[k]["snr"])) == sorted(keys, key=lambda k: float(mine[k]["si_sdr"]))
    return count


def error_slope(name: str, first: int = 2000) -> float:
    """Least-squares slope of log ||x_n - p|| against log n over the iterations n >= first (c = 1/phi)."""
    err = np.load(CACHE / f"curve_golden_{name}.npz")["err"]
    n = np.arange(1, err.size + 1)
    keep = n >= first
    return float(np.polyfit(np.log(n[keep]), np.log(err[keep]), 1)[0])


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def numbers(stats: dict, quality: list[dict], summary: list[dict], refs: list[dict]) -> str:
    def q(signal: str, field: str = "snr") -> np.ndarray:
        return np.array([float(r[field]) for r in quality if r["signal"] == signal])

    restored, observed, prior_snr = q("restored"), q("observed"), q("prior")
    gold = [r for r in summary if r["averaging"] == "golden"]
    none = {r["instance"]: r for r in summary if r["averaging"] == "none"}
    ratios = [float(none[r["instance"]]["calls_0.001"]) / float(r["calls_0.001"])
              for r in gold if r["calls_0.001"] != "" and none[r["instance"]]["calls_0.001"] != ""]
    choice = json.loads(CHOICE_FILE.read_text(encoding="utf8"))
    slopes = [error_slope(r["instance"]) for r in gold]
    it_tenth = {mode: [int(r["iters_0.1"]) for r in summary if r["averaging"] == mode] for mode in ("golden", "none")}
    calls3 = [int(r["calls_0.001"]) for r in gold]
    lines = [
        macro("SpMmin", thousands(min(stats["m"])).strip("$")), macro("SpMmax", thousands(max(stats["m"])).strip("$")),
        macro("SpGainObsMin", f"{np.min(restored - observed):.2f}"),
        macro("SpGainObsMax", f"{np.max(restored - observed):.2f}"),
        macro("SpGainPriorMin", f"{np.min(restored - prior_snr):.2f}"),
        macro("SpGainPriorMax", f"{np.max(restored - prior_snr):.2f}"),
        macro("SpLsMinusPMin", f"{np.min(q('least_squares') - restored):.2f}"),
        macro("SpLsMinusPMax", f"{np.max(q('least_squares') - restored):.2f}"),
        macro("SpLsWins", str(int(np.sum(q('least_squares') > restored)))),
        macro("SpSiSameOrder", str(same_order(quality))),
        macro("SpProblems", str(len(instances("evaluation")))),
        macro("SpSiSameOrderText", count_phrase(same_order(quality), len(instances("evaluation")))),
        macro("SpLsWinsText", count_phrase(int(np.sum(q('least_squares') > restored)), len(instances("evaluation")))),
        macro("SpProblemsWord", WORDS.get(len(instances("evaluation")), str(len(instances("evaluation"))))),
        macro("SpRuns", str(len(summary))),
        macro("SpEarlyDiffMax", f"{np.max(np.abs(q('alg1_early') - restored)):.2f}"),
        macro("SpMinEnergyDiffMax", f"{np.max(np.abs(q('min_energy') - observed)):.2f}"),
        macro("SpSlopeMin", f"{min(slopes):.2f}"), macro("SpSlopeMax", f"{max(slopes):.2f}"),
        macro("SpItTenthGoldMin", str(min(it_tenth['golden']))), macro("SpItTenthGoldMax", str(max(it_tenth['golden']))),
        macro("SpItTenthNoneMin", str(min(it_tenth['none']))), macro("SpItTenthNoneMax", str(max(it_tenth['none']))),
        macro("SpCallsTwoMin", thousands(min(int(r["calls_0.01"]) for r in gold)).strip("$")),
        macro("SpCallsTwoMax", thousands(max(int(r["calls_0.01"]) for r in gold)).strip("$")),
        macro("SpCallsThreeMin", thousands(min(calls3)).strip("$")), macro("SpCallsThreeMax", thousands(max(calls3)).strip("$")),
        macro("SpErrFinalMax", sci(max(float(r["err_final"]) for r in gold)).strip("$")),
        macro("SpAvgRatioMin", f"{min(ratios):.1f}"), macro("SpAvgRatioMax", f"{max(ratios):.1f}"),
        macro("SpAvgRatioCount", str(len(ratios))),
        macro("SpBoundRatioMax", f"{max(float(r['max_best_over_bound']) for r in summary):.3f}"),
        macro("SpBoundAll", "all" if all(r["bound_holds"] == "True" for r in summary) else "not all"),
        macro("SpRefOsqpMax", sci(max(float(r["osqp_vs_clarabel"]) for r in refs)).strip("$")),
        macro("SpViolSolverMax", sci(max(float(r[k]) for r in refs for k in ("violation_clarabel", "violation_osqp"))).strip("$")),
        macro("SpRefAlgMax", sci(max(float(r["alg1_vs_clarabel"]) for r in refs)).strip("$")),
        macro("SpLamBar", f"{choice['lam_bar']:g}"), macro("SpSigma", f"{choice['sigma']:g}"),
        macro("SpDelta", f"{choice['delta']:g}"), macro("SpScale", f"{choice['scale_factor']:g}"),
        macro("SpIterations", thousands(int(summary[0]["iterations"])).strip("$")),
    ]
    return "\n".join(lines) + "\n"


COMPETITORS = (("golden", "Algorithm~1", "Alg"), ("thuy_toan", "TT", "TT"), ("alakoya_mann", "AM1", "AMone"),
               ("alakoya_tseng", "AM2", "AMtwo"), ("agwu", "ASU", "ASU"))
BUDGETS = (10_000, 25_000, 50_000)


def error_after(method: str, name: str, budget: int) -> float:
    """||x_k - p|| / ||a - p|| at the last iterate within `budget` operator evaluations (cached curves)."""
    curve = np.load(CACHE / f"curve_{method}_{name}.npz")
    within = np.flatnonzero(curve["calls"] <= budget)
    return float(curve["err"][within[-1]])


def budget_label(budget: int) -> str:
    return thousands(budget)


def competitor_table(competitors: list[dict]) -> str:
    """Relative error after E evaluations, per problem and method. A failed run is shown as a dash."""
    failed = {(r["instance"], r["averaging"]) for r in competitors if r["status"].startswith("error")}
    out = ["\\begin{tabular}{@{}lll" + "r" * len(BUDGETS) + "@{}}", "\\toprule",
           " & & & \\multicolumn{%d}{c}{$\\norm{x_k-p}/\\norm{a-p}$ after $E$ evaluations}\\\\" % len(BUDGETS),
           "\\cmidrule(lr){4-%d}" % (3 + len(BUDGETS)),
           "Level & Speaker & Method & " + " & ".join(f"$E={budget_label(b).strip('$')}$" for b in BUDGETS) + "\\\\",
           "\\midrule"]
    for level in LEVELS:
        first_level = True
        for inst in (i for i in instances("evaluation") if i.level == level):
            values = {m: [float("nan") if (inst.name, m) in failed else error_after(m, inst.name, b) for b in BUDGETS]
                      for m, _, _ in COMPETITORS}
            lows = [np.nanmin([values[m][k] for m, _, _ in COMPETITORS]) for k in range(len(BUDGETS))]
            for j, (m, label, _) in enumerate(COMPETITORS):
                cells = []
                for k, v in enumerate(values[m]):
                    text = "--" if np.isnan(v) else sci(v)
                    cells.append(bold(text) if v == lows[k] else text)
                lead = (LEVEL_NAME[level] if first_level and j == 0 else "") + " & " + (speaker_label(inst) if j == 0 else "")
                out.append(f"{lead} & {label} & " + " & ".join(cells) + "\\\\")
                first_level = False
            out.append("\\addlinespace[2pt]")
    out[-1] = "\\bottomrule"
    return "\n".join(out + ["\\end{tabular}", ""])


def competitor_numbers(competitors: list[dict]) -> str:
    """Per method and level: in how many (problem, budget) pairs Algorithm 1 has the smaller error, and the reverse."""
    failed = {(r["instance"], r["averaging"]) for r in competitors if r["status"].startswith("error")}
    lines, total_ours, total_all, parts = [], 0, 0, []
    for method, label, short in COMPETITORS[1:]:
        counts = []
        for level in LEVELS:
            ours_smaller = theirs_smaller = total = 0
            for inst in (i for i in instances("evaluation") if i.level == level):
                if (inst.name, method) in failed:
                    continue
                for b in BUDGETS:
                    ours, theirs = error_after("golden", inst.name, b), error_after(method, inst.name, b)
                    total += 1
                    ours_smaller += ours < theirs
                    theirs_smaller += theirs < ours
            total_ours += ours_smaller
            total_all += total
            counts.append((ours_smaller, total))
            lines += [macro(f"SpCmp{short}{LEVEL_NAME[level]}", str(ours_smaller)),
                      macro(f"SpCmp{short}{LEVEL_NAME[level]}Rev", str(theirs_smaller)),
                      macro(f"SpCmp{short}{LEVEL_NAME[level]}Total", str(total))]
        parts.append(f"{counts[0][0]} of {counts[0][1]} at the moderate level and {counts[1][0]} of {counts[1][1]} at the "
                     f"severe level for {label}")
    if total_ours == total_all:
        per = WORDS.get(total_all // (len(COMPETITORS[1:]) * len(LEVELS)), "")
        text = f"This holds for each method at both levels, that is, in all {per} comparisons per method and level."
    else:
        text = "Per method, the count is " + ", ".join(parts[:-1]) + ", and " + parts[-1] + "."
    lines.append(macro("SpCmpPerMethodText", text))
    lines += [macro("SpCmpOurs", str(total_ours)), macro("SpCmpAll", str(total_all)),
              macro("SpCmpOursText", count_phrase(total_ours, total_all)),
              macro("SpCmpCap", "50\\,000"), macro("SpCmpFailed", str(len(failed)))]
    reached = {m: sum(r["calls_0.01"] != "" for r in competitors if r["averaging"] == m) for m, _, _ in COMPETITORS[1:]}
    runs = sum(1 for r in competitors)
    hit = sum(reached.values())
    word = WORDS.get(runs, str(runs)) if runs <= 10 else {16: "sixteen"}.get(runs, str(runs))
    lines += [macro("SpCmpReachedTwo", str(hit)),
              macro("SpCmpReachedTwoText", f"None of the {word} runs" if hit == 0 else f"{hit} of the {word} runs")]
    for method, _, short in COMPETITORS[1:]:
        finals = [error_after(method, i.name, BUDGETS[-1]) for i in instances("evaluation")]
        lines += [macro(f"SpCmpErr{short}Min", sci(min(finals)).strip("$")),
                  macro(f"SpCmpErr{short}Max", sci(max(finals)).strip("$"))]
    ours = [error_after("golden", i.name, BUDGETS[-1]) for i in instances("evaluation")]
    lines += [macro("SpCmpErrAlgMin", sci(min(ours)).strip("$")), macro("SpCmpErrAlgMax", sci(max(ours)).strip("$"))]
    return "\n".join(lines) + "\n"


def timing_numbers(rows: list[dict]) -> str:
    """Ranges over the evaluation instances of the one-core wall-clock times (seconds)."""
    lines = []
    for key, name in (("alg1_100_s", "Alg"), ("clarabel_s", "Clarabel"), ("osqp_s", "Osqp")):
        vals = [float(r[key]) for r in rows]
        lines += [macro(f"SpTime{name}Min", f"{min(vals):.2f}"), macro(f"SpTime{name}Max", f"{max(vals):.2f}")]
    return "\n".join(lines) + "\n"


def write(name: str, text: str) -> None:
    Path(RESULTS / name).write_text(text, encoding="utf8")


def main() -> None:
    quality, summary, refs = read("quality.csv"), read("convergence_summary.csv"), read("reference_check.csv")
    write_manifest()
    setup, stats = setup_table()
    write("tab_speech_setup.tex", setup)
    write("tab_speech_quality.tex", quality_table(quality))
    write("tab_speech_cost.tex", cost_table(summary, [("golden", "$c=1/\\phi$"), ("none", "$c=0$")],
                                            ("0.01", "0.001", "0.0001")))
    write("tab_speech_reference.tex", reference_table(refs))
    write("numbers_speech.tex", numbers(stats, quality, summary, refs))
    if (RESULTS / "timing.csv").exists():
        write("numbers_speech_timing.tex", timing_numbers(read("timing.csv")))
    if (RESULTS / "competitor_summary.csv").exists():
        competitors = read("competitor_summary.csv")
        write("tab_speech_competitors.tex", competitor_table(competitors))
        write("numbers_speech_competitors.tex", competitor_numbers(competitors))
    if (RESULTS / "priors_evaluation.csv").exists():
        priors = read("priors_evaluation.csv")
        write("tab_speech_priors.tex", tables_priors.priors_table(priors, fmt, bold, speaker_label))
        write("tab_speech_snr.tex", tables_priors.snr_table(priors, fmt, bold, speaker_label))
        write("numbers_speech_snr.tex", tables_priors.snr_numbers(priors, fmt, macro))
        tuning = read("priors_tuning.csv") if (RESULTS / "priors_tuning.csv").exists() else None
        write("numbers_speech_priors.tex", tables_priors.priors_numbers(priors, tuning, fmt, macro, count_phrase))


if __name__ == "__main__":
    main()
