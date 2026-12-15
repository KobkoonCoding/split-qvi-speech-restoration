"""Speech: evaluations of the operators needed by Algorithm 1 and the four published methods to reach relative errors
1e-1 and 1e-2 (layout of the authors' earlier paper). Reads convergence_summary.csv (Algorithm 1, c = 1/phi) and
competitor_summary.csv; writes results/speech/tab_speech_methods.tex. Run: python -X utf8 tables_methods.py
"""
from __future__ import annotations

import csv

from common import RESULTS

METHODS = (("golden", "Alg.~1"), ("thuy_toan", "TT"), ("alakoya_mann", "AM1"), ("alakoya_tseng", "AM2"),
           ("agwu", "ASU"))
LEVELS = ("0.1", "0.01")
PROBLEMS = (("moderate", "2830", "male 2830"), ("moderate", "3575", "female 3575"),
            ("severe", "2830", "male 2830"), ("severe", "3575", "female 3575"))


def read(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def thin(v: str) -> str:
    return "--" if not v else f"{int(float(v)):,}".replace(",", "\\,")


def main() -> None:
    rows = [r for r in read("convergence_summary.csv") if r["averaging"] == "golden"] + read("competitor_summary.csv")
    cell = {(r["instance"], r["averaging"], lv): r.get(f"calls_{lv}", "") for r in rows for lv in LEVELS}
    n = len(METHODS)
    lines = ["\\begin{tabular}{@{}ll" + "r" * (n * len(LEVELS)) + "@{}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{Relative error $10^{{{-k}}}$}}" for k in (1, 2)) + "\\\\",
             f"\\cmidrule(lr){{3-{2 + n}}}\\cmidrule(l){{{3 + n}-{2 + 2 * n}}}",
             "Level & Speaker & " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{lab}}}" for _ in LEVELS for _, lab in METHODS) + "\\\\",
             "\\midrule"]
    for k, (level, spk, label) in enumerate(PROBLEMS):
        inst = f"{spk}_{level}"
        cells = []
        for lv in LEVELS:
            vals = [cell.get((inst, m, lv), "") for m, _ in METHODS]
            nums = [float(v) for v in vals if v]
            best = min(nums) if nums else None
            cells += [f"\\textbf{{{thin(v)}}}" if v and float(v) == best else thin(v) for v in vals]
        lead = level.capitalize() if k % 2 == 0 else ""
        if k == 2:
            lines.append("\\addlinespace[2pt]")
        lines.append(f"{lead} & {label} & " + " & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (RESULTS / "tab_speech_methods.tex").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
