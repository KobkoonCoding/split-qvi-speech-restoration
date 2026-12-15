"""Table and figure of the comparison on the general examples (general_runs.py), in the layout of the authors'
earlier paper: median number of evaluations to reach each relative error, and the median error against evaluations.
Writes results/examples/tab_general.tex and fig_general.pdf.
Run: python -X utf8 -m experiments.examples.general_report
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .checks import RESULTS  # noqa: E402
from .general_runs import DIMS, LEVELS, MESHES, METHODS  # noqa: E402

PANELS = [("ex1", n) for n in DIMS] + [("ex2", M) for M in MESHES]
STYLE = {"Algorithm 1": ("C0", "-"), "TT": ("C1", "--"), "AM1": ("C2", "-."), "AM2": ("C3", ":"), "ASU": ("C4", (0, (5, 1, 1, 1)))}


def read(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def thin(n: float) -> str:
    s = f"{int(round(n)):,}".replace(",", "\\,")
    return f"${s}$"


def median_evals(rows: list[dict], kind: str, size: int, method: str, level: float) -> str:
    vals = [r[f"evals_to_{level:g}"] for r in rows if r["example"] == kind and int(r["size"]) == size
            and r["method"] == method]
    hits = sorted(float(v) for v in vals if v)
    if len(hits) * 2 < len(vals) or not hits:
        return "--"
    padded = hits + [np.inf] * (len(vals) - len(hits))
    return thin(float(np.median(padded)))


def table(rows: list[dict]) -> str:
    cols = len(PANELS) * len(LEVELS)
    head = ["\\begin{tabular}{@{}l" + "r" * cols + "@{}}", "\\toprule",
            " & " + " & ".join(f"\\multicolumn{{{len(LEVELS)}}}{{c}}{{{lab}}}" for lab in
                               [f"Ex.~\\ref{{ex:rn}}, $n={n}$" for n in DIMS] + [f"Ex.~\\ref{{ex:l2}}, $M={M}$" for M in MESHES]) + "\\\\",
            "".join(f"\\cmidrule(lr){{{2 + len(LEVELS) * k}-{1 + len(LEVELS) * (k + 1)}}}" for k in range(len(PANELS))),
            "Method & " + " & ".join(f"$10^{{{int(np.log10(lv))}}}$" for _ in PANELS for lv in LEVELS) + "\\\\", "\\midrule"]
    body = []
    best = {}
    for kind, size in PANELS:
        for lv in LEVELS:
            vals = [median_evals(rows, kind, size, m, lv) for m in METHODS]
            nums = [float(v.strip("$").replace("\\,", "")) for v in vals if v != "--"]
            best[(kind, size, lv)] = min(nums) if nums else None
    for m in METHODS:
        cells = []
        for kind, size in PANELS:
            for lv in LEVELS:
                v = median_evals(rows, kind, size, m, lv)
                if v != "--" and float(v.strip("$").replace("\\,", "")) == best[(kind, size, lv)]:
                    v = "\\textbf{" + v.strip("$").join(["$\\mathbf{", "}$"]) + "}"
                cells.append(v)
        body.append(f"{m} & " + " & ".join(cells) + "\\\\")
    return "\n".join(head + body + ["\\bottomrule", "\\end{tabular}", ""])


def figure(curves: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (kind, size), letter in zip(axes.flat, PANELS, "abcd"):
        for m in METHODS:
            pts = [(int(r["evaluations"]), float(r["rel_error"])) for r in curves
                   if r["example"] == kind and int(r["size"]) == size and r["method"] == m]
            grid = sorted({e for e, _ in pts})
            med = [np.nanmedian([v for e, v in pts if e == g]) for g in grid]
            color, ls = STYLE[m]
            ax.loglog(grid, med, color=color, linestyle=ls, label=m)
        title = rf"$\mathbb{{R}}^n$, $n = {size}$" if kind == "ex1" else rf"$L^2[0,1]$, $M = {size}$"
        ax.set_title(f"({letter}) {title}", fontsize=10)
        ax.grid(True, which="major", alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("evaluations of the operators")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"median $\|x_n-p\|/\|p\|$")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_general.pdf")
    fig.savefig(RESULTS / "fig_general.png", dpi=120)


def main() -> None:
    (RESULTS / "tab_general.tex").write_text(table(read("general_summary.csv")), encoding="utf8")
    figure(read("general_curves.csv"))
    print("wrote tab_general.tex and fig_general.pdf")


if __name__ == "__main__":
    main()
