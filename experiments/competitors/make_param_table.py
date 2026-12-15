"""Writes results/competitors/tab_params.tex: the parameter values of Algorithm 1 and of the four compared methods.

Run: python -X utf8 -m experiments.competitors.make_param_table

Constants are printed from the parameter objects that the experiments run. The sequences are written as formulas
here and checked against those objects, so a changed default stops the script instead of leaving a wrong table.
Sources and readings: Table 1 of the paper.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from experiments.examples.runs import AVERAGING
from sqvi import GOLDEN, Params
from sqvi.competitors import AgwuParams, MannParams, ThuyToanParams, TsengParams
from sqvi.competitors.thuy_toan import output_weights

ROOT = Path(__file__).resolve().parents[2]
TUNING = ROOT / "results" / "speech" / "tuning_choice.json"
TARGET = ROOT / "results" / "competitors" / "tab_params.tex"
RULE, BOUND = r"\textsuperscript{\textdagger}", r"\textsuperscript{\textdaggerdbl}"
READING = r"\textsuperscript{\S}"
NOT_STATED = "---"
OURS = "this paper"

# footnote texts, one per line of the source
_RULE_NOTE = (
    rf"{RULE}Not stated for the main numerical example. The first value listed in the paper is used, otherwise zero."
)
_BOUND_NOTE = (
    rf"{BOUND}The method allows any admissible value up to this bound (for \cite{{thuytoan}}, $0<\delta_k\le\theta_k\le\hat\theta_k$). "
    r"Here $\hat\theta_n$ and $\hat\sigma_n$ are the bounds defined in the cited paper."
)
_READING_NOTE = (
    rf"{READING}In \cite{{thuytoan}}, the weights $\delta_{{j,k}}$ are stated for $N=10$, and these formulas reproduce them. "
    r"In \cite{alakoya1,alakoya2}, the weights $\delta_{n,i}=1/(N+1)$ are stated as $1/5$ for $N=4$ and $1/6$ for $N=5$. "
    r"In \cite{agwu}, the bound $\delta_n$ is not stated and is taken equal to $\epsilon_n$, and the sequence $\rho_{n,i}$ is denoted by $\phi_{n,i}$."
)
_COUNT_NOTE = r"For the four compared methods, $N$ is the number of output sets of the problem given to the method."
NOTES = f"{_RULE_NOTE} {_BOUND_NOTE} {_READING_NOTE} {_COUNT_NOTE}"


@dataclass(frozen=True)
class Row:
    values: tuple[str, ...]  # math-mode items, each possibly followed by a mark
    source: str


@dataclass(frozen=True)
class Method:
    name: str
    rows: tuple[Row, ...]


def number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def const(symbol: str, value: float) -> str:
    return f"${symbol}={number(value)}$"


def seq(symbol: str, formula: str, actual: Callable[[int], float], expected: Callable[[int], float]) -> str:
    """`symbol = formula` after checking that the code's sequence equals the formula."""
    for n in (1, 2, 7, 100):
        if not math.isclose(actual(n), expected(n), rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"{symbol}: code gives {actual(n)} at n = {n}, the table says {expected(n)}")
    return f"${symbol}={formula}$"


def algorithm_one() -> Method:
    fixed, tuned = Params(), json.loads(TUNING.read_text(encoding="utf8"))
    if not math.isclose(AVERAGING["phi"], 1.0 / GOLDEN) or not math.isclose(fixed.averaging, 1.0 / GOLDEN):
        raise ValueError("Algorithm 1 is not run with c = 1/phi")

    def values(lam_bar: float, sigma: float, delta: float) -> tuple[str, ...]:
        return (const(r"\bar\lambda", lam_bar), const(r"\sigma", sigma), const(r"\delta", delta), r"$c=1/\phi$")

    return Method(
        "Algorithm 1",
        (
            # the qualifiers stand beside their labels: in the narrow source column the two rows ran together
            Row(("Examples (fixed in advance, not tuned):", *values(fixed.lam_bar, fixed.sigma, fixed.delta)), OURS),
            Row(("Speech (chosen on two recordings of other speakers):",
                 *values(tuned["lam_bar"], tuned["sigma"], tuned["delta"])), OURS),
        ),
    )


def thuy_toan() -> Method:
    p = ThuyToanParams()
    for blocks in (4, 11):
        n = blocks - 1
        want = [n / (n + 1), 2 / (n + 1) ** 2] + [1 / (n + 1) ** 2] * (n - 1)
        if not all(math.isclose(a, b) for a, b in zip(output_weights(blocks), want, strict=True)):
            raise ValueError("the weights of Thuy-Toan do not match the formulas of the table")
    main = (
        const(r"\lambda_{j,1}", p.lam1), const(r"\theta", p.theta), const(r"\mu", p.mu), const(r"\tau", p.tau),
        const(r"\nu", p.nu), const(r"\xi_k", p.xi), const("a_j", p.a),
        seq(r"a_{j,k}", "1/(3k+1)^3", p.a_k, lambda k: 1 / (3 * k + 1) ** 3),
        seq(r"\rho_{j,k}", "1/(k^5+1)", p.rho, lambda k: 1 / (k**5 + 1)),
        seq(r"\alpha_k", "1/(10(k+1))", p.alpha, lambda k: 1 / (10 * (k + 1))),
        seq(r"\eta_k", "1/(k+1)^2", p.eta, lambda k: 1 / (k + 1) ** 2),
    )
    weights = (r"$\delta_{0,k}=N/(N+1)$", r"$\delta_{1,k}=2/(N+1)^2$",
               r"$\delta_{j,k}=1/(N+1)^2$ $(j\ge2)$" + READING)
    return Method(
        r"Thuy and Toan \cite{thuytoan} (TT)",
        (Row(main, "Ex. 4.1"), Row(weights, "Ex. 4.1"),
         Row((r"$\theta_k=\delta_k=\hat\theta_k$" + BOUND,), "Alg. 3.1")),
    )


def alakoya_mann() -> Method:
    p = MannParams()
    main = (
        seq(r"\alpha_n", "1/(2n+3)", p.alpha, lambda n: 1 / (2 * n + 3)),
        seq(r"\epsilon_n", "1/(2n+3)^3", p.eps, lambda n: 1 / (2 * n + 3) ** 3),
        seq(r"\xi_n", r"(1-\alpha_n)/2", lambda n: p.xi(1 / n), lambda n: (1 - 1 / n) / 2),
        const(r"\theta", p.theta), rf"$\lambda_{{1,i}}=i+{number(p.lam1_shift)}$", const("c_i", p.c),
        const(r"\phi_i", p.phi), const("k_i", p.kappa),
        seq(r"\rho_{n,i}", "10/n^2", p.rho, lambda n: 10 / n**2),
        r"$\delta_{n,i}=1/(N+1)$" + READING,
    )
    return Method(
        r"Alakoya and Mewomo \cite{alakoya1} (AM1)",
        (
            Row(main, "Sect. 6"),
            Row((seq("c_{n,i}", "15/n^{0.1}", p.c_n, lambda n: 15 / n**0.1) + RULE,), "Exp. 6.6"),
            Row((seq(r"\phi_{n,i}", "3/(n+1)", p.phi_n, lambda n: 3 / (n + 1)) + RULE,), "Exp. 6.5"),
            Row((seq("k_{n,i}", "2/(n+1)", p.kappa_n, lambda n: 2 / (n + 1)) + RULE,), "Exp. 6.7"),
            Row((r"$\theta_n=\hat\theta_n$" + BOUND,), "Alg. 3.1"),
        ),
    )


def alakoya_tseng() -> Method:
    p = TsengParams()
    main = (
        seq(r"\alpha_n", "1/(3n+2)", p.alpha, lambda n: 1 / (3 * n + 2)),
        seq(r"\epsilon_n", "5/(3n+2)^3", p.eps, lambda n: 5 / (3 * n + 2) ** 3),
        seq(r"\xi_n", "(n+1)/(2n+1)", p.xi, lambda n: (n + 1) / (2 * n + 1)),
        const(r"\theta", p.theta), rf"$\lambda_{{1,i}}=i+{number(p.lam1_shift)}$", const("c_i", p.c),
        const(r"\phi_i", p.phi),
        seq(r"\rho_{n,i}", "50/n^2", p.rho, lambda n: 50 / n**2),
        r"$\delta_{n,i}=1/(N+1)$" + READING,
    )
    return Method(
        r"Alakoya and Mewomo \cite{alakoya2} (AM2)",
        (
            Row(main, "Sect. 6"),
            Row((seq("c_{n,i}", "0", p.c_n, lambda n: 0.0) + RULE,), "Exp. 1--3"),
            Row((seq(r"\phi_{n,i}", "0", p.phi_n, lambda n: 0.0) + RULE,), NOT_STATED),
            Row((r"$\theta_n=\hat\theta_n$" + BOUND,), "Alg. 1"),
        ),
    )


def agwu() -> Method:
    p = AgwuParams()
    main = (
        seq(r"\alpha_n", "1/(2n+1)^{0.5}", p.alpha, lambda n: (2 * n + 1) ** -0.5),
        seq(r"\epsilon_n", "7/n^{1.1}", p.eps, lambda n: 7 / n**1.1),
        seq(r"\xi_n", r"0.8-\alpha_n", lambda n: p.xi(1 / n), lambda n: 0.8 - 1 / n),
        const(r"\theta", p.theta), const(r"\sigma", p.sigma), rf"$\mu_{{1,i}}=i+{number(p.mu1_shift)}$",
        const(r"\varpi_i", p.varpi), const(r"\nu_i", p.nu),
        seq(r"\rho_{n,i}", "50/n^2", p.rho, lambda n: 50 / n**2) + READING,
        const(r"\delta_{n,i}", p.delta),
    )
    return Method(
        r"Agwu et al.\ \cite{agwu} (ASU)",
        (
            Row(main, "Exp. 1--3"),
            Row((seq(r"\varpi_{n,i}", "0", p.varpi_n, lambda n: 0.0) + RULE,), "Exp. 1--3"),
            Row((seq(r"\nu_{n,i}", "0", p.nu_n, lambda n: 0.0) + RULE,), NOT_STATED),
            Row((seq(r"\delta_n", r"\epsilon_n", p.second_eps, p.eps) + READING,), NOT_STATED),
            Row((r"$\theta_n=\hat\theta_n$, $\sigma_n=\hat\sigma_n$" + BOUND,), "Alg. 3.1"),
        ),
    )


def render_row(label: str, row: Row) -> str:
    items = list(row.values)
    head = f"{items.pop(0)} " if items[0].endswith(":") else ""
    return rf"{label} & \raggedright {head}{', '.join(items)} & \raggedright {row.source} \tabularnewline"


def render(methods: list[Method]) -> str:
    lines = [
        "% Written by experiments/competitors/make_param_table.py; do not edit.",
        r"\small",
        r"\begin{tabular}{@{}p{0.20\linewidth}p{0.60\linewidth}p{0.13\linewidth}@{}}",
        r"\toprule",
        r"Method & Parameter values & Source \\",
    ]
    for method in methods:
        lines.append(r"\midrule")
        for index, row in enumerate(method.rows):
            label = rf"\raggedright {method.name}" if index == 0 else ""
            lines.append(render_row(label, row))
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\par\smallskip",
              r"\begin{minipage}{0.95\linewidth}\footnotesize", NOTES, r"\end{minipage}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    methods = [algorithm_one(), thuy_toan(), alakoya_mann(), alakoya_tseng(), agwu()]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(render(methods), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
