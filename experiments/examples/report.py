"""Tables (LaTeX bodies), figures and the number macros of the examples section, all read from the CSV files in
results/examples/. Run after checks and runs: python -X utf8 -m experiments.examples.report"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .checks import RESULTS  # noqa: E402
from .runs import BUDGETS, DIMS, MESHES  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # categorical slots 1-4 (fixed order)
STYLES = ("-", "--", "-.", ":")
LABEL_C = {"phi": r"$c=1/\phi$", "zero": r"$c=0$"}


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def items(name: str) -> dict[str, float]:
    return {r["item"]: float(r["value"]) for r in read(name)}


def sci(x: float, digits: int = 1) -> str:
    """LaTeX scientific notation, e.g. 1.2\\times10^{-3}."""
    if x == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / 10**exp
    if round(mant, digits) >= 10:
        mant, exp = mant / 10, exp + 1
    return rf"{mant:.{digits}f}\times10^{{{exp}}}"


def thin(n: int) -> str:
    """Integer with a thin space between groups of three digits from 10 000 on (10\\,000), as in the speech section."""
    return f"{n:,}".replace(",", r"\,") if n >= 10_000 else f"{n}"


def budget_tex(b: int) -> str:
    return sci(b, 0).replace(r"1\times", "")


def write(name: str, text: str) -> None:
    (RESULTS / name).write_text(text, encoding="utf-8")


# ------------------------------------------------------------------------------------------------- tables


def table_ex1() -> str:
    rows = read("ex1_runs.csv")
    head = (r"\begin{tabular}{rlrrrrrr}" "\n" r"\toprule" "\n"
            r"$n$ & $c$ & active rows & evaluations & \multicolumn{3}{c}{$\|x_k-p\|/\|p\|$ after "
            r"$E$ evaluations} & bound \\" "\n"
            r"\cmidrule(lr){5-7}" "\n"
            r" & & of $\Omega$ & per iteration & " + " & ".join(f"$E={budget_tex(b)}$" for b in BUDGETS)
            + r" & ratio \\" "\n" r"\midrule" "\n")
    body = []
    for n in DIMS:
        for key in ("phi", "zero"):
            sel = [r for r in rows if int(r["n"]) == n and r["c"] == key]
            act = [int(r["active_rows"]) for r in sel]
            cells = [f"{n}" if key == "phi" else "", LABEL_C[key],
                     f"{min(act)}--{max(act)} of {sel[0]['rows']}",
                     f"{np.median([float(r['evals_per_iter']) for r in sel]):.1f}"]
            for b in BUDGETS:
                cells.append(f"${sci(float(np.median([float(r[f'rel_err_at_{b}']) for r in sel])))}$")
            cells.append(f"{max(float(r['max_bound_ratio']) for r in sel):.3f}")
            body.append(" & ".join(cells) + r" \\")
        if n != DIMS[-1]:
            body.append(r"\addlinespace")
    return head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_ex2() -> str:
    rows = read("ex2_runs.csv")
    head = (r"\begin{tabular}{rlrrrrrr}" "\n" r"\toprule" "\n"
            r"$M$ & $c$ & $\|p_h-p\|$ & evaluations & \multicolumn{3}{c}{$\|x_k-p_h\|/\|p_h\|$ after "
            r"$E$ evaluations} & bound \\" "\n"
            r"\cmidrule(lr){5-7}" "\n"
            r" & & & per iteration & " + " & ".join(f"$E={budget_tex(b)}$" for b in BUDGETS)
            + r" & ratio \\" "\n" r"\midrule" "\n")
    body = []
    for M in MESHES:
        for key in ("phi", "zero"):
            r = next(r for r in rows if int(r["M"]) == M and r["c"] == key)
            cells = [f"{M}" if key == "phi" else "", LABEL_C[key],
                     f"${sci(float(r['dist_p_h_p']))}$" if key == "phi" else "",
                     f"{float(r['evals_per_iter']):.1f}"]
            cells += [f"${sci(float(r[f'rel_err_at_{b}']))}$" for b in BUDGETS]
            cells.append(f"{float(r['max_bound_ratio']):.3f}")
            body.append(" & ".join(cells) + r" \\")
        if M != MESHES[-1]:
            body.append(r"\addlinespace")
    return head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"


def table_checks() -> str:
    a1 = items("ex1_n40_s1_assumptions.csv")
    a2 = items("ex2_assumptions.csv")
    q1 = min(a1[f"quotient_growth_{i}"] for i in range(3))
    fam_dist = float(read("ex2_rescaling_family.csv")[-1]["dist_vk_z_sup"])
    rows = [
        (r"$\|D_i\|$", f"{a1['normD_0']:.1f}, {a1['normD_1']:.1f}, {a1['normD_2']:.1f}",
         f"{a2['norm_D0']:.0f}, {1.5:.1f}"),
        (r"smallest singular value of $B_i$",
         f"{a1['minsvB_0']:.2f}, {a1['minsvB_1']:.2f}, {a1['minsvB_2']:.2f}", r"$\ge 1$, 0.50"),
        (r"pair with $\langle\mathcal F_i(x)-\mathcal F_i(y),x-y\rangle<0$",
         ", ".join(f"${a1[f'nonmonotone_{i}']:.2f}$" for i in range(3)), f"${a2['nonmonotone']:.3f}$ ($i=0$)"),
        ("pseudomonotonicity tests (violations)", f"{thin(int(a1['pseudo_tested']))} ({int(a1['pseudo_violations'])})",
         f"{thin(int(a2['pseudo_tested']))} ({int(a2['pseudo_violations'])})"),
        (r"growth of the difference quotient as $s$ decreases",
         rf"${sci(q1)}$ ($s=10^{{-2}}\to10^{{-10}}$, rate $s^{{-1/2}}$)",
         rf"${sci(a2['lipschitz_growth'])}$ (largest quotient on $[s,2s]$, $s=10^{{-2}}\to10^{{-6}}$, rate $s^{{-1}}$)"),
        (r"$\|\mathcal F_0(v_k)\|/\|\mathcal F_0(v)\|$, $v_k\rightharpoonup v$ in $C_0$, $k\le128$, $M=8192$ "
         r"($=1/3$ in $L^2$)", "--", f"{a2['wlsc_ratio']:.3f}"),
        (r"distance to $\zeta\mathbf 1$ of the pair $(v_s,v_{s,k})$ with factor ratio 3, $s=10^{-6}$", "--",
         f"${sci(fam_dist)}$"),
        (r"rows of $\Omega$ active at $p$", f"{int(a1['active_rows'])} of {int(a1['total_rows'])}",
         rf"3 of 4; $|v_0|=2$ on {100 * a2['measure_C0_active']:.1f}\,\% of $[0,1]$"),
        (r"coordinates with $\mathcal F_i(B_iA_ip-b_i)\ne0$ on $\partial C_i$", f"{int(a1['bound_active_nonzero_F'])}",
         f"{int(a2['F1_at_bound_nonzero'])}"),
        (r"distance between two computations of $p$", rf"${sci(a1['dist_dual'])}$ (OSQP, dual)",
         rf"${sci(max(a2['dist_osqp'], 1e-16))}$ (OSQP, KKT; $M={MESHES[-1]}$)"),
        (r"KKT multipliers: mesh $M=%d$ against $L^2$" % MESHES[-1], "--", f"${sci(a2['nu_mesh_gap'])}$"),
    ]
    head = (r"\begin{tabular}{p{0.38\linewidth}p{0.27\linewidth}p{0.27\linewidth}}" "\n" r"\toprule" "\n" r"Property & Example~\ref{ex:rn} ($n=40$) & Example~\ref{ex:l2} \\" "\n"
            r"\midrule" "\n")
    # \raggedright in the narrow p-columns; rows end with \tabularnewline because \raggedright redefines \\.
    body = "\n".join(" & ".join(r"\raggedright " + c for c in r) + r" \tabularnewline" for r in rows)
    return head + body + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"


# ------------------------------------------------------------------------------------------- competitors

# Short names as in the speech section; defined with their citations in the text and the table caption.
METHOD_LABEL = {"alg1": r"Algorithm 1, $c=1/\phi$", "thuy_toan": "TT", "alakoya_mann": "AM1",
                "alakoya_tseng": "AM2", "agwu": "ASU"}
PLOT_LABEL = {"thuy_toan": "TT", "alakoya_mann": "AM1", "alakoya_tseng": "AM2", "agwu": "ASU"}
COMPETITORS = ("thuy_toan", "alakoya_mann", "alakoya_tseng", "agwu")


def competitor_rows() -> list[dict[str, str]]:
    """Algorithm 1 (c = 1/phi) rows of ex1_runs.csv in the format of ex1_competitors.csv, plus the competitors."""
    ours = [{"n": r["n"], "seed": r["seed"], "method": "alg1", "evals_per_iter": r["evals_per_iter"],
             **{f"rel_err_at_{b}": r[f"rel_err_at_{b}"] for b in BUDGETS}}
            for r in read("ex1_runs.csv") if r["c"] == "phi"]
    return ours + read("ex1_competitors.csv")


def table_ex1_comp() -> str:
    rows = competitor_rows()
    head = (r"\begin{tabular}{rlrrrr}" "\n" r"\toprule" "\n"
            r"$n$ & method & evaluations & \multicolumn{3}{c}{$\|x_k-p\|/\|p\|$ after $E$ evaluations} \\" "\n"
            r"\cmidrule(lr){4-6}" "\n"
            r" & & per iteration & " + " & ".join(f"$E={budget_tex(b)}$" for b in BUDGETS) + r" \\" "\n"
            r"\midrule" "\n")
    body = []
    for n in DIMS:
        for idx, m in enumerate(("alg1", *COMPETITORS)):
            sel = [r for r in rows if int(r["n"]) == n and r["method"] == m]
            cells = [f"{n}" if idx == 0 else "", METHOD_LABEL[m],
                     f"{np.median([float(r['evals_per_iter']) for r in sel]):.1f}"]
            cells += [f"${sci(float(np.median([float(r[f'rel_err_at_{b}']) for r in sel])))}$" for b in BUDGETS]
            body.append(" & ".join(cells) + r" \\")
        if n != DIMS[-1]:
            body.append(r"\addlinespace")
    return head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"


def competitor_counts() -> dict[str, int]:
    """Instance-budget comparisons in which Algorithm 1 (c = 1/phi) has the smaller error."""
    rows = competitor_rows()
    ours = {(r["n"], r["seed"]): r for r in rows if r["method"] == "alg1"}
    counts = {}
    for m in COMPETITORS:
        wins = total = 0
        for r in (r for r in rows if r["method"] == m):
            for b in BUDGETS:
                total += 1
                wins += float(ours[(r["n"], r["seed"])][f"rel_err_at_{b}"]) < float(r[f"rel_err_at_{b}"])
        counts[m] = wins
        counts["total"] = total
    return counts


def figure_ex1_comp() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    colors = SERIES + ("#ee7fac",)
    styles = STYLES + ((0, (5, 1, 1, 1, 1, 1)),)
    t = _trace(f"ex1_trace_n{DIMS[0]}_s1_phi.csv")
    ax.loglog(t["evaluations"], t["rel_error"], styles[0], color=colors[0], lw=2, label=METHOD_LABEL["alg1"])
    for idx, m in enumerate(COMPETITORS, start=1):
        t = _trace(f"ex1_trace_n{DIMS[0]}_s1_{m}.csv")
        label = PLOT_LABEL[m]
        ax.loglog(t["evaluations"], t["rel_error"], linestyle=styles[idx], color=colors[idx], lw=2, label=label)
    ax.set_xlabel("evaluations of the operators $\\mathcal{F}_i$")
    ax.set_ylabel(r"$\|x_k-p\|/\|p\|$")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_ex1_comp.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ numbers


def numbers() -> str:
    a1 = items("ex1_n40_s1_assumptions.csv")
    a2 = items("ex2_assumptions.csv")
    r1 = read("ex1_runs.csv")
    r2 = read("ex2_runs.csv")
    wins = sum(
        float(next(x for x in r1 if x["n"] == r["n"] and x["seed"] == r["seed"] and x["c"] == "phi")[k])
        < float(r[k])
        for r in r1 if r["c"] == "zero" for k in [f"rel_err_at_{b}" for b in BUDGETS])
    total = len([r for r in r1 if r["c"] == "zero"]) * len(BUDGETS)
    ratios = [float(next(x for x in r1 if x["n"] == r["n"] and x["seed"] == r["seed"] and x["c"] == "phi")
                    [f"rel_err_at_{BUDGETS[-1]}"]) / float(r[f"rel_err_at_{BUDGETS[-1]}"])
              for r in r1 if r["c"] == "zero"]
    bound1 = max(float(r["max_bound_ratio"]) for r in r1)
    bound2 = max(float(r["max_bound_ratio"]) for r in r2)
    cc = competitor_counts() if (RESULTS / "ex1_competitors.csv").exists() else {}
    t1 = _trace(f"ex1_trace_n{DIMS[0]}_s1_phi.csv")
    gap = t1["bound"] / t1["best_residual"]
    fine = [r for r in r2 if int(r["M"]) == MESHES[-1] and r["c"] == "phi"][0]
    errs_e5 = [float(r[f"rel_err_at_{BUDGETS[1]}"]) for r in r2]
    macros = {
        "ExOneRuns": f"{len(r1)}",
        **({"ExOneCompTotal": f"{cc['total']}", "ExOneCompWinsThuy": f"{cc['thuy_toan']}",
            "ExOneCompWinsMann": f"{cc['alakoya_mann']}", "ExOneCompWinsTseng": f"{cc['alakoya_tseng']}",
            "ExOneCompWinsAgwu": f"{cc['agwu']}"} if cc else {}),
        "ExOneWins": f"{wins}",
        "ExOneComparisons": f"{total}",
        "ExOneRatioMin": f"{min(ratios):.2f}",
        "ExOneRatioMax": f"{max(ratios):.2f}",
        "ExOneBoundMax": f"{bound1:.3f}",
        "ExOneGapStart": f"{gap[0]:.0f}",
        "ExOneGapEnd": f"{gap[-1]:.0f}",
        "ExOneNormP": f"{a1['norm_p']:.3f}",
        "ExOneActive": f"{int(a1['active_rows'])}",
        "ExOneRows": f"{int(a1['total_rows'])}",
        "ExOneKinks": f"{int(a1['kink_at_solution'])}",
        "ExOneBoundNonzero": f"{int(a1['bound_active_nonzero_F'])}",
        "ExOneDualDist": rf"\ensuremath{{{sci(a1['dist_dual'])}}}",
        "ExOneKKT": rf"\ensuremath{{{sci(max(a1['kkt_primal_violation'], 1e-16))}}}",
        "ExOneGap": rf"\ensuremath{{{sci(abs(a1['qvi_gap_min']))}}}",
        "ExOnePseudo": thin(int(a1['pseudo_tested'])),
        "ExTwoRuns": f"{len(r2)}",
        "ExTwoBoundMax": f"{bound2:.3f}",
        "ExTwoNormP": f"{a2['norm_p']:.4f}",
        "ExTwoMeasure": f"{100 * a2['measure_C0_active']:.1f}",
        "ExTwoNuGap": rf"\ensuremath{{{sci(a2['nu_mesh_gap'])}}}",
        "ExTwoDistFine": rf"\ensuremath{{{sci(float(fine['dist_p_h_p']))}}}",
        "ExTwoErrMin": rf"\ensuremath{{{sci(min(errs_e5))}}}",
        "ExTwoErrMax": rf"\ensuremath{{{sci(max(errs_e5))}}}",
        "ExTwoWlsc": f"{a2['wlsc_ratio']:.3f}",
        "ExTwoFamilyDist": rf"\ensuremath{{{sci(float(read('ex2_rescaling_family.csv')[-1]['dist_vk_z_sup']))}}}",
        "ExTwoLipGrowth": rf"\ensuremath{{{sci(a2['lipschitz_growth'])}}}",
        "ExTwoLipStart": f"{float(read('ex2_lipschitz_local.csv')[0]['local_lipschitz_on_s_2s']):.1f}",
        "ExTwoLipEnd": rf"\ensuremath{{{sci(float(read('ex2_lipschitz_local.csv')[-1]['local_lipschitz_on_s_2s']))}}}",
        "ExTwoPseudo": thin(int(a2['pseudo_tested'])),
        "ExTwoNuZero": f"{a2['nu_0']:.6f}",
    }
    return "".join(rf"\newcommand{{\{k}}}{{{v}}}" "\n" for k, v in macros.items())


# ------------------------------------------------------------------------------------------------ figures


def _trace(name: str) -> dict[str, np.ndarray]:
    rows = read(name)
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _style(ax) -> None:
    ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_ex1() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for idx, key in enumerate(("phi", "zero")):
        t = _trace(f"ex1_trace_n{DIMS[0]}_s1_{key}.csv")
        axes[0].loglog(t["evaluations"], t["rel_error"], STYLES[idx], color=SERIES[idx], lw=2, label=LABEL_C[key])
        axes[1].loglog(t["iteration"], t["best_residual"], STYLES[idx], color=SERIES[idx], lw=2,
                       label=rf"$\min_{{n<m}}R_n$, {LABEL_C[key]}")
        axes[1].loglog(t["iteration"], t["bound"], ":", color=SERIES[idx], lw=1.5,
                       label=rf"bound of Theorem 4.2, {LABEL_C[key]}")
    axes[0].set_xlabel("evaluations of the operators $\\mathcal{F}_i$")
    axes[0].set_ylabel(r"$\|x_k-p\|/\|p\|$")
    axes[1].set_xlabel("iteration $m$")
    axes[1].set_ylabel("best residual")
    for ax, tag in zip(axes, ("(a)", "(b)")):
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(tag, loc="left", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_ex1.{ext}", dpi=200)
    plt.close(fig)


def figure_ex2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for idx, M in enumerate(MESHES):
        t = _trace(f"ex2_trace_M{M}_phi.csv")
        axes[0].loglog(t["evaluations"], t["rel_error"], STYLES[idx], color=SERIES[idx], lw=2, label=f"$M={M}$")
    axes[0].set_xlabel("evaluations of the operators $\\mathcal{F}_i$")
    axes[0].set_ylabel(r"$\|x_k-p_h\|/\|p_h\|$, $c=1/\phi$")
    prof = read("ex2_solution_profile.csv")
    t = np.array([float(r["t"]) for r in prof])
    p = np.array([float(r["p"]) for r in prof])
    lo = np.array([float(r["lower"]) for r in prof])
    hi = np.array([float(r["upper"]) for r in prof])
    axes[1].fill_between(t, lo, hi, color="#e8e8e8", lw=0, label=r"$\{x:B_0x-b_0\in C_0\}$")
    axes[1].plot(t, p, color=SERIES[0], lw=2, label="$p$")
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel("$p(t)$")
    for ax, tag in zip(axes, ("(a)", "(b)")):
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(tag, loc="left", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_ex2.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    write("tab_ex1.tex", table_ex1())
    write("tab_ex2.tex", table_ex2())
    write("tab_ex_checks.tex", table_checks())
    write("numbers_examples.tex", numbers())
    figure_ex1()
    figure_ex2()
    if (RESULTS / "ex1_competitors.csv").exists():
        write("tab_ex1_comp.tex", table_ex1_comp())
        figure_ex1_comp()


if __name__ == "__main__":
    main()
