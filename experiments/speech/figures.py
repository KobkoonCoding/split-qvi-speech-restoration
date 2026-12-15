"""Figures of the speech section, from results/speech/cache and the CSV files.

fig_speech_conv.pdf: ||x_n - p|| / ||a - p|| against operator evaluations, c = 1/phi and c = 0, every instance.
fig_speech_rate.pdf: best residual min_{n<m} R_n and the bound of Theorem 4.2 (one instance), and their ratio (all).
fig_speech_wave.pdf: waveform excerpts with lost and clipped samples.
fig_speech_spec.pdf: spectrograms of the clean, observed and restored signals.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

from common import CACHE, LEVELS, RESULTS, instances, load  # noqa: E402

FIGS = RESULTS / "figures"
STYLE = {"golden": ("C0", "-", r"$c=1/\phi$"), "none": ("C3", "--", r"$c=0$")}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "figure.dpi": 150})


def label(inst) -> str:
    return f"{'male' if inst.recording.sex == 'M' else 'female'} {inst.recording.speaker}, {inst.level}"


def convergence() -> None:
    insts = instances("evaluation")
    fig, axes = plt.subplots(len(LEVELS), len(insts) // len(LEVELS), figsize=(7.2, 4.6), sharex=True, sharey=True)
    speakers = list(dict.fromkeys(i.recording.speaker for i in insts))
    for inst in insts:
        row, col = list(LEVELS).index(inst.level), speakers.index(inst.recording.speaker)
        ax = axes[row, col]
        for mode, (color, ls, name) in STYLE.items():
            curve = np.load(CACHE / f"curve_{mode}_{inst.name}.npz")
            ax.loglog(curve["calls"], curve["err"], color=color, ls=ls, lw=1, label=name)
        ax.set_title(f"({'abcdefgh'[row * len(speakers) + col]}) {label(inst)}")
        ax.grid(True, which="major", lw=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("operator evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\|x_n-p\|/\|a-p\|$")
    axes[0, 0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_speech_conv.pdf")
    plt.close(fig)


def rate() -> None:
    insts = instances("evaluation")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    first = insts[0]
    curve = np.load(CACHE / f"curve_golden_{first.name}.npz")
    m = np.arange(1, curve["residual"].size + 1)
    left.loglog(m, np.minimum.accumulate(curve["residual"]), color="C0", lw=1, label=r"$\min_{n<m}R_n$")
    left.loglog(m, curve["bound"], color="k", ls=":", lw=1, label="bound")
    left.set_xlabel("$m$")
    left.set_ylabel("best residual")
    left.set_title(f"(a) {label(first)}")
    left.legend(loc="lower left")
    for inst in insts:
        for mode, (color, ls, _) in STYLE.items():
            c = np.load(CACHE / f"curve_{mode}_{inst.name}.npz")
            right.loglog(m, np.minimum.accumulate(c["residual"]) / c["bound"], color=color, ls=ls, lw=0.7)
    right.set_xlabel("$m$")
    right.set_ylabel("ratio to the bound")
    right.set_title(r"(b) all runs")
    right.plot([], [], color="C0", label=STYLE["golden"][2])
    right.plot([], [], color="C3", ls="--", label=STYLE["none"][2])
    right.legend(loc="lower left")
    for ax in (left, right):
        ax.grid(True, which="major", lw=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_speech_rate.pdf")
    plt.close(fig)


def excerpt_start(obs, width: int) -> int:
    """Start of the window of `width` samples that holds a whole lost packet and the most clipped samples."""
    lost = ~obs.received
    clipped = (obs.high | obs.low).astype(float)
    score = np.convolve(clipped, np.ones(width), "valid") + 1000 * (np.convolve(lost, np.ones(width), "valid") >= obs.spec.packet)
    return int(np.argmax(score))


def waveforms() -> None:
    chosen = [next(i for i in instances("evaluation") if i.level == "severe" and i.recording.sex == s) for s in "MF"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2))
    for ax, inst, tag in zip(axes, chosen, "ab", strict=True):
        loaded = load(inst)
        sig = np.load(CACHE / f"signals_{inst.name}.npz")
        interleaved = loaded.obs.spec.packet == 1
        width = 240 if interleaved else 480
        s = excerpt_start(loaded.obs, width)
        t = np.arange(s, s + width) / 8.0  # ms
        peak = np.max(np.abs(sig["clean"][s:s + width]))
        if interleaved:
            lost = np.flatnonzero(~loaded.obs.received[s : s + width])
            ax.plot(t[lost], np.full(lost.size, 0.97 * peak), "|", color="0.5", ms=4, label="lost sample")
        else:
            for start, stop in _runs(~loaded.obs.received[s : s + width]):
                ax.axvspan(t[start], t[stop - 1], color="0.88", lw=0)
        clipped = np.flatnonzero((loaded.obs.high | loaded.obs.low)[s : s + width])
        ax.plot(t[clipped], np.full(clipped.size, -0.97 * peak), "|", color="C1", ms=4, label="clipped sample")
        ax.plot(t, sig["clean"][s:s + width], color="k", lw=1.2, label="clean")
        ax.plot(t, sig["observed"][s:s + width], color="C3", lw=0.8, label="observed")
        ax.plot(t, sig["prior"][s:s + width], color="C2", lw=0.8, ls="--", label="prior $a$")
        ax.plot(t, sig["restored"][s:s + width], color="C0", lw=1.0, label="restored $p$")
        ax.set_title(f"({tag}) {label(inst)}")
        ax.set_xlabel("time (ms)")
    handles, names = axes[0].get_legend_handles_labels()
    if load(chosen[0]).obs.spec.packet > 1:
        handles.append(plt.Rectangle((0, 0), 1, 1, color="0.88"))
        names.append("lost packet")
    fig.legend(handles, names, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGS / "fig_speech_wave.pdf")
    plt.close(fig)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def spectrograms() -> None:
    """0.6 s of the severe female problem around the run of lost samples that holds the most speech energy. With
    packets longer than one sample the lost packets are boxed in every panel (a 16 ms analysis window resolves 20 ms
    gaps); with interleaving (isolated lost samples) no boxes are drawn."""
    inst = next(i for i in instances("evaluation") if i.level == "severe" and i.recording.sex == "F")
    sig = np.load(CACHE / f"signals_{inst.name}.npz")
    lost_all = ~load(inst).obs.received
    start, stop = max(_runs(lost_all), key=lambda r: float(np.sum(sig["clean"][r[0]:r[1]] ** 2)))
    s = max(0, start - int(0.25 * 8000))
    n = int(0.6 * 8000)
    lost = lost_all[s:s + n]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, (key, name), tag in zip(axes, (("clean", "clean"), ("observed", "observed"), ("restored", "restored $p$")),
                                    "abc", strict=True):
        f, t, power = spectrogram(sig[key][s:s + n], fs=8000, nperseg=128, noverlap=120)
        ax.pcolormesh(t, f / 1000, 10 * np.log10(power + 1e-12), shading="gouraud", cmap="magma", vmin=-110,
                      vmax=-30, rasterized=True)
        ax.set_title(f"({tag}) {name}")
        ax.set_xlabel("time (s)")
        for a, b in _runs(lost) if load(inst).obs.spec.packet > 1 else []:
            ax.add_patch(plt.Rectangle((a / 8000, 0.03), (b - a) / 8000, 3.94, fill=False, ec="w", lw=1.2, ls="--"))
        ax.set_ylim(0, 4)
    axes[0].set_ylabel("frequency (kHz)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_speech_spec.pdf", dpi=200)
    plt.close(fig)


METHOD_STYLE = (("golden", "C0", "-", "Algorithm 1"), ("thuy_toan", "C1", "--", "TT"), ("alakoya_mann", "C2", "-.", "AM1"),
                ("alakoya_tseng", "C3", ":", "AM2"), ("agwu", "C4", (0, (5, 1, 1, 1)), "ASU"))
CAP = 50_000


def competitors() -> None:
    """Error against operator evaluations for Algorithm 1 and the four published methods, up to the cap."""
    insts = instances("evaluation")
    if not all((CACHE / f"curve_{m}_{i.name}.npz").exists() for i in insts for m, *_ in METHOD_STYLE):
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for k, (ax, inst) in enumerate(zip(axes.ravel(), insts, strict=True)):
        for method, color, ls, name in METHOD_STYLE:
            c = np.load(CACHE / f"curve_{method}_{inst.name}.npz")
            keep = c["calls"] <= CAP
            ax.loglog(c["calls"][keep], c["err"][keep], color=color, ls=ls, lw=1, label=name)
        ax.axhline(1e-3, color="k", lw=0.7, ls=(0, (8, 4)))
        ax.set_title(f"({'abcd'[k]}) {label(inst)}")
        ax.grid(True, which="major", lw=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("operator evaluations")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\|x_n-p\|/\|a-p\|$")
    axes[0, 0].legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_speech_comp.pdf")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    convergence()
    rate()
    waveforms()
    spectrograms()
    competitors()


if __name__ == "__main__":
    main()
