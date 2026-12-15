"""A-SPADE, the analysis-sparsity audio declipper of Kitic, Bertin and Gribonval (LVA/ICA 2015), in the setting
evaluated by Zaviska, Rajmic, Ozerov and Rencker (IEEE JSTSP 15 (2021) 5-24). The settings and their sources are in
the cited papers; none was tuned.

The signal is cut into overlapping blocks; each block is multiplied by a Hann window and declipped by A-SPADE with a
twice redundant DFT (a Parseval frame); the blocks are folded back by overlap-add, divided by the sum of the windows.
Samples marked free (for example lost samples) are unconstrained.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpadeSpec:
    window: int = 1488  # 186 ms at 8 kHz (Zaviska et al. 2021, Sec. V-C)
    hop: int = 372  # 75% overlap
    redundancy: int = 2  # twice redundant DFT
    step: int = 1  # s: k grows by s ...
    every: int = 1  # r: ... every r-th iteration
    epsilon: float = 0.1  # stopping threshold on ||A x - z||


@dataclass(frozen=True)
class SpadeReport:
    blocks: int  # blocks that contain clipped samples (the others are left as they are)
    iterations_max: int
    iterations_mean: float
    capped: int  # blocks stopped by the safety cap instead of epsilon (expected 0)


class Frame:
    """The DFT with `size` >= n channels of a length-n block, scaled to a Parseval frame (A^* A = I). Coefficients
    are kept one-sided (bins 0..size/2), so the norm of the full coefficient vector carries weight 2 on the paired
    bins."""

    def __init__(self, n: int, size: int) -> None:
        self.n, self.size = n, size
        self.scale = np.sqrt(size)
        self.weight = np.full(size // 2 + 1, 2.0)
        self.weight[0] = 1.0
        if size % 2 == 0:
            self.weight[-1] = 1.0

    def analysis(self, x: np.ndarray) -> np.ndarray:
        return np.fft.rfft(x, n=self.size) / self.scale

    def synthesis(self, c: np.ndarray) -> np.ndarray:
        return np.fft.irfft(c, n=self.size)[: self.n] * self.scale

    def norm(self, c: np.ndarray) -> float:
        return float(np.sqrt(self.weight @ (c.real**2 + c.imag**2)))


def hard_threshold(c: np.ndarray, k: int) -> np.ndarray:
    """Keep the k one-sided bins of largest magnitude (each with its conjugate partner), zero the rest."""
    if k >= c.size:
        return c.copy()
    out = np.zeros_like(c)
    keep = np.argpartition(np.abs(c), c.size - k)[c.size - k :]
    out[keep] = c[keep]
    return out


def aspade_block(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, spec: SpadeSpec) -> tuple[np.ndarray, int, bool]:
    """A-SPADE (Kitic et al. 2015, Alg. 2) on one block with consistency set {lower <= x <= upper}. Returns the
    declipped block, the number of iterations and whether the safety cap (their Lemma 1) stopped it."""
    frame = Frame(y.size, spec.redundancy * y.size)
    cap = int(np.ceil(frame.weight.size * spec.every / spec.step + 1))
    x = y.copy()
    ax = frame.analysis(x)
    u = np.zeros_like(ax)
    k = spec.step
    for i in range(1, cap + 1):
        z = hard_threshold(ax + u, k)
        x = np.clip(frame.synthesis(z - u), lower, upper)
        ax = frame.analysis(x)
        residual = ax - z
        if frame.norm(residual) <= spec.epsilon:
            return x, i, False
        u = u + residual
        if (i + 1) % spec.every == 0:
            k += spec.step
    return x, cap, True


def _scaled(window: np.ndarray, bound: np.ndarray) -> np.ndarray:
    """Bounds of the windowed block: g * bound, with infinite bounds kept infinite (also where g = 0)."""
    return np.where(np.isfinite(bound), window * np.where(np.isfinite(bound), bound, 0.0), bound)


def declip(y: np.ndarray, reliable: np.ndarray, high: np.ndarray, low: np.ndarray, tau: float,
           spec: SpadeSpec = SpadeSpec()) -> tuple[np.ndarray, SpadeReport]:
    """Declip `y` (clipped at +-tau on `high` / `low`; equal to the signal on `reliable`; other samples free)."""
    if spec.window % spec.hop != 0:
        raise ValueError("the hop must divide the window length")
    m, w, a = y.size, spec.window, spec.hop
    pad = w - a
    total = pad + m + pad
    total += (-(total - w)) % a  # whole number of hops
    window = np.hanning(w + 1)[:w]  # periodic Hann
    lower_full = np.full(total, -np.inf)
    upper_full = np.full(total, np.inf)
    signal = np.zeros(total)
    sl = slice(pad, pad + m)
    signal[sl] = np.where(reliable, y, 0.0)
    lower_full[:pad] = upper_full[:pad] = 0.0  # padding is known to be zero
    lower_full[pad + m :] = upper_full[pad + m :] = 0.0
    lo, hi = np.full(m, -np.inf), np.full(m, np.inf)
    lo[reliable], hi[reliable] = y[reliable], y[reliable]
    lo[high] = tau
    hi[low] = -tau
    lower_full[sl], upper_full[sl] = lo, hi
    clipped = np.zeros(total, dtype=bool)
    clipped[sl] = high | low

    out = np.zeros(total)
    norm = np.zeros(total)
    counts, capped = [], 0
    for start in range(0, total - w + 1, a):
        idx = slice(start, start + w)
        norm[idx] += window
        if not clipped[idx].any():
            out[idx] += window * signal[idx]
            continue
        block, iters, hit = aspade_block(window * signal[idx], _scaled(window, lower_full[idx]),
                                         _scaled(window, upper_full[idx]), spec)
        out[idx] += block
        counts.append(iters)
        capped += int(hit)
    result = out[sl] / norm[sl]
    report = SpadeReport(len(counts), max(counts, default=0), float(np.mean(counts)) if counts else 0.0, capped)
    return result, report
