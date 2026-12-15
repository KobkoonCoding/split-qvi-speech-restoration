"""The prior estimate (the anchor a of Algorithm 1), built from the received data only.

Clipped samples: the recorded (filtered) signal is interpolated through its unclipped received samples, by a cubic
spline or by least-squares autoregressive (AR) interpolation (Janssen, Veldhuis and Vries, IEEE Trans. ASSP 34 (1986)
317-330); the estimate is not moved to the clipping level, so it need not satisfy the clipping constraints. The third
option declips the recorded signal by A-SPADE (spade.py; Kitic, Bertin and Gribonval 2015), with the lost samples
unconstrained.
Lost samples ("speech", default): the recorded estimate is passed through the inverse filter, and each gap together
with the samples after it that still depend on the gap is filled by AR interpolation of the speech signal.
Lost samples ("recorded"): the lost samples of the recorded signal are interpolated together with the clipped ones, and
the result is passed through the inverse filter.
The result is limited to the amplitude bound.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_toeplitz

from . import spade
from .chain import Observation
from .model import AMPLITUDE


@dataclass(frozen=True)
class PriorSpec:
    clipped: str = "ar"  # "ar", "spline" or "spade"; the experiments read their choice from tuning_prior.json
    order: int = 32  # AR order
    context: int = 400  # samples on each side used to fit the AR model
    tolerance: float = 1e-3  # a sample after a gap is filled while the gap affects it by more than this share
    lost: str = "speech"  # "speech" or "recorded": the domain in which the lost samples are interpolated


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def _ar_coefficients(segments: list[np.ndarray], order: int) -> np.ndarray | None:
    r = np.zeros(order + 1)
    for seg in segments:
        if seg.size > order:
            r += np.array([seg[: seg.size - k] @ seg[k:] for k in range(order + 1)])
    if r[0] <= 0.0:
        return None
    r[0] *= 1.0 + 1e-6  # white-noise correction, keeps the Toeplitz system positive definite
    return np.concatenate([[1.0], -solve_toeplitz(r[:order], r[1:])])


def ar_fill(signal: np.ndarray, missing: np.ndarray, order: int, context: int) -> np.ndarray:
    """Fill each run of missing samples by the values that minimize the AR prediction error around it. The AR model
    is fitted to the known samples within `context` samples of the run. The signal is taken as zero before its
    first and after its last sample, so that a run at either end is determined by the prediction error as well."""
    pad = np.zeros(order)
    keep = np.zeros(order, dtype=bool)
    padded = _ar_fill_interior(np.concatenate([pad, signal, pad]), np.concatenate([keep, missing, keep]), order,
                               context)
    return padded[order : order + signal.size]


def _ar_fill_interior(signal: np.ndarray, missing: np.ndarray, order: int, context: int) -> np.ndarray:
    out = signal.copy()
    n = signal.size
    todo = missing.copy()
    for s, e in _runs(missing):
        lo, hi = max(s - context, 0), min(e + context, n)
        good = ~todo[lo:hi]
        coef = _ar_coefficients([out[lo:hi][a:b] for a, b in _runs(good)], order)
        i0, i1 = max(s - order, 0), min(e + order, n)
        rows = i1 - i0 - order
        if coef is None or rows <= 0:
            out[s:e] = 0.0
            todo[s:e] = False
            continue
        mat = np.zeros((rows, i1 - i0))
        for row in range(rows):
            mat[row, row : row + order + 1] = coef[::-1]
        unknown = todo[i0:i1].copy()
        known = np.where(unknown, 0.0, out[i0:i1])
        solution = np.linalg.lstsq(mat[:, unknown], -mat @ known, rcond=None)[0]
        filled = np.zeros(i1 - i0)
        filled[unknown] = solution
        out[s:e] = filled[s - i0 : e - i0]
        todo[s:e] = False
    return out


def gap_tails(obs: Observation, tolerance: float) -> np.ndarray:
    """Lost samples and the samples after each gap whose speech value depends on the gap by more than `tolerance`
    (relative): the inverse filter forgets a sample at the rate |rho|^k."""
    memory = obs.filter.memory(tolerance)
    lost = (~obs.received).astype(np.int64)
    return np.convolve(lost, np.ones(memory, dtype=np.int64))[: lost.size] > 0


def recorded_estimate(obs: Observation, spec: PriorSpec) -> np.ndarray:
    """The recorded signal with its clipped samples interpolated; 0 on the lost samples unless spec.lost == "recorded",
    in which case the lost samples are interpolated as well."""
    clipped = obs.high | obs.low
    fill = clipped | ~obs.received if spec.lost == "recorded" else clipped
    if spec.clipped == "spline":
        out = obs.y.copy()
        idx = np.flatnonzero(obs.unclipped)
        out[fill] = CubicSpline(idx, obs.y[idx])(np.flatnonzero(fill))
    elif spec.clipped == "ar":
        out = ar_fill(obs.y, clipped | ~obs.received, spec.order, spec.context)
    elif spec.clipped == "spade":
        out, _ = spade.declip(obs.y, obs.unclipped, obs.high, obs.low, obs.tau)
    else:
        raise ValueError(f"unknown clipped-sample estimate {spec.clipped!r}")
    if spec.lost != "recorded":
        out[~obs.received] = 0.0
    return out


def anchor(obs: Observation, spec: PriorSpec) -> np.ndarray:
    if spec.lost not in ("speech", "recorded"):
        raise ValueError(f"unknown domain for the lost samples {spec.lost!r}")
    speech = obs.filter.inverse(recorded_estimate(obs, spec))
    if spec.lost == "recorded":
        return np.clip(speech, -AMPLITUDE, AMPLITUDE)
    unknown = gap_tails(obs, spec.tolerance)
    filled = ar_fill(np.where(unknown, 0.0, speech), unknown, spec.order, spec.context)
    return np.clip(filled, -AMPLITUDE, AMPLITUDE)
