"""Quality measures against the clean signal, in dB."""
from __future__ import annotations

import numpy as np


def snr(x: np.ndarray, clean: np.ndarray) -> float:
    return float(20.0 * np.log10(np.linalg.norm(clean) / np.linalg.norm(x - clean)))


def si_sdr(x: np.ndarray, clean: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio (Le Roux, Wisdom, Erdogan and Hershey, ICASSP 2019)."""
    target = (x @ clean) / (clean @ clean) * clean
    return float(20.0 * np.log10(np.linalg.norm(target) / np.linalg.norm(x - target)))


def snr_on(x: np.ndarray, clean: np.ndarray, mask: np.ndarray) -> float:
    """SNR on the samples selected by `mask` only."""
    return snr(x[mask], clean[mask])
