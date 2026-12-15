"""The recording chain: a known first-order filter, hard clipping of the filtered signal, then packets of the recorded
signal are lost in transmission.

The filter is B = g (I - rho S) with (S x)_i = x_{i-1} and (S x)_0 = 0, so (B x)_i = g (x_i - rho x_{i-1}).
Pre-emphasis is g = 1, rho = alpha > 0. A two-tap low-pass channel (x_i + beta x_{i-1}) / (1 + beta) is
g = 1 / (1 + beta), rho = -beta. In the paper's notation B_0 = I - D_0 with D_0 = (1 - g) I + g rho S.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class Filter:
    gain: float
    rho: float

    @staticmethod
    def pre_emphasis(alpha: float) -> "Filter":
        return Filter(1.0, alpha)

    @staticmethod
    def two_tap(beta: float) -> "Filter":
        return Filter(1.0 / (1.0 + beta), -beta)

    def apply(self, x: np.ndarray) -> np.ndarray:
        v = x.copy()
        v[1:] -= self.rho * x[:-1]
        return self.gain * v

    def adjoint(self, v: np.ndarray) -> np.ndarray:
        u = v.copy()
        u[:-1] -= self.rho * v[1:]
        return self.gain * u

    def inverse(self, v: np.ndarray) -> np.ndarray:
        """B^{-1} v, the recursion x_i = v_i / g + rho x_{i-1}."""
        return lfilter([1.0 / self.gain], [1.0, -self.rho], v)

    def norm_bound(self) -> float:
        """||B|| <= g (1 + |rho|)."""
        return self.gain * (1.0 + abs(self.rho))

    def memory(self, tolerance: float) -> int:
        """Smallest K with |rho|^K <= tolerance: how long one sample of B x affects B^{-1}."""
        return int(np.ceil(np.log(tolerance) / np.log(abs(self.rho))))


@dataclass(frozen=True)
class ChainSpec:
    filter: Filter = Filter.two_tap(0.5)
    clip_share: float = 0.05  # share of the samples of B x_true that the clipper changes
    loss_share: float = 0.10  # share of the packets that are lost
    packet: int = 160  # samples per packet (20 ms at 8 kHz)


@dataclass(frozen=True)
class Observation:
    """What the receiver has. `y` is the recorded signal on the received samples and 0 on the lost ones."""

    y: np.ndarray
    received: np.ndarray  # bool
    high: np.ndarray  # bool, received and clipped at +tau
    low: np.ndarray  # bool, received and clipped at -tau
    tau: float
    spec: ChainSpec

    @property
    def unclipped(self) -> np.ndarray:
        return self.received & ~self.high & ~self.low

    @property
    def filter(self) -> Filter:
        return self.spec.filter


def received_mask(m: int, packet: int, loss_share: float, rng: np.random.Generator) -> np.ndarray:
    """round(loss_share * packets) packets, chosen uniformly at random, are lost."""
    packets = -(-m // packet)
    lost = rng.choice(packets, size=round(loss_share * packets), replace=False)
    keep = np.ones(packets, dtype=bool)
    keep[lost] = False
    return np.repeat(keep, packet)[:m]


def record(x_true: np.ndarray, spec: ChainSpec, rng: np.random.Generator) -> Observation:
    v = spec.filter.apply(x_true)
    tau = float(np.quantile(np.abs(v), 1.0 - spec.clip_share)) if spec.clip_share > 0 else float(np.max(np.abs(v)))
    clipped = np.clip(v, -tau, tau)
    received = received_mask(x_true.size, spec.packet, spec.loss_share, rng)
    return Observation(
        y=np.where(received, clipped, 0.0),
        received=received,
        high=received & (v > tau),
        low=received & (v < -tau),
        tau=tau,
        spec=spec,
    )


def observed_playback(obs: Observation) -> np.ndarray:
    """What a receiver plays without restoration: the inverse filter of the received recording, zeros in the gaps."""
    return np.clip(obs.filter.inverse(obs.y), -1.0, 1.0)
