"""Shared setup of the speech experiments: problem instances, fixed settings and file locations.

An instance is one recording under one degradation level. The evaluation instances use the evaluation recordings; the
tuning instances use the tuning recordings (other speakers), on which every tuned value was chosen.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402


def _lower_priority() -> None:
    """Run this process (and so every worker, which imports this module) at below-normal priority on Windows."""
    if sys.platform == "win32":
        import ctypes

        below_normal = 0x00004000
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), below_normal)


_lower_priority()

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqvi import GOLDEN, Params  # noqa: E402
from sqvi.speech import chain, data, model, prior, reference  # noqa: E402

RESULTS = ROOT / "results" / "speech"
CACHE = RESULTS / "cache"
LISTENING = ROOT / "listening"

WORKERS = int(os.environ.get("SPEECH_WORKERS", "4"))  # worker processes per pool (machine is shared)
BETA = 0.5  # recording channel (x_i + beta x_{i-1}) / (1 + beta)
LEVELS = {"moderate": (0.02, 0.20), "severe": (0.05, 0.30)}  # (clip share, loss share); chosen in pilot_levels.py
PACKET = 1  # interleaving: each lost packet removes isolated samples (Perkins, Hodson and Hardman 1998)
CHOICE_FILE = RESULTS / "tuning_choice.json"
PRIOR_FILE = RESULTS / "tuning_prior.json"
PRIOR_VARIANTS = [prior.PriorSpec(clipped=k, order=o, lost=d) for k in ("spline", "ar") for o in (16, 32)
                  for d in ("speech", "recorded")]


@dataclass(frozen=True)
class Instance:
    recording: data.Recording
    level: str

    @property
    def name(self) -> str:
        return f"{self.recording.speaker}_{self.level}"

    @property
    def seed(self) -> int:
        return zlib.crc32(self.name.encode())

    def spec(self) -> chain.ChainSpec:
        clip, loss = LEVELS[self.level]
        return chain.ChainSpec(filter=chain.Filter.two_tap(BETA), clip_share=clip, loss_share=loss, packet=PACKET)


@dataclass(frozen=True)
class Loaded:
    instance: Instance
    clean: np.ndarray
    obs: chain.Observation
    anchor: np.ndarray


def instances(role: str) -> list[Instance]:
    return [Instance(r, level) for r in data.recordings() if r.role == role for level in LEVELS]


def prior_spec() -> prior.PriorSpec:
    """The prior estimate chosen by tune.py (stage 1) on the tuning recordings."""
    values = json.loads(PRIOR_FILE.read_text(encoding="utf8"))
    return prior.PriorSpec(clipped=values["clipped"], order=values["order"], lost=values.get("lost", "speech"))


def load(instance: Instance, spec: prior.PriorSpec | None = None) -> Loaded:
    clean = data.load(instance.recording.path)
    obs = chain.record(clean, instance.spec(), np.random.default_rng(instance.seed))
    return Loaded(instance, clean, obs, prior.anchor(obs, spec or prior_spec()))


def scale_of(obs: chain.Observation, factor: float) -> float:
    """Scale s of the Student t score: `factor` times the norm of the received unclipped data."""
    return factor * float(np.linalg.norm(obs.y[obs.unclipped]))


def chosen() -> tuple[Params, float]:
    """Algorithm 1 parameters and the Student t factor chosen by tune.py."""
    values = json.loads(CHOICE_FILE.read_text(encoding="utf8"))
    params = Params(lam_bar=values["lam_bar"], sigma=values["sigma"], delta=values["delta"], averaging=1 / GOLDEN)
    return params, values["scale_factor"]


def problem(loaded: Loaded, scale_factor: float) -> model.Problem:
    return model.build(loaded.obs, scale_of(loaded.obs, scale_factor))


def _reference_key(loaded: Loaded) -> str:
    """Hash of everything that determines P_Omega(anchor): anchor, constraint data and solver settings."""
    cons = reference.constraints(loaded.obs)
    digest = hashlib.sha1(loaded.anchor.tobytes())
    for part in (cons.eq_matrix, cons.ineq_matrix):
        for arr in (part.data, part.indices, part.indptr):
            digest.update(np.ascontiguousarray(arr).tobytes())
    digest.update(cons.eq_rhs.tobytes())
    digest.update(cons.ineq_rhs.tobytes())
    digest.update(reference.SOLVER_SETTINGS.encode())
    return digest.hexdigest()[:16]


def reference_point(loaded: Loaded) -> np.ndarray:
    """P_Omega(anchor) by Clarabel, cached under a hash of its inputs (anchor, constraints, solver settings). The solver
    status is stored next to it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    stem = CACHE / f"p_clarabel_{loaded.instance.name}_{_reference_key(loaded)}"
    if stem.with_suffix(".npy").exists():
        return np.load(stem.with_suffix(".npy"))
    p, status = reference.closest_with_status(loaded.obs, loaded.anchor)
    tmp = stem.with_name(stem.name + "_tmp.npy")
    np.save(tmp, p)
    tmp.replace(stem.with_suffix(".npy"))
    stem.with_suffix(".status").write_text(status, encoding="utf8")
    return p


def reference_status(loaded: Loaded) -> str:
    path = CACHE / f"p_clarabel_{loaded.instance.name}_{_reference_key(loaded)}.status"
    return path.read_text(encoding="utf8") if path.exists() else "unknown"


def rate_bound(params: Params, lip: float, distance: float, m: np.ndarray) -> np.ndarray:
    """Right side of Theorem 4.2 with the anchor (||p|| replaced by ||p - a||), for averaging c: 1/(1-c) replaces
    phi^2 (the two agree at c = 1/phi; the proof holds for every c in [0, 1))."""
    factor = 1.0 / (1.0 - params.averaging)
    return factor * (1 + params.sigma) * lip * distance / ((1 - params.sigma) * np.sqrt(m))
