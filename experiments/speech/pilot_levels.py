"""Choice of the degradation levels on the tuning recordings only: python -X utf8 pilot_levels.py [1|2]
(from experiments/speech). Stage 1 uses the prior estimate chosen by tune.py; stage 2 also varies the prior estimate.

For each clip share, loss share and packet length of GRID, and each tuning recording, it records the input SDR of the
clipping alone (SDR of the clipped channel output against the channel output), and the SNR of the observed playback,
of the prior estimate a and of the consistent restoration p = P_Omega(a) against the clean signal. Packet length 1
is interleaving (each lost packet removes isolated samples). Writes results/speech/pilot_levels[_2].csv.
"""
from __future__ import annotations

import csv
import itertools
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import BETA, PRIOR_FILE, RESULTS, WORKERS, prior_spec
from sqvi.speech import chain, data, metrics, prior, reference

CLIP_SHARES = (0.10, 0.20, 0.30, 0.40)
LOSS_SHARES = (0.10, 0.20, 0.30)
PACKETS = (160, 1)
PRIORS_2 = (("ar", "speech"), ("ar", "recorded"), ("spline", "recorded"), ("spade", "recorded"))
STAGES = {
    "1": (list(itertools.product(CLIP_SHARES, LOSS_SHARES, PACKETS, [None])), RESULTS / "pilot_levels.csv"),
    "2": (list(itertools.product((0.02, 0.05, 0.10), (0.10, 0.20, 0.30, 0.40), PACKETS, PRIORS_2)),
          RESULTS / "pilot_levels_2.csv"),
}


def _sdr(reference_signal: np.ndarray, signal: np.ndarray) -> float:
    return float(20 * np.log10(np.linalg.norm(reference_signal) / np.linalg.norm(reference_signal - signal)))


def row(job: tuple[int, tuple[float, float, int, tuple[str, str] | None]]) -> dict:
    index, (clip, loss, packet, variant) = job
    recording = [r for r in data.recordings() if r.role == "tuning"][index]
    clean = data.load(recording.path)
    spec = chain.ChainSpec(filter=chain.Filter.two_tap(BETA), clip_share=clip, loss_share=loss, packet=packet)
    obs = chain.record(clean, spec, np.random.default_rng(zlib.crc32(f"{recording.speaker}_{clip}_{loss}_{packet}".encode())))
    channel = spec.filter.apply(clean)
    spec_prior = prior_spec() if variant is None else prior.PriorSpec(clipped=variant[0], order=32, lost=variant[1])
    anchor = prior.anchor(obs, spec_prior)
    p, status = reference.closest_with_status(obs, anchor)
    observed = chain.observed_playback(obs)
    return {
        "speaker": recording.speaker,
        "clip_share": clip,
        "loss_share": loss,
        "packet": packet,
        "prior": f"{spec_prior.clipped}-{spec_prior.lost}",
        "input_sdr_clipping": round(_sdr(channel, np.clip(channel, -obs.tau, obs.tau)), 2),
        "snr_observed": round(metrics.snr(observed, clean), 2),
        "snr_prior": round(metrics.snr(anchor, clean), 2),
        "snr_p": round(metrics.snr(p, clean), 2),
        "gain_p_over_observed": round(metrics.snr(p, clean) - metrics.snr(observed, clean), 2),
        "status": status,
    }


def main(stage: str) -> None:
    grid, out = STAGES[stage]
    print(f"stage {stage}; chosen prior {PRIOR_FILE.read_text(encoding='utf8').strip()}", flush=True)
    jobs = [(i, g) for g in grid for i in range(2)]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(row, jobs))
    with out.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
