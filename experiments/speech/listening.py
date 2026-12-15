"""Listening page for the four evaluation problems: WAV files (8 kHz, 16 bit) of the clean, observed, prior
(autoregressive) and restored signals (Algorithm 1's limit P_Omega(a) from that prior), and
listening/site/index.html with one section per problem (anchors male-moderate, male-severe, female-moderate, female-severe,
which the paper's \\playlink commands point to). Speech from LibriSpeech test-clean, CC BY 4.0 (Panayotov et al. 2015).

Run: python -X utf8 listening.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from common import LISTENING, WORKERS, instances, load, reference_point
from sqvi.speech import chain

SITE = LISTENING / "site"
KINDS = (("clean", "Clean"), ("observed", "Observed (no restoration)"), ("prior", "Prior estimate"),
         ("restored", "Restored by Algorithm 1"))


def _write(index: int) -> tuple[str, str, str]:
    inst = instances("evaluation")[index]
    loaded = load(inst)
    signals = {"clean": loaded.clean, "observed": chain.observed_playback(loaded.obs), "prior": loaded.anchor,
               "restored": reference_point(loaded)}
    sex = "male" if inst.recording.sex == "M" else "female"
    anchor = f"{sex}-{inst.level}"
    for key, sig in signals.items():
        sf.write(SITE / f"{anchor}_{key}.wav", np.clip(np.nan_to_num(sig), -1, 1), 8000, subtype="PCM_16")
    return anchor, f"{sex} speaker {inst.recording.speaker}", inst.level


def main() -> None:
    SITE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = sorted(pool.map(_write, range(len(instances("evaluation")))), key=lambda r: (r[0].split("-")[0] != "male", r[2]))
    sections = []
    for anchor, who, level in rows:
        players = "".join(f"<tr><td>{label}</td><td><audio controls preload='none' src='{anchor}_{key}.wav'></audio></td></tr>"
                          for key, label in KINDS)
        sections.append(f"<section id='{anchor}'><h2>{who.capitalize()}, {level} level</h2><table>{players}</table></section>")
    html = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Speech restoration: listening examples</title>"
            "<style>body{font-family:sans-serif;max-width:820px;margin:2em auto;padding:0 1em}td{padding:4px 12px}"
            "section{margin-bottom:2em}</style></head><body>"
            "<h1>Speech restoration with a golden ratio hybrid projection algorithm: listening examples</h1>"
            "<p>Speech from the LibriSpeech test-clean corpus (CC BY 4.0), resampled to 8 kHz, passed through a two-tap "
            "channel, clipped, and sent in interleaved packets, so that lost packets remove isolated samples. Moderate "
            "level: 2% of the samples of the channel output clipped and 20% of the samples lost; severe level: 5% and "
            "30%.</p>" + "".join(sections) + "</body></html>")
    (SITE / "index.html").write_text(html, encoding="utf8")
    print(f"wrote {SITE} with {len(rows)} problems")


if __name__ == "__main__":
    main()
