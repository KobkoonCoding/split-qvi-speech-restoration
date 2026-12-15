"""Speech recordings for the voice restoration test: LibriSpeech test-clean (CC BY 4.0; Panayotov, Chen, Povey and
Khudanpur, ICASSP 2015), resampled from 16 kHz to 8 kHz and scaled to the peak value 0.95.

Speakers used in the authors' earlier papers are excluded.
Of the remaining speakers of each sex, in ascending reader id, the first two are the evaluation candidates and the
third is the tuning speaker. From each speaker we take the first utterance (by file name) that lasts 8 s to 13 s. Of the
two candidates of each sex, the one with the shorter utterance is reported (one male and one female voice, as in the
group's earlier papers); this rule uses only the file lengths.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# The corpus location; override with the environment variable LIBRISPEECH_ROOT (folder that holds test-clean).
ROOT = Path(os.environ.get("LIBRISPEECH_ROOT", Path(__file__).resolve().parents[2] / "data" / "LibriSpeech"))
SUBSET = "test-clean"
SOURCE_RATE, RATE = 16000, 8000
PEAK = 0.95
MIN_SECONDS, MAX_SECONDS = 8.0, 13.0
EVALUATION_PER_SEX, TUNING_PER_SEX = 2, 1
# Speakers used in the authors' earlier papers.
EXCLUDED = frozenset({
    "251", "2412", "61", "121", "237", "260", "672", "908", "1089", "1188", "1221", "1284", "1320", "1580", "1995",
    "2094", "2300", "2961", "4507", "7021",
})


@dataclass(frozen=True)
class Recording:
    role: str  # "evaluation" or "tuning"
    sex: str  # "M" or "F"
    speaker: str
    utterance: str
    path: Path


def speakers_by_sex(root: Path = ROOT) -> dict[str, list[str]]:
    """Reader ids of the test-clean subset per sex, ascending, without the excluded speakers."""
    table: dict[str, list[int]] = {"M": [], "F": []}
    for line in (root / "SPEAKERS.TXT").read_text(encoding="utf8").splitlines():
        if line.startswith(";") or not line.strip():
            continue
        ident, sex, subset, *_ = (field.strip() for field in line.split("|"))
        if subset == SUBSET and sex in table and ident not in EXCLUDED and (root / SUBSET / ident).is_dir():
            table[sex].append(int(ident))
    return {sex: [str(i) for i in sorted(ids)] for sex, ids in table.items()}


def first_utterance(speaker: str, root: Path = ROOT) -> Path:
    files = sorted((root / SUBSET / speaker).rglob("*.flac"), key=lambda p: p.name)
    for path in files:
        if MIN_SECONDS <= sf.info(path).duration <= MAX_SECONDS:
            return path
    raise ValueError(f"speaker {speaker} has no utterance of {MIN_SECONDS}-{MAX_SECONDS} s")


# The result of `derive_recordings` on the full test-clean subset (role, sex, speaker, utterance). Pinned so that a copy
# of the corpus with only these four speakers (for example on a compute cluster) gives the same recordings.
PINNED = (
    ("evaluation", "M", "2830", "2830-3979-0003"),
    ("evaluation", "F", "3575", "3575-170457-0000"),
    ("tuning", "M", "5105", "5105-28233-0002"),
    ("tuning", "F", "3729", "3729-6852-0000"),
)


def recordings(root: Path = ROOT) -> list[Recording]:
    """The pinned recordings: evaluation (male, then female), then tuning."""
    out = []
    for role, sex, speaker, utterance in PINNED:
        chapter = utterance.split("-")[1]
        out.append(Recording(role, sex, speaker, utterance, root / SUBSET / speaker / chapter / f"{utterance}.flac"))
    return out


def derive_recordings(root: Path = ROOT) -> list[Recording]:
    """The selection rule of the module docstring applied to the full corpus (evaluation first, then tuning)."""
    table = speakers_by_sex(root)
    out: list[Recording] = []
    for sex in ("M", "F"):
        candidates = [(sp, first_utterance(sp, root)) for sp in table[sex][:EVALUATION_PER_SEX]]
        speaker, path = min(candidates, key=lambda c: sf.info(c[1]).frames)
        out.append(Recording("evaluation", sex, speaker, path.stem, path))
    for sex in ("M", "F"):
        for speaker in table[sex][EVALUATION_PER_SEX : EVALUATION_PER_SEX + TUNING_PER_SEX]:
            path = first_utterance(speaker, root)
            out.append(Recording("tuning", sex, speaker, path.stem, path))
    return out


def load(path: Path) -> np.ndarray:
    raw, rate = sf.read(path, dtype="float64")
    if rate != SOURCE_RATE:
        raise ValueError(f"{path} has rate {rate}, expected {SOURCE_RATE}")
    low = resample_poly(raw, RATE, SOURCE_RATE)
    return PEAK * low / np.max(np.abs(low))
