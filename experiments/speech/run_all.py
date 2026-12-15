"""Regenerate every speech result from the data: python -X utf8 run_all.py [--with-competitors]
(from experiments/speech).

Order: tune (prior, then Algorithm 1), convergence and reference check, quality, [competitors], tables, figures, WAV
files. The competitor step runs only with --with-competitors. About one hour
on 14 cores without it.
"""
from __future__ import annotations

import sys

import competitors
import convergence
import figures
import listening
import quality
import tables
import tune

if __name__ == "__main__":
    steps = [tune, convergence, quality] + ([competitors] if "--with-competitors" in sys.argv else [])
    for step in (*steps, tables, figures, listening):
        print(f"step {step.__name__}", file=sys.stderr, flush=True)
        step.main()
    print("all steps done", file=sys.stderr, flush=True)
