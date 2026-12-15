# split-qvi-speech-restoration

Code and stored results for the numerical experiments of the paper

> Vahid Darvish, Kobkoon Janngam and Suthep Suantai, *A Self-Adaptive Golden Ratio Hybrid Projection Algorithm for Split Quasi-Variational Inequalities with Multiple Output Sets and Non-Lipschitz Pseudomonotone Operators*.

**Archived code:** <https://doi.org/10.5281/zenodo.25220861>

**Listening examples:** <https://kobkooncoding.github.io/split-qvi-speech-restoration/>

## Contents

| Path | Content |
|---|---|
| `sqvi/core.py` | Algorithm 1 (golden ratio averaging, backtracking, hybrid projection) and the count of operator evaluations |
| `sqvi/competitors/` | the four compared methods (TT, AM1, AM2, ASU) with the parameter values of their papers |
| `sqvi/speech/` | the speech restoration problem of Section 7.3: recording chain, model, prior estimate, reference solutions |
| `experiments/examples/` | the two general examples of Section 7.2 and their runs |
| `experiments/speech/` | the speech experiment of Section 7.3 |
| `experiments/competitors/` | the parameter table of Section 7.1 |
| `tests/` | tests of the algorithms, the examples and the speech model |
| `data/` | the four LibriSpeech recordings used (two tested, two used to choose the parameters) |
| `results/` | the results, tables and figures used in the paper |
| `docs/` | the web page with the listening examples |

## Tables and figures of the paper

| Paper | Produced by | File |
|---|---|---|
| Table 1 | `python -m experiments.competitors.make_param_table` | `results/competitors/tab_params.tex` |
| Table 2, Fig. 1 | `python -m experiments.examples.general_runs` then `python -m experiments.examples.general_report` | `results/examples/tab_general.tex`, `fig_general.pdf` |
| Numbers in the text of Section 7.2 | `python -m experiments.examples.runs` then `python -m experiments.examples.report` | `results/examples/numbers_examples.tex` |
| Table 3 | in `experiments/speech`: `python convergence.py`, `python competitors.py`, `python tables_methods.py` | `results/speech/tab_speech_methods.tex` |
| Fig. 2 | in `experiments/speech`: `python figures.py` | `results/speech/figures/fig_speech_comp.pdf` |
| Table 4 | in `experiments/speech`: `python priors.py evaluation`, `python tables.py` | `results/speech/tab_speech_snr.tex` |
| Numbers in the text of Section 7.3 | in `experiments/speech`: `python tables.py` | `results/speech/numbers_speech*.tex` |
| Fig. 3 | in `experiments/speech`: `python figures.py` | `results/speech/figures/fig_speech_wave.pdf` |
| Listening page | in `experiments/speech`: `python listening.py` (WAV files) | `docs/` |

The parameters of Algorithm 1 for speech were chosen by `experiments/speech/tune.py` on the two tuning recordings.

## Reproducing the paper

Install the packages and run the commands from the main folder of the repository.

```
pip install -r requirements.txt
python -m pytest
```

The speech scripts are run from `experiments/speech` (for example `python run_all.py --with-competitors`). The
recordings are read from `data/LibriSpeech`; another copy of the corpus can be used by setting `LIBRISPEECH_ROOT`.

## Data and license

The speech recordings are taken from the `test-clean` subset of the
[LibriSpeech ASR corpus](https://www.openslr.org/12) (OpenSLR resource 12) by Vassil Panayotov, Guoguo Chen, Daniel
Povey and Sanjeev Khudanpur, which is licensed under CC BY 4.0. The audio files in `data/` and `docs/` are shared under
the same license. The code is licensed under the MIT license (`LICENSE`).
