# split-qvi-speech-restoration

Code and stored results for the numerical experiments of the paper

> Vahid Darvish, Kobkoon Janngam, Suthep Suantai and Abu Zaid Ansari, *A Golden Ratio Hybrid Projection Algorithm for Split Quasi-Variational Inequalities with Non-Lipschitz Pseudomonotone Operators and Its Application to Speech Restoration*.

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

The two degradation levels were chosen by `experiments/speech/pilot_levels.py` (stages 1 and 2, written to `results/speech/pilot_levels*.csv`), and the prior estimate and the parameters of Algorithm 1 by `experiments/speech/tune.py`, all on the two tuning recordings.

## Reproducing the paper

Install the packages and run the commands from the main folder of the repository.

```
pip install -r requirements.txt
python -m pytest
```

The speech scripts are run from `experiments/speech` (for example `python run_all.py --with-competitors`). The
recordings are read from `data/LibriSpeech`; another copy of the corpus can be used by setting `LIBRISPEECH_ROOT`.

## Data

`data/LibriSpeech` holds four utterances of the test-clean subset of [LibriSpeech](https://www.openslr.org/12) in their original form. Two (speakers 2830 and 3575) are the test recordings of Section 7.3, and two (speakers 5105 and 3729) were used to choose the parameters of Algorithm 1. `sqvi/speech/data.py` resamples them to 8 kHz and scales them to the peak value 0.95.

V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "Librispeech: an ASR corpus based on public domain audio books," Proc. IEEE ICASSP 2015, pp. 5206–5210, [doi:10.1109/ICASSP.2015.7178964](https://doi.org/10.1109/ICASSP.2015.7178964).

## Software

The results were computed with the package versions in `requirements.txt`, and each run used one thread. On another machine, the numbers of evaluations may differ slightly because of rounding.

## Citation

Please cite the paper and the archived code: V. Darvish, K. Janngam and S. Suantai, *split-qvi-speech-restoration*, Zenodo, 2026, [doi:10.5281/zenodo.25220861](https://doi.org/10.5281/zenodo.25220861).

## License

The code is under the MIT license (`LICENSE`). The recordings in `data/` and the audio files in `docs/` are derived from LibriSpeech and are under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The changes made to them are described on the listening page.
