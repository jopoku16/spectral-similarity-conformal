# Spectral similarity weights for adaptive conformal prediction

Code, public data, saved results and paper sources for "Spectral Similarity Weights for Adaptive Conformal Prediction: A Bias-Variance Account and a Benchmark" (Jeffery Opoku and David Banahene).

This version replaces the earlier arXiv version (arXiv:2606.15950) and withdraws several statements made there. The paper says which ones.

## What the study finds

- Weighting calibration residuals by local spectral similarity lowers regime-level miscalibration only in simulations with recurring regimes, and in each of those a scaled-error baseline or Conformal PID calibrates better.
- On nine public series (36 forecast origins) spectral weighting does not differ from projected ACI in coverage error with the plain weighted quantile.
- The features do not record seasonal phase, so on real series the weights act like a recency kernel. A pure recency kernel does at least as well, especially with a finite-sample rank correction (a post hoc check).
- Weights on calendar phase help on German electricity and not across the series.

## Layout

| Path | Contents |
|---|---|
| `main.tex`, `main.pdf` | Main paper |
| `supplementary.tex`, `supplementary.pdf` | Supplement |
| `build_parts/` | Editable text of both documents; `src/assemble_paper.py` builds `main.tex` and `supplementary.tex` from it |
| `src/` | Analysis, table and figure code |
| `tests/` | Unit tests |
| `data/` | Public input data as CSV files, with sources in `DATA_SOURCES.md` |
| `results/` | Saved result files that the tables and figures are built from |
| `tables/`, `figures/` | Generated tables and figures used by the paper |
| `references.bib` | Bibliography |

The two raw per-repetition files of the first-version simulations are not included because of their size (about 180 MB). Everything in the revision is rebuilt from the other saved files or by rerunning the code.

## Quick check

```
python -m pip install -r requirements.txt
python -m pytest tests -q
python run_all.py
```

This runs the tests and checks that the five original methods are reproduced from the saved first-version results.

## Full rebuild

```
python run_all.py --revision
```

This reruns the simulations, the rolling-origin study, the phase and recency experiments, the diagnostics, the tables and the figures. It takes several hours. Then build the PDFs:

```
python src/assemble_paper.py
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
python src/assemble_paper.py
latexmk -pdf main.tex
latexmk -pdf supplementary.tex
```

The Conformal PID code can be compared with the authors' public implementation with `src/check_pid_against_reference.py`, which needs their file `core/methods.py`, downloaded separately.

## Notes

- All spectral features use only observations available before the prediction time.
- The pathwise ACI identity in the paper is for the unprojected update. The experiments use a projected update.
- The AgACI, Conformal PID and scaled ACI results come from the code in this folder, not from the original authors' code.

## Licence and citation

MIT licence (see `LICENSE`). Data sources and their terms are in `DATA_SOURCES.md`. Citation details are in `CITATION.cff`.
