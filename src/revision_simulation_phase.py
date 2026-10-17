"""Phase-aware, recency and rank-corrected variants in the four simulations (post hoc).

For each simulation (1, 2, 1b, 3) and each repetition, on the same generated series
as ``revision_simulation_new.py``, this script runs

* projected spectral ACI with the finite-sample rank (``rank corrected``),
* Phase ACI with the nominal period 24 of the forecaster, plain and rank corrected,
* Phase ACI with period 480, the recurrence period of the regime pattern (Simulations
  1, 1b and 3 only; it equals knowing the regime up to block edges),
* Recency ACI (control): Gaussian weights on the time index, plain and rank corrected.

Bandwidths come from the same validation rule as for the spectral weights.  Output:
results/simulation_<name>_phase_cells.csv, with the layout of the other cell files.

Usage: python revision_simulation_phase.py 1   (or 2, 1b, 3)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from benchmark_rolling_origin_v2 import fixed_spectral_aci
from revision_simulation_new import experiment
from simulation_study import RESULTS, choose_spectral_bandwidth, fit_forecaster, local_spectral_features


def circle(index: np.ndarray, period: float) -> np.ndarray:
    angle = 2.0 * np.pi * np.asarray(index, dtype=float) / period
    return np.column_stack([np.cos(angle), np.sin(angle)])


def main(name: str) -> None:
    cfg, generator, mode, window = experiment(name)
    rng = np.random.default_rng(cfg.seed)
    cells = []
    n_cal = cfg.cal_end - cfg.train_end
    for rep in range(cfg.n_rep):
        df = generator(cfg, rng)
        if mode == "original":
            df["pred"] = fit_forecaster(df, cfg)
            df["feature_source"] = df["y"]
        df["resid"] = np.abs(df["y"] - df["pred"])
        features = local_spectral_features(df["feature_source"].to_numpy(), cfg.period, window=96 if window == 24 else window)
        index = np.arange(cfg.n)
        cal_s = df["resid"].to_numpy()[cfg.train_end : cfg.cal_end]
        test_s = df["resid"].to_numpy()[cfg.cal_end :]
        test_regimes = df["regime"].to_numpy()[cfg.cal_end :]
        cal_f, test_f = features[cfg.train_end : cfg.cal_end], features[cfg.cal_end :]
        b_spec = choose_spectral_bandwidth(cal_s, cal_f, cfg)

        sets = {"spectral": (cal_f, test_f, b_spec)}
        periods = [24.0] if name == "2" else [24.0, 480.0]
        for p in periods:
            cp, tp = circle(index[cfg.train_end : cfg.cal_end], p), circle(index[cfg.cal_end :], p)
            sets[f"phase{int(p)}"] = (cp, tp, choose_spectral_bandwidth(cal_s, cp, cfg))
        ct = ((index[cfg.train_end : cfg.cal_end] - cfg.train_end) / n_cal)[:, None]
        tt = ((index[cfg.cal_end :] - cfg.train_end) / n_cal)[:, None]
        sets["recency"] = (ct, tt, choose_spectral_bandwidth(cal_s, ct, cfg))

        for key, (cf, tf, bw) in sets.items():
            for corrected in (False, True):
                if key == "spectral" and not corrected:
                    continue  # the plain spectral variant is in the other cell files
                method = f"{key}{'_rc' if corrected else ''}"
                r = fixed_spectral_aci(cal_s, cf, test_s, tf, bw, cfg.aci_gamma, corrected=corrected)
                covered = (test_s <= r).astype(float)
                for regime in np.unique(test_regimes):
                    mask = test_regimes == regime
                    cells.append(
                        {"rep": rep, "method": method, "regime": int(regime), "coverage": float(covered[mask].mean()),
                         "width": float(2 * r[mask].mean()), "n": int(mask.sum())}
                    )
        if rep % 25 == 0:
            print(f"phase simulation {name}: rep {rep}", flush=True)
    pd.DataFrame(cells).to_csv(RESULTS / f"simulation_{name}_phase_cells.csv", index=False)
    print("done", name)


if __name__ == "__main__":
    main(sys.argv[1])
