"""Add the stronger baselines to the two simulations, on the same simulated series.

The saved simulations compare six methods.  This script regenerates the same
250 series per simulation (same seeds, same generators) and adds:

* AgACI-EWA,
* Conformal PID (quantile tracker + integrator, no scorecaster),
* Spectral AgACI-EWA,
* the online ESS-gated spectral ACI (exploratory).

The Theta scorecaster is not run here because it would need about a quarter of
a million model fits for each simulation; it is run in the real-data studies.

Check: projected ACI and projected spectral ACI are recomputed and their
per-repetition regime coverages are compared with the saved raw results.  The
script stops if they differ.

Usage: python revision_simulation_extra.py 1   (or 2)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from benchmark_rolling_origin import agaci_ewa_bounds
from benchmark_rolling_origin_v2 import ALPHA, conformal_pid, fixed_spectral_aci, gated_spectral_aci, spectral_agaci_ewa
from simulation_slow_frequency import generate_slow_frequency_series
from simulation_study import (
    RESULTS,
    SimulationConfig,
    aci_intervals,
    choose_spectral_bandwidth,
    fit_forecaster,
    generate_series,
    local_spectral_features,
    spectral_aci_intervals,
)


def experiment(number: int):
    if number == 1:
        return SimulationConfig(), generate_series, "simulation1_raw_results.csv"
    cfg = SimulationConfig(seed=20260614, n_rep=250, spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25))
    return cfg, generate_slow_frequency_series, "simulation2_raw_results.csv"


def main(number: int) -> None:
    cfg, generator, saved_name = experiment(number)
    rng = np.random.default_rng(cfg.seed)
    saved = pd.read_csv(
        RESULTS / saved_name,
        usecols=["rep", "method", "covered", "regime"],
        dtype={"rep": "int32", "method": "category", "covered": "float32", "regime": "int8"},
    )
    saved["method"] = saved["method"].astype(str)
    saved = saved[saved["method"].isin(["aci", "spectral_aci"])]
    saved_cells = saved.groupby(["rep", "method", "regime"])["covered"].mean()

    bounds = (0.005, 0.50)
    rows = []
    worst = 0.0
    for rep in range(cfg.n_rep):
        df = generator(cfg, rng)
        df["pred"] = fit_forecaster(df, cfg)
        df["resid"] = np.abs(df["y"] - df["pred"])
        features = local_spectral_features(df["y"].to_numpy(), cfg.period)
        cal = df.iloc[cfg.train_end : cfg.cal_end]
        test = df.iloc[cfg.cal_end :]
        cal_scores = cal["resid"].to_numpy()
        cal_features = features[cfg.train_end : cfg.cal_end]
        test_scores = test["resid"].to_numpy()
        test_errors = (test["y"] - test["pred"]).to_numpy()
        test_features = features[cfg.cal_end :]
        regimes = test["regime"].to_numpy()
        selected = choose_spectral_bandwidth(cal_scores, cal_features, cfg)

        radii = {}
        radii["aci"], _ = aci_intervals(cal_scores, test_scores, cfg, alpha_bounds=bounds)
        radii["spectral_aci"] = fixed_spectral_aci(
            cal_scores, cal_features, test_scores, test_features, selected, cfg.aci_gamma
        )
        _, radii["agaci"] = agaci_ewa_bounds(cal_scores, test_scores, test_errors, ALPHA)
        _, radii["pid"], _ = conformal_pid(cal_scores, test_scores, cfg.period, scorecast=False)
        _, radii["spectral_agaci"] = spectral_agaci_ewa(
            cal_scores, cal_features, test_scores, test_features, test_errors, selected
        )
        _, radii["gated_spectral_aci"], _, _ = gated_spectral_aci(
            cal_scores, cal_features, test_scores, test_features, selected,
            gamma=cfg.aci_gamma, grid=cfg.spectral_bandwidth_grid,
        )
        for method, r in radii.items():
            r = np.asarray(r)
            covered = (test_scores <= r).astype(float)
            for regime in np.unique(regimes):
                mask = regimes == regime
                coverage = float(covered[mask].mean())
                rows.append(
                    {
                        "rep": rep,
                        "method": method,
                        "regime": int(regime),
                        "coverage": coverage,
                        "width": float(2 * r[mask].mean()),
                        "n": int(mask.sum()),
                    }
                )
                if method in ("aci", "spectral_aci"):
                    worst = max(worst, abs(coverage - float(saved_cells.loc[(rep, method, int(regime))])))
        if rep % 25 == 0:
            print(f"simulation {number}: rep {rep}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"simulation{number}_extra_cells.csv", index=False)
    print(f"Max |coverage difference| for recomputed ACI and spectral ACI vs saved: {worst:.2e}")
    if worst > 1e-6:
        raise SystemExit("Recomputed methods do not reproduce the saved results")


if __name__ == "__main__":
    main(int(sys.argv[1]))
