"""New simulation designs and two extra baselines, added in the revision.

Experiments (run one at a time: ``python revision_simulation_new.py <name>``):

``1`` and ``2``
    The original Simulations 1 and 2 (same seeds, same generators), with two
    extra methods: locally scaled ACI (a baseline that tracks the residual scale
    only) and an oracle that weights only calibration residuals from the same
    regime as the test point (an upper bound for any similarity weighting).
``1b``
    Recurring regimes with the same noise scale but different noise shapes
    (Gaussian, heavy tailed, uniform, bimodal) and a known mean.  Only the shape
    of the residual law identifies the regime, so a pure scale tracker cannot
    help.  This design was built to test the mechanism; it favours spectral
    weighting by construction.
``3``
    Recurring regimes whose spectral features come from an exogenous covariate
    that the response does not feed back into, with independent noise whose scale
    depends on the regime.  The conditional-independence working model of
    Theorem 1 holds exactly here.  Besides the method comparison it records the
    quantities in the bound (mismatch weight, effective sample size) and the true
    conditional coverage of the fixed spectral quantile.

Every experiment writes ``results/simulation_<name>_cells.csv`` (coverage and
width by repetition, method and regime).  Experiment ``3`` also writes
``results/simulation_3_bound_check.csv``.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from benchmark_rolling_origin import agaci_ewa_bounds
from benchmark_rolling_origin_v2 import (
    ALPHA,
    fixed_spectral_aci,
    ALPHA_BOUNDS,
    conformal_pid,
    gated_spectral_aci,
    scaled_aci,
)
from simulation_slow_frequency import generate_slow_frequency_series
from simulation_study import (
    RESULTS,
    SimulationConfig,
    aci_intervals,
    choose_spectral_bandwidth,
    equal_interval,
    fit_forecaster,
    generate_series,
    local_spectral_features,
    regime_labels,
    spectral_aci_intervals,
    weighted_quantile,
)

REGIME_PERIODS = np.array([36.0, 24.0, 12.0, 18.0])
SIGMA_BY_REGIME = np.array([0.28, 0.55, 1.25, 0.42])
FIXED_BANDWIDTH = 0.15  # fixed before the runs for experiment 3 (not tuned on residuals)
SIM3_WINDOW = 48
BOUND_DELTA = 0.05


def oracle_aci(cal_scores, cal_regimes, test_scores, test_regimes, gamma):
    """Projected ACI using only residuals from the test point's own regime."""
    scores = list(float(x) for x in cal_scores)
    regimes = list(int(x) for x in cal_regimes)
    alpha_t = ALPHA
    radii = []
    for score, regime in zip(test_scores, test_regimes):
        values = np.asarray(scores)
        mask = np.asarray(regimes) == regime
        pool = values[mask] if mask.sum() >= 5 else values
        radius = weighted_quantile(pool, np.full(len(pool), 1.0 / len(pool)), 1.0 - alpha_t)
        miss = float(score > radius)
        radii.append(radius)
        alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - miss), *ALPHA_BOUNDS))
        scores.append(float(score))
        regimes.append(int(regime))
    return np.asarray(radii)


# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------
def generate_shape_series(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Experiment 1b: equal scale, different noise shape, known mean."""
    t = np.arange(cfg.n)
    labels = regime_labels(t)
    period = REGIME_PERIODS[labels]
    mean = np.sin(2 * np.pi * t / period) + 0.25 * np.cos(2 * np.pi * t / (2 * period))
    eps = np.empty(cfg.n)
    for regime in range(4):
        idx = np.where(labels == regime)[0]
        m = len(idx)
        if regime == 0:
            eps[idx] = rng.normal(size=m)
        elif regime == 1:
            eps[idx] = rng.standard_t(3, size=m) / np.sqrt(3.0)
        elif regime == 2:
            eps[idx] = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=m)
        else:
            eps[idx] = rng.choice([-1.0, 1.0], size=m) * np.sqrt(0.9) + rng.normal(scale=np.sqrt(0.1), size=m)
    y = mean + eps
    return pd.DataFrame({"t": t, "y": y, "pred": mean, "regime": labels, "feature_source": y})


def generate_exogenous_series(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Experiment 3: features from an exogenous covariate, independent regime-scaled noise."""
    t = np.arange(cfg.n)
    labels = regime_labels(t)
    period = REGIME_PERIODS[labels]
    x = np.sin(2 * np.pi * t / period) + 0.25 * np.cos(2 * np.pi * t / (2 * period)) + 0.3 * rng.normal(size=cfg.n)
    sigma = SIGMA_BY_REGIME[labels]
    y = sigma * rng.normal(size=cfg.n)
    return pd.DataFrame({"t": t, "y": y, "pred": np.zeros(cfg.n), "regime": labels, "sigma": sigma, "feature_source": x})


def experiment(name: str):
    if name == "1":
        return SimulationConfig(), generate_series, "original", 24
    if name == "2":
        cfg = SimulationConfig(seed=20260614, n_rep=250, spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25))
        return cfg, generate_slow_frequency_series, "original", 24
    if name == "1b":
        return SimulationConfig(seed=20261018), generate_shape_series, "full", 24
    if name == "3":
        return SimulationConfig(seed=20261019), generate_exogenous_series, "full", SIM3_WINDOW
    raise SystemExit("experiment must be 1, 2, 1b or 3")


# ----------------------------------------------------------------------------
# Experiment 3 bound check
# ----------------------------------------------------------------------------
def bound_check(rep, cal_scores, cal_features, test_features, cal_regimes, test_regimes, sigma_test, bandwidth):
    distance = cdist(test_features, cal_features)
    kernel = np.exp(-(distance**2) / (2.0 * bandwidth**2))
    weights = kernel / kernel.sum(axis=1, keepdims=True)
    order = np.argsort(cal_scores)
    sorted_scores = cal_scores[order]
    cdf = np.cumsum(weights[:, order], axis=1)
    radius = sorted_scores[np.minimum((cdf >= 1.0 - ALPHA).argmax(axis=1), len(sorted_scores) - 1)]
    true_coverage = 2.0 * ndtr(radius / sigma_test) - 1.0
    n_eff = 1.0 / np.sum(weights**2, axis=1)
    wrong = cal_regimes[None, :] != test_regimes[:, None]
    mismatch = (weights * wrong).sum(axis=1)
    uniform_mismatch = wrong.mean(axis=1)
    uniform_radius = equal_interval(cal_scores, SimulationConfig(alpha=ALPHA))
    uniform_coverage = 2.0 * ndtr(uniform_radius / sigma_test) - 1.0
    n_cal = len(cal_scores)
    eps_n = np.sqrt(np.log(2.0 * n_cal / BOUND_DELTA) / (2.0 * n_eff))
    deficit = (1.0 - ALPHA) - true_coverage
    uniform_deficit = (1.0 - ALPHA) - uniform_coverage
    frame = pd.DataFrame(
        {
            "rep": rep,
            "regime": test_regimes,
            "true_conditional_coverage": true_coverage,
            "deficit": deficit,
            "mismatch_weight": mismatch,
            "n_eff": n_eff,
            "eps_n": eps_n,
            "deficit_within_bound": deficit <= mismatch + eps_n,
            "deficit_within_mismatch": deficit <= mismatch,
            "uniform_true_conditional_coverage": uniform_coverage,
            "uniform_deficit": uniform_deficit,
            "uniform_mismatch_weight": uniform_mismatch,
            "uniform_within_bound": uniform_deficit <= uniform_mismatch + np.sqrt(np.log(2.0 * n_cal / BOUND_DELTA) / (2.0 * n_cal)),
        }
    )
    return frame.groupby("regime", as_index=False).mean(numeric_only=True)


# ----------------------------------------------------------------------------
def main(name: str) -> None:
    cfg, generator, mode, window = experiment(name)
    rng = np.random.default_rng(cfg.seed)
    bounds = (0.005, 0.50)
    cells, bound_rows = [], []
    for rep in range(cfg.n_rep):
        df = generator(cfg, rng)
        if mode == "original":
            df["pred"] = fit_forecaster(df, cfg)
            df["feature_source"] = df["y"]
        df["resid"] = np.abs(df["y"] - df["pred"])
        features = local_spectral_features(df["feature_source"].to_numpy(), cfg.period, window=96 if window == 24 else window)
        cal = df.iloc[cfg.train_end : cfg.cal_end]
        test = df.iloc[cfg.cal_end :]
        cal_scores = cal["resid"].to_numpy()
        cal_features = features[cfg.train_end : cfg.cal_end]
        test_scores = test["resid"].to_numpy()
        test_errors = (test["y"] - test["pred"]).to_numpy()
        test_features = features[cfg.cal_end :]
        cal_regimes = cal["regime"].to_numpy()
        test_regimes = test["regime"].to_numpy()
        selected = choose_spectral_bandwidth(cal_scores, cal_features, cfg)

        radii = {}
        radii["split"] = np.full(len(test_scores), equal_interval(cal_scores, cfg))
        radii["aci"], _ = aci_intervals(cal_scores, test_scores, cfg, alpha_bounds=bounds)
        _, radii["scaled_aci"], _ = scaled_aci(cal_scores, test_scores, cfg.aci_gamma)
        radii["oracle_aci"] = oracle_aci(cal_scores, cal_regimes, test_scores, test_regimes, cfg.aci_gamma)
        if mode == "full":
            _, radii["agaci"] = agaci_ewa_bounds(cal_scores, test_scores, test_errors, ALPHA)
            _, radii["pid"], _ = conformal_pid(cal_scores, test_scores, cfg.period, scorecast=False)
            radii["spectral_aci"] = fixed_spectral_aci(
                cal_scores, cal_features, test_scores, test_features, selected, cfg.aci_gamma
            )
            _, radii["gated_spectral_aci"], _, _ = gated_spectral_aci(
                cal_scores, cal_features, test_scores, test_features, selected,
                gamma=cfg.aci_gamma, grid=cfg.spectral_bandwidth_grid,
            )
        for method, r in radii.items():
            r = np.asarray(r)
            covered = (test_scores <= r).astype(float)
            for regime in np.unique(test_regimes):
                mask = test_regimes == regime
                cells.append(
                    {
                        "rep": rep,
                        "method": method,
                        "regime": int(regime),
                        "coverage": float(covered[mask].mean()),
                        "width": float(2 * r[mask].mean()),
                        "n": int(mask.sum()),
                    }
                )
        if name == "3":
            bound_rows.append(
                bound_check(
                    rep, cal_scores, cal_features, test_features, cal_regimes, test_regimes,
                    test["sigma"].to_numpy(), FIXED_BANDWIDTH,
                )
            )
        if rep % 25 == 0:
            print(f"experiment {name}: rep {rep}", flush=True)

    pd.DataFrame(cells).to_csv(RESULTS / f"simulation_{name}_cells.csv", index=False)
    if bound_rows:
        pd.concat(bound_rows, ignore_index=True).to_csv(RESULTS / "simulation_3_bound_check_per_rep.csv", index=False)
        combined = pd.concat(bound_rows, ignore_index=True).groupby("regime", as_index=False).mean(numeric_only=True)
        combined.to_csv(RESULTS / "simulation_3_bound_check.csv", index=False)
        pd.set_option("display.width", 250)
        print(combined.round(4).to_string(index=False))
    print("done", name)


if __name__ == "__main__":
    main(sys.argv[1])
