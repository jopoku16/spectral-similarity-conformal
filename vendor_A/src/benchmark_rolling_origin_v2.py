"""Revision benchmark for spectral adaptive conformal prediction (version 2).

This script keeps the five methods of ``benchmark_rolling_origin.py`` unchanged
and adds four more, so that every comparison comes from
one run:

* ``Conformal PID``: the quantile tracker plus tangent integrator of
  Angelopoulos, Candes and Tibshirani (NeurIPS 2023), written from the
  published algorithm after reading the authors' public code for the update
  structure.  It is an independent implementation, not the original authors' code.  It is warm started
  so that its first interval equals the split interval.
* ``Conformal PID + scorecaster``: the same, plus a Theta-model forecast of the
  next score (the third term of the method, the one aimed at seasonality).
* ``Spectral AgACI-EWA``: five spectral ACI experts with different learning
  rates, combined by exponentially weighted aggregation as in the AgACI
  baseline.
* ``Gated Spectral ACI``: spectral ACI whose bandwidth is raised, at every test
  time, until the kernel effective sample size of that test point reaches 20.
  It uses features only, so it is available at prediction time.  It was added
  after the failure on the utilities series was seen, so it is exploratory.

Point level output (coverage, bounds and seasonal phase bin for every test
point) is saved so that conditional coverage can be examined.

Run from the ``src`` folder: ``python benchmark_rolling_origin_v2.py``.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_rolling_origin import (
    SeriesSpec,
    agaci_ewa_bounds,
    fit_one_step_forecast,
    interval_score,
    load_series,
    pinball_loss,
    projected_aci_bounds,
    projected_spectral_bounds,
    safeguarded_bandwidth,
    series_specs,
)
from simulation_study import (
    SimulationConfig,
    choose_spectral_bandwidth,
    equal_interval,
    local_spectral_features,
    weighted_quantile,
)

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10
GAMMA = 0.005
GRID = (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
AGACI_GAMMAS = (0.001, 0.005, 0.01, 0.02, 0.05)
ESS_FLOOR = 20.0
ALPHA_BOUNDS = (0.005, 0.50)
FRACTIONS = (0.55, 0.65, 0.75, 0.85)
PHASE_BINS = 4
PID_LR = 0.10
PID_WINDOW = 100
PID_DELTA = 0.05
PID_CAP_MULTIPLE = 10.0


# --------------------------------------------------------------------------
# Spectral weights and spectral ACI with a pluggable bandwidth rule
# --------------------------------------------------------------------------
def kernel_weights(history_features: np.ndarray, feature: np.ndarray, bandwidth: float) -> np.ndarray:
    """Normalised Gaussian kernel weights; bandwidth inf gives uniform weights."""
    distance = np.linalg.norm(history_features - feature[None, :], axis=1)
    weights = np.exp(-(distance**2) / (2.0 * bandwidth**2))
    total = weights.sum()
    if total <= 0:
        weights = np.ones_like(weights)
        total = weights.sum()
    return weights / total


def effective_sample_size(weights: np.ndarray) -> float:
    return float(1.0 / np.sum(weights**2))


def gated_bandwidth(
    history_features: np.ndarray, feature: np.ndarray, selected: float, grid: tuple[float, ...] = GRID
) -> tuple[float, np.ndarray]:
    """Smallest grid bandwidth >= selected whose weights at this point reach the ESS floor."""
    for bandwidth in sorted(set(grid)):
        if bandwidth < selected:
            continue
        weights = kernel_weights(history_features, feature, bandwidth)
        if effective_sample_size(weights) >= ESS_FLOOR:
            return bandwidth, weights
    return float("inf"), kernel_weights(history_features, feature, float("inf"))


def gated_spectral_aci(
    cal_scores: np.ndarray,
    cal_features: np.ndarray,
    test_scores: np.ndarray,
    test_features: np.ndarray,
    selected: float,
    gamma: float = GAMMA,
    grid: tuple[float, ...] = GRID,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Spectral ACI with a per-point ESS gate on the bandwidth."""
    n_cal, n_test = len(cal_scores), len(test_scores)
    score_pool = np.concatenate([np.asarray(cal_scores, dtype=float), np.asarray(test_scores, dtype=float)])
    feature_pool = np.vstack([np.asarray(cal_features, dtype=float), np.asarray(test_features, dtype=float)])
    alpha_t = ALPHA
    radii, bandwidths = [], []
    for j in range(n_test):
        end = n_cal + j
        bandwidth, weights = gated_bandwidth(feature_pool[:end], feature_pool[end], selected, grid)
        radius = weighted_quantile(score_pool[:end], weights, 1.0 - alpha_t)
        miss = float(score_pool[end] > radius)
        radii.append(radius)
        bandwidths.append(bandwidth)
        proposed = alpha_t + gamma * (ALPHA - miss)
        alpha_t = float(np.clip(proposed, *ALPHA_BOUNDS))
    radii_array = np.asarray(radii)
    finite = [b for b in bandwidths if np.isfinite(b)]
    share_uniform = 1.0 - len(finite) / max(len(bandwidths), 1)
    median_bw = float(np.median(finite)) if finite else float("inf")
    return -radii_array, radii_array, median_bw, share_uniform


def _corrected_weighted_quantile(values: np.ndarray, raw_kernel: np.ndarray, alpha_level: float) -> float:
    """Weighted quantile with the finite-sample correction of Corollary 2.

    The target level is (1 - a)(1 + 1/S) with S the sum of the unnormalised kernel
    values, which is the (1 - a) quantile of the weighted pool plus a point mass at
    infinity carrying the test point's own weight.  With equal unit weights it is
    the order statistic of rank ceil((N + 1)(1 - a)).  If the target exceeds one
    the largest residual is returned (the exact rule returns infinity).
    """
    total = float(raw_kernel.sum())
    if total <= 0:
        raw_kernel = np.ones_like(raw_kernel)
        total = float(raw_kernel.sum())
    target = (1.0 - alpha_level) * (1.0 + 1.0 / total)
    order = np.argsort(values)
    cdf = np.cumsum(raw_kernel[order] / total)
    idx = int(np.searchsorted(cdf, target - 1e-12, side="left"))
    return float(values[order][min(idx, len(values) - 1)])


def fixed_spectral_aci(
    cal_scores: np.ndarray,
    cal_features: np.ndarray,
    test_scores: np.ndarray,
    test_features: np.ndarray,
    bandwidth: float,
    gamma: float,
    corrected: bool = False,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Projected spectral ACI with one fixed bandwidth; returns the radii.

    Same rule as ``simulation_study.spectral_aci_intervals`` with the practical
    projection, written with preallocated arrays so that long simulations run
    quickly.  A unit test checks that the two agree.  With ``corrected=True`` the
    weighted quantile uses the finite-sample rank of Corollary 2, so that equal
    weights reproduce projected ACI exactly.
    """
    n_cal, n_test = len(cal_scores), len(test_scores)
    score_pool = np.concatenate([np.asarray(cal_scores, dtype=float), np.asarray(test_scores, dtype=float)])
    feature_pool = np.vstack([np.asarray(cal_features, dtype=float), np.asarray(test_features, dtype=float)])
    alpha_t = ALPHA
    radii = np.empty(n_test)
    for j in range(n_test):
        end = n_cal + j
        if corrected:
            distance = np.linalg.norm(feature_pool[:end] - feature_pool[end][None, :], axis=1)
            raw = np.exp(-(distance**2) / (2.0 * bandwidth**2))
            radii[j] = _corrected_weighted_quantile(score_pool[:end], raw, alpha_t)
            if diagnostics is not None:
                total = float(raw.sum())
                diagnostics.setdefault("kernel_mass", []).append(total)
                diagnostics.setdefault("target_above_one", []).append(
                    bool(total > 0 and (1.0 - alpha_t) * (1.0 + 1.0 / total) > 1.0)
                )
        else:
            weights = kernel_weights(feature_pool[:end], feature_pool[end], bandwidth)
            radii[j] = weighted_quantile(score_pool[:end], weights, 1.0 - alpha_t)
        miss = float(score_pool[end] > radii[j])
        alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - miss), *ALPHA_BOUNDS))
    return radii


def spectral_agaci_ewa(
    cal_scores: np.ndarray,
    cal_features: np.ndarray,
    test_scores: np.ndarray,
    test_features: np.ndarray,
    signed_errors: np.ndarray,
    bandwidth: float,
    eta: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """EWA aggregation of spectral ACI experts that differ in learning rate.

    The aggregation code mirrors ``agaci_ewa_bounds``; only the base quantile
    (spectral weights instead of equal weights) differs.
    """
    n_cal, n_test = len(cal_scores), len(test_scores)
    score_pool = np.concatenate([np.asarray(cal_scores, dtype=float), np.asarray(test_scores, dtype=float)])
    feature_pool = np.vstack([np.asarray(cal_features, dtype=float), np.asarray(test_features, dtype=float)])
    k = len(AGACI_GAMMAS)
    expert_alpha = np.full(k, ALPHA, dtype=float)
    lower_w = np.full(k, 1.0 / k)
    upper_w = lower_w.copy()
    lowers, uppers = [], []
    for j in range(n_test):
        end = n_cal + j
        weights = kernel_weights(feature_pool[:end], feature_pool[end], bandwidth)
        history = score_pool[:end]
        radii = np.array(
            [weighted_quantile(history, weights, 1.0 - float(np.clip(a, *ALPHA_BOUNDS))) for a in expert_alpha]
        )
        lower_e, upper_e = -radii, radii
        lowers.append(float(np.sum(lower_w * lower_e)))
        uppers.append(float(np.sum(upper_w * upper_e)))
        scale = max(float(np.median(history)), 1e-8)
        error = float(signed_errors[j])
        lower_loss = pinball_loss(error, lower_e, ALPHA / 2.0) / scale
        upper_loss = pinball_loss(error, upper_e, 1.0 - ALPHA / 2.0) / scale
        lower_w *= np.exp(-eta * np.clip(lower_loss, 0.0, 50.0))
        upper_w *= np.exp(-eta * np.clip(upper_loss, 0.0, 50.0))
        lower_w /= lower_w.sum()
        upper_w /= upper_w.sum()
        miss = (score_pool[end] > radii).astype(float)
        expert_alpha = np.clip(expert_alpha + np.asarray(AGACI_GAMMAS) * (ALPHA - miss), *ALPHA_BOUNDS)
    return np.asarray(lowers), np.asarray(uppers)


# --------------------------------------------------------------------------
# Conformal PID control (quantile tracker + tangent integrator [+ scorecaster])
# --------------------------------------------------------------------------
def _tan_saturation(x: float) -> float:
    if x >= math.pi / 2:
        return math.inf
    if x <= -math.pi / 2:
        return -math.inf
    return math.tan(x)


def _theta_forecast(history: np.ndarray, period: int, previous: float) -> float:
    """One-step Theta-model forecast of the next score, as in the PID reference."""
    from statsmodels.tsa.forecasting.theta import ThetaModel

    use_period = period if (period >= 2 and len(history) >= 2 * period) else 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ThetaModel(history.astype(float), period=use_period, deseasonalize=use_period > 1).fit()
            value = float(np.asarray(model.forecast(1))[0])
    except Exception:
        return previous
    return value if np.isfinite(value) else previous


def conformal_pid(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    period: int,
    scorecast: bool,
    lr: float = PID_LR,
    *,
    q0: float | None = None,
    k_i: float | None = None,
    c_sat: float | None = None,
    lag: int = 0,
    clip: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Conformal PID control with absolute scores and a symmetric interval.

    Written from the algorithm in Angelopoulos, Candes and Tibshirani (2023).
    Defaults, which differ from, or are not fixed by, the public code:
    the integrator at step i uses the miss counts up to step i-1 (``lag=1``
    reproduces the public code, which lags it by one more step); the
    scorecaster forecasts the next score from all scores seen so far; the Theta
    model is seasonal only when two full periods of score history exist.
    Other choices: the quantile tracker starts at the split-conformal radius
    (``q0``); the step size is ``lr`` times the range of the last 100 scores
    (as in the reference code); the integrator uses K_I equal to the largest
    calibration score (``k_i``) and the constant C_sat from their heuristic with
    horizon T equal to the test length and delta 0.05 (``c_sat``); the radius
    is kept inside [0, 10 K_I] unless ``clip`` is False.  The keyword options
    exist so that the code can be compared with the public implementation.
    """
    horizon = max(len(test_scores), 3)
    if c_sat is None:
        c_sat = (2.0 / math.pi) * (math.ceil(math.log(horizon) * PID_DELTA) - 1.0 / math.log(horizon))
    if k_i is None:
        k_i = float(np.max(cal_scores))
    cap = PID_CAP_MULTIPLE * k_i
    history = list(float(x) for x in cal_scores)
    if q0 is None:
        q0 = equal_interval(np.asarray(history), SimulationConfig(alpha=ALPHA))
    q_track = float(q0)
    theta0 = theta = 0.0
    if scorecast:
        theta0 = theta = _theta_forecast(np.asarray(history), period, 0.0)
    missed: list[int] = []
    radii, binding = [], 0
    for step, score in enumerate(test_scores):
        t_pred = max(step - lag, 0)
        x = sum(missed[:t_pred]) - t_pred * ALPHA
        arg = x * math.log(t_pred + 1) / (c_sat * (t_pred + 1)) if t_pred > 0 else 0.0
        integral = k_i * _tan_saturation(arg)
        raw = q_track + integral + (theta - theta0)
        radius = float(min(max(raw, 0.0), cap)) if clip else float(raw)
        binding += int(radius != raw)
        radii.append(radius)
        covered = score <= radius
        missed.append(int(not covered))
        if history:
            window = np.asarray(history[-PID_WINDOW:])
            lr_t = lr * float(window.max() - window.min())
        else:
            lr_t = lr
        q_track = q_track - lr_t * (ALPHA if covered else -(1.0 - ALPHA))
        history.append(float(score))
        if scorecast:
            theta = _theta_forecast(np.asarray(history), period, theta)
    radii_array = np.asarray(radii)
    info = {"cap_or_floor_share": binding / max(len(test_scores), 1)}
    return -radii_array, radii_array, info


# --------------------------------------------------------------------------
# Locally scaled ACI (a baseline that adapts to the residual scale only)
# --------------------------------------------------------------------------
def _local_scale(block: np.ndarray, index: int, window: int = 20, minimum: int = 5) -> float:
    """Causal scale: mean of the previous ``window`` scores in the block."""
    if index >= minimum:
        value = float(np.mean(block[max(0, index - window) : index]))
    else:
        value = float(np.mean(block[:minimum]))
    return max(value, 1e-8)


def scaled_aci(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    gamma: float,
    window: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Projected ACI on scores divided by a causal local scale (equal weights).

    The scale at time i is the mean of the previous ``window`` observed scores of
    the calibration and test block, so the interval widens and narrows with
    recent error size.  It uses no spectral information.  This is the plain
    answer to the question whether a spectral weight is needed to track a
    changing residual scale.
    """
    block = np.concatenate([np.asarray(cal_scores, dtype=float), np.asarray(test_scores, dtype=float)])
    n_cal = len(cal_scores)
    scaled_history = [block[i] / _local_scale(block, i, window) for i in range(n_cal)]
    alpha_t = ALPHA
    radii, projections = [], 0
    for j, score in enumerate(test_scores):
        scale = _local_scale(block, n_cal + j, window)
        radius = equal_interval(np.asarray(scaled_history), SimulationConfig(alpha=alpha_t)) * scale
        miss = float(score > radius)
        radii.append(radius)
        proposed = alpha_t + gamma * (ALPHA - miss)
        updated = float(np.clip(proposed, *ALPHA_BOUNDS))
        projections += int(updated != proposed)
        alpha_t = updated
        scaled_history.append(float(score) / scale)
    radii_array = np.asarray(radii)
    return -radii_array, radii_array, projections / max(len(test_scores), 1)


# --------------------------------------------------------------------------
# One origin
# --------------------------------------------------------------------------
def phase_bin(index: np.ndarray, period: int) -> np.ndarray:
    k = min(period, PHASE_BINS)
    return np.floor(k * ((index % period) / period)).astype(int)


def evaluate_origin_v2(
    spec: SeriesSpec,
    values: np.ndarray,
    origin: int,
    origin_fraction: float,
    include_sensitivity: bool,
    fast: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    n = len(values)
    calibration_length = max(20, int(round(0.20 * n)))
    test_length = max(10, int(round(0.10 * n)))
    test_start = int(round(origin_fraction * n))
    test_end = min(n, test_start + test_length)
    train_end = test_start - calibration_length
    if train_end <= spec.period + 20 or test_end - test_start < 5:
        raise ValueError(f"Series {spec.name} is too short for origin {origin}")

    predictions = fit_one_step_forecast(values, spec.period, train_end)
    signed = values - predictions
    scores = np.abs(signed)
    features = local_spectral_features(values, spec.period, window=spec.spectral_window)
    cal_scores = scores[train_end:test_start]
    cal_features = features[train_end:test_start]
    test_scores = scores[test_start:test_end]
    test_errors = signed[test_start:test_end]
    test_features = features[test_start:test_end]

    cfg = SimulationConfig(alpha=ALPHA, aci_gamma=GAMMA, spectral_bandwidth_grid=GRID)
    selected = choose_spectral_bandwidth(cal_scores, cal_features, cfg)
    safe = safeguarded_bandwidth(cal_features, selected, GRID, floor=ESS_FLOOR)

    paths: dict[str, dict[str, object]] = {}

    def add(label, lower, upper, **extra):
        paths[label] = {"lower": lower, "upper": upper, **extra}

    split_radius = equal_interval(cal_scores, cfg)
    add("Split", np.full(len(test_scores), -split_radius), np.full(len(test_scores), split_radius), projection_rate=0.0)
    lo, up, proj = projected_aci_bounds(cal_scores, test_scores, ALPHA, GAMMA)
    add("Projected ACI", lo, up, projection_rate=proj)
    lo, up, proj = scaled_aci(cal_scores, test_scores, GAMMA)
    add("Scaled ACI", lo, up, projection_rate=proj)
    if not fast:
        lo, up = agaci_ewa_bounds(cal_scores, test_scores, test_errors, ALPHA)
        add("AgACI-EWA", lo, up)
    for label, bandwidth in (("Projected Spectral ACI", selected), ("Safe Projected Spectral ACI", safe)):
        lo, up, ess, proj = projected_spectral_bounds(
            cal_scores, cal_features, test_scores, test_features, cfg, bandwidth
        )
        add(label, lo, up, selected_bandwidth=bandwidth, median_effective_sample_size=ess, projection_rate=proj)

    if not fast:
        lo, up, info = conformal_pid(cal_scores, test_scores, spec.period, scorecast=False)
        add("Conformal PID", lo, up, pid_cap_or_floor_share=info["cap_or_floor_share"])
        lo, up, info = conformal_pid(cal_scores, test_scores, spec.period, scorecast=True)
        add("Conformal PID + scorecaster", lo, up, pid_cap_or_floor_share=info["cap_or_floor_share"])
        lo, up = spectral_agaci_ewa(cal_scores, cal_features, test_scores, test_features, test_errors, selected)
        add("Spectral AgACI-EWA", lo, up, selected_bandwidth=selected)
    lo, up, median_bw, share_uniform = gated_spectral_aci(
        cal_scores, cal_features, test_scores, test_features, selected, gamma=GAMMA
    )
    add("Gated Spectral ACI", lo, up, selected_bandwidth=median_bw, gate_share_uniform=share_uniform)
    if include_sensitivity and not fast:
        for factor in (0.05, 0.20):
            lo, up, info = conformal_pid(cal_scores, test_scores, spec.period, scorecast=False, lr=factor)
            add(f"Conformal PID (lr {factor})", lo, up, pid_cap_or_floor_share=info["cap_or_floor_share"])

    index = np.arange(test_start, test_end)
    bins = phase_bin(index, spec.period)
    score_scale = max(float(np.median(cal_scores)), 1e-8)
    summary_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    for method, p in paths.items():
        lower, upper = np.asarray(p["lower"]), np.asarray(p["upper"])
        covered = (test_errors >= lower) & (test_errors <= upper)
        iscore = interval_score(test_errors, lower, upper, ALPHA)
        summary_rows.append(
            {
                "dataset": spec.name,
                "origin": origin,
                "origin_fraction": origin_fraction,
                "method": method,
                "n_train": train_end,
                "n_calibration": len(cal_scores),
                "n_test": len(test_scores),
                "coverage": float(np.mean(covered)),
                "average_width": float(np.mean(upper - lower)),
                "interval_score": float(np.mean(iscore)),
                "normalized_width": float(np.mean(upper - lower) / score_scale),
                "normalized_interval_score": float(np.mean(iscore) / score_scale),
                "selected_bandwidth": p.get("selected_bandwidth", np.nan),
                "median_effective_sample_size": p.get("median_effective_sample_size", np.nan),
                "projection_rate": p.get("projection_rate", np.nan),
                "pid_cap_or_floor_share": p.get("pid_cap_or_floor_share", np.nan),
                "gate_share_uniform": p.get("gate_share_uniform", np.nan),
            }
        )
        for j in range(len(test_scores)):
            point_rows.append(
                {
                    "dataset": spec.name,
                    "origin": origin,
                    "method": method,
                    "t": int(index[j]),
                    "phase_bin": int(bins[j]),
                    "covered": int(covered[j]),
                    "width": float(upper[j] - lower[j]),
                    "normalized_interval_score": float(iscore[j] / score_scale),
                }
            )
    return summary_rows, point_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-sensitivity", action="store_true", help="omit the PID learning rate check")
    parser.add_argument("--only", default=None, help="run one dataset by name (for testing)")
    parser.add_argument("--gamma", type=float, default=None, help="ACI learning rate for the learning-rate check")
    args = parser.parse_args()
    global GAMMA
    fast = args.gamma is not None
    if fast:
        GAMMA = args.gamma

    summary_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    for spec in series_specs():
        if args.only and spec.name != args.only:
            continue
        values = load_series(spec)
        for origin, fraction in enumerate(FRACTIONS, start=1):
            s, p = evaluate_origin_v2(spec, values, origin, fraction, not args.skip_sensitivity, fast)
            summary_rows.extend(s)
            point_rows.extend(p)
        print(f"Finished {spec.name}", flush=True)

    suffix = "" if not args.only else "_" + args.only.replace(" ", "_").replace(".", "")
    if fast:
        suffix = f"_gamma{args.gamma}" + suffix
    pd.DataFrame(summary_rows).to_csv(RESULTS / f"rolling_origin_v2_raw{suffix}.csv", index=False)
    pd.DataFrame(point_rows).to_csv(RESULTS / f"rolling_origin_v2_points{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
