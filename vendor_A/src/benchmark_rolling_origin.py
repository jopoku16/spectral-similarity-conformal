"""Rolling-origin benchmark for spectral adaptive conformal prediction.

The benchmark uses nine public univariate series.  Every feature and forecast at
time t uses observations available before t.  Four forecast origins are used
for each series.  The script compares split conformal, ACI, the EWA version of
AgACI, spectral ACI, and the effective-sample-size safeguarded spectral ACI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from simulation_study import (
    SimulationConfig,
    choose_spectral_bandwidth,
    equal_interval,
    local_spectral_features,
    spectral_aci_intervals,
)


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SeriesSpec:
    name: str
    path: Path
    value_column: str
    period: int
    spectral_window: int


def load_series(spec: SeriesSpec) -> np.ndarray:
    frame = pd.read_csv(spec.path)
    values = pd.to_numeric(frame[spec.value_column], errors="coerce")
    values = values.interpolate(limit_direction="both").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values remain in {spec.name}")
    return values


def design_matrix(values: np.ndarray, period: int) -> np.ndarray:
    """Build a simple causal one-step forecasting design."""
    n = len(values)
    t = np.arange(n, dtype=float)
    scaled_t = t / max(n - 1, 1)
    cols = [np.ones(n), scaled_t]
    harmonics = min(2, max(1, period // 2))
    for k in range(1, harmonics + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    for lag in sorted({1, max(2, period)}):
        lagged = np.full(n, np.nan)
        lagged[lag:] = values[:-lag]
        cols.append(lagged)
    return np.column_stack(cols)


def fit_one_step_forecast(values: np.ndarray, period: int, train_end: int) -> np.ndarray:
    x = design_matrix(values, period)
    valid = np.isfinite(x).all(axis=1) & (np.arange(len(values)) < train_end)
    x_train = x[valid].copy()
    x_all = x.copy()
    center = np.mean(x_train[:, 1:], axis=0)
    scale = np.std(x_train[:, 1:], axis=0)
    scale[scale < 1e-8] = 1.0
    x_train[:, 1:] = (x_train[:, 1:] - center) / scale
    x_all[:, 1:] = (x_all[:, 1:] - center) / scale
    beta, *_ = np.linalg.lstsq(x_train, values[valid], rcond=None)
    x_all = np.where(np.isfinite(x_all), x_all, 0.0)
    return x_all @ beta


def interval_score(errors: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    width = upper - lower
    below = np.maximum(lower - errors, 0.0)
    above = np.maximum(errors - upper, 0.0)
    return width + (2.0 / alpha) * (below + above)


def projected_aci_bounds(
    initial_scores: np.ndarray,
    test_scores: np.ndarray,
    alpha: float,
    gamma: float,
    bounds: tuple[float, float] = (0.005, 0.50),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Finite practical ACI rule with an explicit projection step."""
    history = list(float(x) for x in initial_scores)
    alpha_t = alpha
    radii: list[float] = []
    projections = 0
    for score in test_scores:
        cfg = SimulationConfig(alpha=alpha_t)
        radius = equal_interval(np.asarray(history, dtype=float), cfg)
        miss = float(score > radius)
        radii.append(radius)
        proposed = alpha_t + gamma * (alpha - miss)
        updated = float(np.clip(proposed, bounds[0], bounds[1]))
        projections += int(updated != proposed)
        alpha_t = updated
        history.append(float(score))
    radius_array = np.asarray(radii)
    return -radius_array, radius_array, projections / max(len(test_scores), 1)


def projected_spectral_bounds(
    initial_scores: np.ndarray,
    initial_features: np.ndarray,
    test_scores: np.ndarray,
    test_features: np.ndarray,
    cfg: SimulationConfig,
    bandwidth: float,
    bounds: tuple[float, float] = (0.005, 0.50),
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Finite spectral ACI rule with an explicit projection step."""
    from simulation_study import spectral_interval

    score_history = list(float(x) for x in initial_scores)
    feature_history = [np.asarray(x, dtype=float) for x in initial_features]
    alpha_t = cfg.alpha
    radii: list[float] = []
    ess_values: list[float] = []
    projections = 0
    for score, feature in zip(test_scores, test_features):
        radius, ess = spectral_interval(
            np.asarray(score_history),
            np.vstack(feature_history),
            np.asarray(feature),
            SimulationConfig(alpha=alpha_t),
            bandwidth=bandwidth,
        )
        miss = float(score > radius)
        radii.append(radius)
        ess_values.append(ess)
        proposed = alpha_t + cfg.aci_gamma * (cfg.alpha - miss)
        updated = float(np.clip(proposed, bounds[0], bounds[1]))
        projections += int(updated != proposed)
        alpha_t = updated
        score_history.append(float(score))
        feature_history.append(np.asarray(feature, dtype=float))
    radius_array = np.asarray(radii)
    return (
        -radius_array,
        radius_array,
        float(np.median(ess_values)),
        projections / max(len(test_scores), 1),
    )


def pinball_loss(y: float, prediction: np.ndarray, tau: float) -> np.ndarray:
    error = y - prediction
    return np.where(error >= 0.0, tau * error, (tau - 1.0) * error)


def agaci_ewa_bounds(
    initial_scores: np.ndarray,
    test_scores: np.ndarray,
    signed_errors: np.ndarray,
    alpha: float,
    gammas: tuple[float, ...] = (0.001, 0.005, 0.01, 0.02, 0.05),
    eta: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """EWA expert aggregation version of AgACI for symmetric base intervals.

    Each expert is an ACI rule with a different learning rate.  Lower and upper
    endpoints are aggregated separately with pinball loss, as in AgACI.
    """
    history = list(float(x) for x in initial_scores)
    expert_alpha = np.full(len(gammas), alpha, dtype=float)
    lower_weights = np.full(len(gammas), 1.0 / len(gammas), dtype=float)
    upper_weights = lower_weights.copy()
    lowers: list[float] = []
    uppers: list[float] = []

    for score, error in zip(test_scores, signed_errors):
        expert_radii = []
        for level in expert_alpha:
            practical_level = float(np.clip(level, 0.005, 0.50))
            expert_radii.append(
                equal_interval(np.asarray(history, dtype=float), SimulationConfig(alpha=practical_level))
            )
        expert_radii = np.asarray(expert_radii)
        expert_lower = -expert_radii
        expert_upper = expert_radii
        lower = float(np.sum(lower_weights * expert_lower))
        upper = float(np.sum(upper_weights * expert_upper))
        lowers.append(lower)
        uppers.append(upper)

        scale = max(float(np.median(np.asarray(history, dtype=float))), 1e-8)
        lower_loss = pinball_loss(float(error), expert_lower, alpha / 2.0) / scale
        upper_loss = pinball_loss(float(error), expert_upper, 1.0 - alpha / 2.0) / scale
        lower_weights *= np.exp(-eta * np.clip(lower_loss, 0.0, 50.0))
        upper_weights *= np.exp(-eta * np.clip(upper_loss, 0.0, 50.0))
        lower_weights /= lower_weights.sum()
        upper_weights /= upper_weights.sum()

        expert_miss = (score > expert_radii).astype(float)
        expert_alpha += np.asarray(gammas) * (alpha - expert_miss)
        expert_alpha = np.clip(expert_alpha, 0.005, 0.50)
        history.append(float(score))

    return np.asarray(lowers), np.asarray(uppers)


def calibration_median_ess(features: np.ndarray, bandwidth: float) -> float:
    values = []
    for index in range(len(features)):
        others = np.delete(features, index, axis=0)
        distance = np.linalg.norm(others - features[index][None, :], axis=1)
        weights = np.exp(-(distance**2) / (2.0 * bandwidth**2))
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        weights /= weights.sum()
        values.append(1.0 / np.sum(weights**2))
    return float(np.median(values))


def safeguarded_bandwidth(features: np.ndarray, selected: float, grid: tuple[float, ...], floor: float = 20.0) -> float:
    ordered = sorted(set(grid))
    candidates = [value for value in ordered if value >= selected]
    for value in candidates:
        if calibration_median_ess(features, value) >= floor:
            return value
    # Uniform weighting is the final fallback when the grid cannot meet the floor.
    return float("inf")


def evaluate_origin(spec: SeriesSpec, values: np.ndarray, origin: int, origin_fraction: float) -> list[dict[str, object]]:
    n = len(values)
    calibration_length = max(20, int(round(0.20 * n)))
    test_length = max(10, int(round(0.10 * n)))
    test_start = int(round(origin_fraction * n))
    test_end = min(n, test_start + test_length)
    train_end = test_start - calibration_length
    minimum_train_end = spec.period + 20
    if train_end <= minimum_train_end or test_end - test_start < 5:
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

    grid = (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
    cfg = SimulationConfig(alpha=0.10, aci_gamma=0.005, spectral_bandwidth_grid=grid)
    selected = choose_spectral_bandwidth(cal_scores, cal_features, cfg)
    safe = safeguarded_bandwidth(cal_features, selected, grid)

    split_radius = equal_interval(cal_scores, cfg)
    aci_lower, aci_upper, aci_projection = projected_aci_bounds(
        cal_scores, test_scores, cfg.alpha, cfg.aci_gamma
    )
    methods: dict[str, tuple[np.ndarray, np.ndarray, float, float, float]] = {
        "Split": (
            np.full(len(test_scores), -split_radius),
            np.full(len(test_scores), split_radius),
            np.nan,
            np.nan,
            0.0,
        ),
        "Projected ACI": (aci_lower, aci_upper, np.nan, np.nan, aci_projection),
        "AgACI-EWA": (*agaci_ewa_bounds(cal_scores, test_scores, test_errors, cfg.alpha), np.nan, np.nan, np.nan),
    }

    for label, bandwidth in (("Projected Spectral ACI", selected), ("Safe Projected Spectral ACI", safe)):
        lower, upper, median_ess, projection_rate = projected_spectral_bounds(
            cal_scores, cal_features, test_scores, test_features, cfg, bandwidth
        )
        methods[label] = (lower, upper, bandwidth, median_ess, projection_rate)

    rows: list[dict[str, object]] = []
    score_scale = max(float(np.median(cal_scores)), 1e-8)
    for method, (lower, upper, bandwidth, median_ess, projection_rate) in methods.items():
        covered = (test_errors >= lower) & (test_errors <= upper)
        scores_out = interval_score(test_errors, lower, upper, cfg.alpha)
        rows.append(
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
                "interval_score": float(np.mean(scores_out)),
                "normalized_width": float(np.mean(upper - lower) / score_scale),
                "normalized_interval_score": float(np.mean(scores_out) / score_scale),
                "selected_bandwidth": bandwidth,
                "median_effective_sample_size": median_ess,
                "projection_rate": projection_rate,
            }
        )
    return rows


def series_specs() -> list[SeriesSpec]:
    benchmark = DATA / "benchmark"
    return [
        SeriesSpec("U.S. utilities", DATA / "fred_us_electric_power_generation.csv", "IPG2211A2N", 12, 96),
        SeriesSpec("U.S. gasoline", DATA / "fred_us_regular_gasoline_price.csv", "GASREGW", 52, 208),
        SeriesSpec("Seattle temperature", DATA / "seattle_weather.csv", "temp_max", 365, 730),
        SeriesSpec("German electricity", DATA / "opsd_germany_daily.csv", "Consumption", 7, 180),
        SeriesSpec("Mauna Loa CO2", benchmark / "co2_weekly.csv", "value", 52, 156),
        SeriesSpec("Sunspots", benchmark / "sunspots_annual.csv", "value", 11, 55),
        SeriesSpec("El Nino", benchmark / "elnino_monthly.csv", "value", 12, 72),
        SeriesSpec("U.S. real GDP", benchmark / "realgdp_quarterly.csv", "value", 4, 40),
        SeriesSpec("Nile flow", benchmark / "nile_annual.csv", "value", 10, 40),
    ]


def main() -> None:
    rows: list[dict[str, object]] = []
    fractions = (0.55, 0.65, 0.75, 0.85)
    for spec in series_specs():
        values = load_series(spec)
        for origin, fraction in enumerate(fractions, start=1):
            rows.extend(evaluate_origin(spec, values, origin, fraction))
        print(f"Finished {spec.name}")

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "rolling_origin_benchmark_raw.csv", index=False)

    summary = (
        raw.groupby(["dataset", "method"], as_index=False)
        .agg(
            mean_coverage=("coverage", "mean"),
            sd_coverage=("coverage", "std"),
            mean_width=("average_width", "mean"),
            mean_interval_score=("interval_score", "mean"),
            mean_normalized_width=("normalized_width", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            worst_origin_coverage=("coverage", "min"),
            mean_median_ess=("median_effective_sample_size", "mean"),
            mean_projection_rate=("projection_rate", "mean"),
        )
    )
    summary.to_csv(RESULTS / "rolling_origin_benchmark_summary.csv", index=False)

    overall = (
        raw.assign(absolute_coverage_error=lambda frame: (frame["coverage"] - 0.90).abs())
        .groupby("method", as_index=False)
        .agg(
            mean_absolute_coverage_error=("absolute_coverage_error", "mean"),
            mean_coverage=("coverage", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            origins=("coverage", "size"),
        )
        .sort_values("mean_absolute_coverage_error")
    )
    overall.to_csv(RESULTS / "rolling_origin_benchmark_overall.csv", index=False)
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
