"""
Additional real-data benchmark: multi-window adaptive ACI.

This benchmark is a transparent online baseline inspired by strongly adaptive
conformal prediction. It runs several rolling residual windows in parallel and
uses exponentially weighted online losses to combine their interval widths.
The goal is not to reproduce one external implementation exactly, but to test
whether spectral ACI remains competitive against a stronger adaptive baseline
than a single-window ACI rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

import realdata_electricity as germany
import realdata_us_fred_electricity as electricity
import realdata_us_fred_gasoline as gasoline
import realdata_us_seattle_weather as seattle
from simulation_study import (
    RESULTS,
    SimulationConfig,
    aci_intervals,
    choose_spectral_bandwidth,
    equal_interval,
    local_spectral_features,
    spectral_aci_intervals,
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    load_data: Callable[[], pd.DataFrame]
    fit_predict: Callable[[pd.DataFrame, int], np.ndarray]
    period: int
    window: int
    rolling_windows: tuple[int, ...]
    spectral_bandwidth_grid: tuple[float, ...]


def germany_load_data() -> pd.DataFrame:
    df = germany.load_data()
    return df.rename(columns={"Consumption": "value"})


def germany_fit_predict(df: pd.DataFrame, train_end: int) -> np.ndarray:
    x_train = germany.design_matrix(df.iloc[:train_end])
    y_train = df.iloc[:train_end]["value"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
    return germany.design_matrix(df) @ beta


def multiwindow_aci_intervals(
    initial_resid: np.ndarray,
    test_resid: np.ndarray,
    cfg: SimulationConfig,
    windows: tuple[int, ...],
    eta: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Online mixture of ACI quantiles from several rolling windows."""
    history = list(float(x) for x in initial_resid)
    alpha_t = cfg.alpha
    expert_weights = np.ones(len(windows), dtype=float) / len(windows)
    q_values = []
    covered = []

    for resid in test_resid:
        tmp_cfg = SimulationConfig(alpha=max(0.005, min(0.50, alpha_t)))
        expert_q = []
        for window in windows:
            available = np.asarray(history[-window:] if window > 0 else history, dtype=float)
            expert_q.append(equal_interval(available, tmp_cfg))
        expert_q = np.asarray(expert_q, dtype=float)

        q = float(np.sum(expert_weights * expert_q))
        miss = float(resid > q)
        q_values.append(q)
        covered.append(1.0 - miss)

        # Interval-score-like loss: reward narrow widths, heavily penalize misses.
        scale = max(float(np.median(np.asarray(history, dtype=float))), 1e-8)
        losses = expert_q / scale + (2.0 / cfg.alpha) * np.maximum(resid - expert_q, 0.0) / scale
        expert_weights *= np.exp(-eta * losses)
        if expert_weights.sum() <= 0 or not np.isfinite(expert_weights.sum()):
            expert_weights = np.ones(len(windows), dtype=float) / len(windows)
        else:
            expert_weights /= expert_weights.sum()

        alpha_t = max(0.005, min(0.50, alpha_t + cfg.aci_gamma * (cfg.alpha - miss)))
        history.append(float(resid))

    return np.asarray(q_values), np.asarray(covered)


def evaluate_dataset(spec: DatasetSpec) -> pd.DataFrame:
    df = spec.load_data()
    n = len(df)
    train_end = int(0.60 * n)
    cal_end = int(0.80 * n)
    cfg = SimulationConfig(
        alpha=0.10,
        spectral_bandwidth_grid=spec.spectral_bandwidth_grid,
        aci_gamma=0.02,
    )

    df["pred"] = spec.fit_predict(df, train_end)
    df["resid"] = np.abs(df["value"] - df["pred"])

    features = local_spectral_features(df["value"].to_numpy(dtype=float), period=spec.period, window=spec.window)
    cal_resid = df.iloc[train_end:cal_end]["resid"].to_numpy(dtype=float)
    cal_features = features[train_end:cal_end]
    test_resid = df.iloc[cal_end:]["resid"].to_numpy(dtype=float)
    test_features = features[cal_end:]

    selected_bandwidth = choose_spectral_bandwidth(cal_resid, cal_features, cfg)
    practical_bounds = (0.005, 0.50)
    aci_q, _ = aci_intervals(cal_resid, test_resid, cfg, alpha_bounds=practical_bounds)
    spec_aci_q, _, spec_aci_n_eff = spectral_aci_intervals(
        cal_resid, cal_features, test_resid, test_features, cfg, selected_bandwidth,
        alpha_bounds=practical_bounds,
    )
    multi_q, _ = multiwindow_aci_intervals(cal_resid, test_resid, cfg, spec.rolling_windows)

    rows = []
    methods = {
        "ACI": (aci_q, np.full_like(aci_q, np.nan, dtype=float), np.nan),
        "Multi-window ACI": (multi_q, np.full_like(multi_q, np.nan, dtype=float), np.nan),
        "Spectral ACI": (spec_aci_q, spec_aci_n_eff, selected_bandwidth),
    }
    for method, (q_values, n_eff, bandwidth) in methods.items():
        covered = test_resid <= q_values
        rows.append(
            {
                "dataset": spec.name,
                "method": method,
                "coverage": float(np.mean(covered)),
                "avg_width": float(np.mean(2 * q_values)),
                "median_width": float(np.median(2 * q_values)),
                "avg_n_eff": float(np.nanmean(n_eff)) if np.isfinite(n_eff).any() else np.nan,
                "bandwidth": bandwidth,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    specs = [
        DatasetSpec(
            name="U.S. utilities",
            load_data=electricity.load_data,
            fit_predict=electricity.fit_predict,
            period=12,
            window=96,
            rolling_windows=(24, 48, 96, 120, 10_000),
            spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        ),
        DatasetSpec(
            name="U.S. gasoline",
            load_data=gasoline.load_data,
            fit_predict=gasoline.fit_predict,
            period=52,
            window=208,
            rolling_windows=(26, 52, 104, 156, 10_000),
            spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        ),
        DatasetSpec(
            name="Seattle weather",
            load_data=seattle.load_data,
            fit_predict=seattle.fit_predict,
            period=365,
            window=730,
            rolling_windows=(30, 90, 180, 365, 10_000),
            spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        ),
        DatasetSpec(
            name="German electricity",
            load_data=germany_load_data,
            fit_predict=germany_fit_predict,
            period=7,
            window=180,
            rolling_windows=(30, 90, 180, 365, 10_000),
            spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        ),
    ]

    out = pd.concat([evaluate_dataset(spec) for spec in specs], ignore_index=True)
    out.to_csv(RESULTS / "realdata_multiwindow_aci_benchmark.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()
