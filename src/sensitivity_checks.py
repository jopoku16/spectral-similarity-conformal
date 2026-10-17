"""
Sensitivity checks for the real-data spectral ACI experiments.

The goal is to check whether the empirical conclusions depend too strongly on
one bandwidth or one adaptive learning rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import realdata_us_fred_electricity as electricity
import realdata_us_fred_gasoline as gasoline
import realdata_us_seattle_weather as seattle
from simulation_study import RESULTS, SimulationConfig, local_spectral_features, spectral_aci_intervals


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    load_data: Callable[[], pd.DataFrame]
    fit_predict: Callable[[pd.DataFrame, int], np.ndarray]
    period: int
    window: int
    rolling_window: int
    exp_half_life: float
    selected_bandwidth: float
    bandwidth_values: tuple[float, ...]


def evaluate_spec(spec: DatasetSpec, bandwidth: float, gamma: float) -> dict[str, float | str]:
    df = spec.load_data()
    n = len(df)
    train_end = int(0.60 * n)
    cal_end = int(0.80 * n)
    cfg = SimulationConfig(
        alpha=0.10,
        rolling_window=spec.rolling_window,
        exp_half_life=spec.exp_half_life,
        spectral_bandwidth_grid=spec.bandwidth_values,
        aci_gamma=gamma,
    )

    df["pred"] = spec.fit_predict(df, train_end)
    df["resid"] = np.abs(df["value"] - df["pred"])
    features = local_spectral_features(df["value"].to_numpy(dtype=float), period=spec.period, window=spec.window)

    cal_resid = df.iloc[train_end:cal_end]["resid"].to_numpy(dtype=float)
    cal_features = features[train_end:cal_end]
    test = df.iloc[cal_end:].copy()
    test_resid = test["resid"].to_numpy(dtype=float)
    test_features = features[cal_end:]

    q_values, _, n_eff = spectral_aci_intervals(
        cal_resid, cal_features, test_resid, test_features, cfg, bandwidth,
        alpha_bounds=(0.005, 0.50),
    )
    covered = test_resid <= q_values
    width = 2 * q_values

    return {
        "dataset": spec.name,
        "bandwidth": bandwidth,
        "gamma": gamma,
        "coverage": float(np.mean(covered)),
        "avg_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "mean_n_eff": float(np.mean(n_eff)),
        "p10_n_eff": float(np.quantile(n_eff, 0.10)),
        "median_n_eff": float(np.median(n_eff)),
    }


def main() -> None:
    specs = [
        DatasetSpec(
            name="U.S. utilities",
            load_data=electricity.load_data,
            fit_predict=electricity.fit_predict,
            period=12,
            window=96,
            rolling_window=120,
            exp_half_life=60.0,
            selected_bandwidth=0.04,
            bandwidth_values=(0.04, 0.08, 0.12),
        ),
        DatasetSpec(
            name="U.S. gasoline",
            load_data=gasoline.load_data,
            fit_predict=gasoline.fit_predict,
            period=52,
            window=208,
            rolling_window=156,
            exp_half_life=52.0,
            selected_bandwidth=0.06,
            bandwidth_values=(0.04, 0.06, 0.08),
        ),
        DatasetSpec(
            name="Seattle weather",
            load_data=seattle.load_data,
            fit_predict=seattle.fit_predict,
            period=365,
            window=730,
            rolling_window=365,
            exp_half_life=90.0,
            selected_bandwidth=0.04,
            bandwidth_values=(0.04, 0.08, 0.12),
        ),
    ]

    rows = []
    for spec in specs:
        for bandwidth in spec.bandwidth_values:
            rows.append(evaluate_spec(spec, bandwidth=bandwidth, gamma=0.02))
        for gamma in (0.01, 0.04):
            rows.append(evaluate_spec(spec, bandwidth=spec.selected_bandwidth, gamma=gamma))

    out = pd.DataFrame(rows)
    out = out.sort_values(["dataset", "bandwidth", "gamma"]).reset_index(drop=True)
    out.to_csv(RESULTS / "realdata_sensitivity_checks.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()
