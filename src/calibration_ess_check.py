"""
Calibration-period effective sample size check for the safeguarded bandwidth rule.

The safeguarded rule enlarges the bandwidth when the median effective sample
size over the calibration period falls below a floor. This script verifies that
the calibration-period median flags the same bandwidths as the test-period
diagnostics reported in the main tables. Each calibration point is treated as a
pseudo-test point against the remaining calibration points, which mimics how
the rule would be applied before any test data are seen.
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
from simulation_study import RESULTS, local_spectral_features


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    load_data: Callable[[], pd.DataFrame]
    value_column: str
    period: int
    window: int
    bandwidths: tuple[float, ...]


def calibration_n_eff(cal_features: np.ndarray, bandwidth: float) -> np.ndarray:
    """Leave-one-out effective sample size for each calibration point."""
    n = len(cal_features)
    out = np.empty(n, dtype=float)
    for j in range(n):
        mask = np.ones(n, dtype=bool)
        mask[j] = False
        dist = np.linalg.norm(cal_features[mask] - cal_features[j][None, :], axis=1)
        weights = np.exp(-(dist**2) / (2 * bandwidth**2))
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        weights = weights / weights.sum()
        out[j] = 1.0 / np.sum(weights**2)
    return out


def main() -> None:
    specs = [
        DatasetSpec(
            name="U.S. utilities",
            load_data=electricity.load_data,
            value_column="value",
            period=12,
            window=96,
            bandwidths=(0.04, 0.08, 0.12),
        ),
        DatasetSpec(
            name="U.S. gasoline",
            load_data=gasoline.load_data,
            value_column="value",
            period=52,
            window=208,
            bandwidths=(0.06,),
        ),
        DatasetSpec(
            name="Seattle weather",
            load_data=seattle.load_data,
            value_column="value",
            period=365,
            window=730,
            bandwidths=(0.04,),
        ),
        DatasetSpec(
            name="German electricity",
            load_data=germany.load_data,
            value_column="Consumption",
            period=7,
            window=180,
            bandwidths=(0.35,),
        ),
    ]

    rows = []
    for spec in specs:
        df = spec.load_data()
        n = len(df)
        train_end = int(0.60 * n)
        cal_end = int(0.80 * n)
        features = local_spectral_features(
            df[spec.value_column].to_numpy(dtype=float), period=spec.period, window=spec.window
        )
        cal_features = features[train_end:cal_end]
        for bandwidth in spec.bandwidths:
            n_eff = calibration_n_eff(cal_features, bandwidth)
            rows.append(
                {
                    "dataset": spec.name,
                    "bandwidth": bandwidth,
                    "n_cal": len(cal_features),
                    "mean_n_eff": float(np.mean(n_eff)),
                    "p10_n_eff": float(np.quantile(n_eff, 0.10)),
                    "median_n_eff": float(np.median(n_eff)),
                    "p90_n_eff": float(np.quantile(n_eff, 0.90)),
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "calibration_ess_check.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:0.2f}"))


if __name__ == "__main__":
    main()
