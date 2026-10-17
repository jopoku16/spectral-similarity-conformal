"""Which past times do the spectral features regard as close?

The features are the sum-normalised squared modulus of the discrete Fourier
transform at the first six frequencies of a trailing window.  The modulus is
unchanged by a circular shift of the window, so the features carry little
information about the phase within a season.  This script measures it.

For each of the nine series (with the window used in the benchmark) and for a
pure sinusoid, it reports the median distance between the feature at time t and
the feature at time t minus L, for L equal to 1, half the nominal period, one
period and two periods.  It also reports window / period, the position of the
seasonal frequency among the DFT ordinates of the window; the features keep
ordinates 1 to 6 only.

Output: results/feature_lag_diagnostic.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_rolling_origin import load_series, series_specs
from simulation_study import RESULTS, local_spectral_features


def lag_distances(features: np.ndarray, lags: list[int], window: int, min_points: int = 30) -> list[float]:
    """Median distance between the feature at t and at t - lag, over every t with both windows full.

    A feature is computed from a full window only from index ``window`` onwards, so t runs from
    ``window + lag`` to the end.  If fewer than ``min_points`` times remain, the value is NaN.
    """
    out = []
    for lag in lags:
        idx = np.arange(window + lag, len(features))
        if len(idx) < min_points:
            out.append(float("nan"))
            continue
        out.append(float(np.median(np.linalg.norm(features[idx] - features[idx - lag], axis=1))))
    return out


def main() -> None:
    rows = []
    for spec in series_specs():
        values = load_series(spec)
        features = local_spectral_features(values, spec.period, window=spec.spectral_window)
        period = spec.period
        lags = [1, max(period // 2, 1), period, 2 * period]
        d = lag_distances(features, lags, spec.spectral_window)
        rows.append(
            {
                "series": spec.name,
                "period": period,
                "window": spec.spectral_window,
                "window_over_period": spec.spectral_window / period,
                "seasonal_ordinate_retained": 1 <= round(spec.spectral_window / period) <= 6
                and abs(spec.spectral_window / period - round(spec.spectral_window / period)) < 0.05,
                "lag_1": d[0],
                "lag_half_period": d[1],
                "lag_one_period": d[2],
                "lag_two_periods": d[3],
                "one_period_farther_than_half": d[2] > d[1] if np.isfinite(d[2]) and np.isfinite(d[1]) else None,
            }
        )
    # A noiseless-trend sinusoid with period 12 and a window of 96, for reference.
    t = np.arange(1200)
    rng = np.random.default_rng(1)
    y = np.sin(2 * np.pi * t / 12) + 0.002 * t + 0.1 * rng.normal(size=len(t))
    features = local_spectral_features(y, 12, window=96)
    d = lag_distances(features, [1, 6, 12, 24], 96)
    rows.append(
        {
            "series": "Synthetic sinusoid (period 12, trend, noise)",
            "period": 12,
            "window": 96,
            "window_over_period": 8.0,
            "seasonal_ordinate_retained": False,
            "lag_1": d[0],
            "lag_half_period": d[1],
            "lag_one_period": d[2],
            "lag_two_periods": d[3],
            "one_period_farther_than_half": d[2] > d[1] if np.isfinite(d[2]) and np.isfinite(d[1]) else None,
        }
    )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "feature_lag_diagnostic.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
