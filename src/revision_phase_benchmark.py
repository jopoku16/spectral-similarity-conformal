"""Phase-aware weights on the rolling-origin benchmark (post hoc, added after review).

The spectral features of the main method are blind to seasonal phase.  Here the
weights use the position within the nominal period instead, as the pair
(cos, sin) of 2 pi i / p.  The position is a function of the time index, so it is
known at prediction time and does not depend on any response.  Methods added:

* Phase ACI: Gaussian weights on the circular position only.
* Recency ACI (control): Gaussian weights on the time index alone, which is what
  the spectral weights behave like on the real series (Section 8.2).
* Spectral + phase ACI: product kernel, which is the Gaussian kernel with
  bandwidth one on the concatenated features (Z / b_spectral, phase / b_phase).

The two bandwidths are chosen separately by the validation rule used for the
spectral weights (no joint search).  Each method is run with the plain weighted
quantile and with the finite-sample rank (Corollary 2), so that the quantile
convention is the same for every spectral and phase method.  The rank-corrected
projected spectral ACI is rerun here too, because point-level results are needed
for the phase-bin measure.

Output: results/rolling_v2_phase_raw.csv and rolling_v2_phase_points.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_rolling_origin import fit_one_step_forecast, interval_score, load_series, series_specs
from benchmark_rolling_origin_v2 import ALPHA, FRACTIONS, GAMMA, GRID, fixed_spectral_aci, phase_bin
from simulation_study import RESULTS, SimulationConfig, choose_spectral_bandwidth, local_spectral_features

# Nominal period of the seasonal cycle in index units (weekly and daily series use the
# year length in steps; German electricity uses the day of the week, as in the benchmark).
PHASE_PERIOD = {
    "U.S. utilities": 12.0,
    "U.S. gasoline": 365.25 / 7.0,
    "Seattle temperature": 365.25,
    "German electricity": 7.0,
    "Mauna Loa CO2": 365.25 / 7.0,
    "Sunspots": 11.0,
    "El Nino": 12.0,
    "U.S. real GDP": 4.0,
    "Nile flow": 10.0,
}


def phase_coords(index: np.ndarray, period: float) -> np.ndarray:
    angle = 2.0 * np.pi * np.asarray(index, dtype=float) / period
    return np.column_stack([np.cos(angle), np.sin(angle)])


def main() -> None:
    summary_rows, point_rows = [], []
    for spec in series_specs():
        values = load_series(spec)
        n = len(values)
        period = PHASE_PERIOD[spec.name]
        coords = phase_coords(np.arange(n), period)
        for origin, fraction in enumerate(FRACTIONS, start=1):
            cal_len = max(20, int(round(0.20 * n)))
            test_len = max(10, int(round(0.10 * n)))
            test_start = int(round(fraction * n))
            test_end = min(n, test_start + test_len)
            train_end = test_start - cal_len
            pred = fit_one_step_forecast(values, spec.period, train_end)
            signed = values - pred
            scores = np.abs(signed)
            feats = local_spectral_features(values, spec.period, window=spec.spectral_window)
            cal_s, cal_f, cal_p = scores[train_end:test_start], feats[train_end:test_start], coords[train_end:test_start]
            test_s, test_f, test_p = scores[test_start:test_end], feats[test_start:test_end], coords[test_start:test_end]
            err = signed[test_start:test_end]
            cfg = SimulationConfig(alpha=ALPHA, aci_gamma=GAMMA, spectral_bandwidth_grid=GRID)
            b_spec = choose_spectral_bandwidth(cal_s, cal_f, cfg)
            b_phase = choose_spectral_bandwidth(cal_s, cal_p, cfg)
            # Control: a pure recency kernel on the time index, scaled by the calibration length.
            cal_t = ((np.arange(train_end, test_start) - train_end) / cal_len)[:, None]
            test_t = ((np.arange(test_start, test_end) - train_end) / cal_len)[:, None]
            b_time = choose_spectral_bandwidth(cal_s, cal_t, cfg)
            cal_c = np.hstack([cal_f / b_spec, cal_p / b_phase])
            test_c = np.hstack([test_f / b_spec, test_p / b_phase])
            scale = max(float(np.median(cal_s)), 1e-8)
            bins = phase_bin(np.arange(test_start, test_end), spec.period)
            runs = {
                "Projected Spectral ACI (rank corrected)": (cal_f, test_f, b_spec, True, b_spec),
                "Phase ACI": (cal_p, test_p, b_phase, False, b_phase),
                "Phase ACI (rank corrected)": (cal_p, test_p, b_phase, True, b_phase),
                "Spectral + phase ACI": (cal_c, test_c, 1.0, False, b_phase),
                "Spectral + phase ACI (rank corrected)": (cal_c, test_c, 1.0, True, b_phase),
                "Recency ACI": (cal_t, test_t, b_time, False, b_time),
                "Recency ACI (rank corrected)": (cal_t, test_t, b_time, True, b_time),
            }
            for label, (cf, tf, bw, corrected, shown) in runs.items():
                diag: dict = {}
                r = fixed_spectral_aci(cal_s, cf, test_s, tf, bw, GAMMA, corrected=corrected, diagnostics=diag if corrected else None)
                covered = (err >= -r) & (err <= r)
                score = interval_score(err, -r, r, ALPHA)
                summary_rows.append(
                    {
                        "dataset": spec.name, "origin": origin, "method": label, "n_test": len(test_s),
                        "coverage": float(covered.mean()), "average_width": float(2 * r.mean()),
                        "normalized_width": float(2 * r.mean() / scale),
                        "normalized_interval_score": float(score.mean() / scale),
                        "spectral_bandwidth": b_spec, "phase_bandwidth": b_phase, "time_bandwidth": b_time,
                        "share_target_above_one": float(np.mean(diag["target_above_one"])) if corrected else np.nan,
                        "median_kernel_mass": float(np.median(diag["kernel_mass"])) if corrected else np.nan,
                    }
                )
                for j in range(len(test_s)):
                    point_rows.append(
                        {"dataset": spec.name, "origin": origin, "method": label, "t": int(test_start + j),
                         "phase_bin": int(bins[j]), "covered": int(covered[j])}
                    )
        print("finished", spec.name, flush=True)
    pd.DataFrame(summary_rows).to_csv(RESULTS / "rolling_v2_phase_raw.csv", index=False)
    pd.DataFrame(point_rows).to_csv(RESULTS / "rolling_v2_phase_points.csv", index=False)


if __name__ == "__main__":
    main()
