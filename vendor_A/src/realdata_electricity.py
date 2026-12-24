
"""
Real-data experiment: daily German electricity consumption.

Data source: Open Power System Data daily Germany dataset mirror.
The task is one-day-ahead prediction of daily electricity consumption.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from simulation_study import (
    FIGURES,
    RESULTS,
    SimulationConfig,
    aci_intervals,
    choose_spectral_bandwidth,
    equal_interval,
    exp_weighted_interval,
    local_spectral_features,
    rolling_interval,
    spectral_aci_intervals,
    spectral_interval,
    _scale,
    _svg_polyline,
    _write_svg,
)

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "opsd_germany_daily.csv"


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    t = df["t"].to_numpy(dtype=float)
    dow = df["dayofweek"].to_numpy(dtype=float)
    cols = [np.ones(len(df)), t / 365.25]
    for k in range(1, 4):
        cols.append(np.sin(2 * np.pi * k * t / 365.25))
        cols.append(np.cos(2 * np.pi * k * t / 365.25))
    cols.append(np.sin(2 * np.pi * dow / 7.0))
    cols.append(np.cos(2 * np.pi * dow / 7.0))
    cols.append(df["lag1"].to_numpy(dtype=float))
    cols.append(df["lag7"].to_numpy(dtype=float))
    return np.column_stack(cols)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["Date"])
    df = df[["Date", "Consumption"]].dropna().copy()
    df = df.sort_values("Date").reset_index(drop=True)
    df["t"] = np.arange(len(df))
    df["dayofweek"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["season"] = ((df["month"] % 12) // 3).astype(int)
    df["lag1"] = df["Consumption"].shift(1)
    df["lag7"] = df["Consumption"].shift(7)
    df = df.dropna().reset_index(drop=True)
    df["t"] = np.arange(len(df))
    return df


def fit_predict(df: pd.DataFrame, train_end: int) -> np.ndarray:
    x_train = design_matrix(df.iloc[:train_end])
    y_train = df.iloc[:train_end]["Consumption"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
    return design_matrix(df) @ beta


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_data()
    n = len(df)
    train_end = int(0.60 * n)
    cal_end = int(0.80 * n)
    cfg = SimulationConfig(
        alpha=0.10,
        rolling_window=365,
        exp_half_life=180.0,
        spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        aci_gamma=0.02,
    )

    df["pred"] = fit_predict(df, train_end)
    df["resid"] = np.abs(df["Consumption"] - df["pred"])

    features = local_spectral_features(df["Consumption"].to_numpy(dtype=float), period=7, window=180)

    cal = df.iloc[train_end:cal_end]
    test = df.iloc[cal_end:].copy()
    cal_resid = cal["resid"].to_numpy(dtype=float)
    cal_times = cal["t"].to_numpy(dtype=int)
    cal_features = features[train_end:cal_end]
    test_resid = test["resid"].to_numpy(dtype=float)
    test_features = features[cal_end:]

    split_q = equal_interval(cal_resid, cfg)
    selected_bandwidth = choose_spectral_bandwidth(cal_resid, cal_features, cfg)
    practical_bounds = (0.005, 0.50)
    aci_q_values, _ = aci_intervals(cal_resid, test_resid, cfg, alpha_bounds=practical_bounds)
    spectral_aci_q_values, _, spectral_aci_n_eff = spectral_aci_intervals(
        cal_resid, cal_features, test_resid, test_features, cfg, selected_bandwidth,
        alpha_bounds=practical_bounds,
    )

    rows = []
    detail_rows = []
    for test_pos, (idx, row) in enumerate(test.iterrows()):
        t = int(row["t"])
        truth = float(row["Consumption"])
        pred = float(row["pred"])
        err = abs(truth - pred)
        q_roll = rolling_interval(cal_resid, cal_times, t, cfg)
        q_exp = exp_weighted_interval(cal_resid, cal_times, t, cfg)
        q_spec, n_eff = spectral_interval(cal_resid, cal_features, features[idx], cfg, bandwidth=selected_bandwidth)
        q_aci = float(aci_q_values[test_pos])
        q_spec_aci = float(spectral_aci_q_values[test_pos])
        n_eff_spec_aci = float(spectral_aci_n_eff[test_pos])

        qs = {
            "split": split_q,
            "rolling": q_roll,
            "exponential": q_exp,
            "aci": q_aci,
            "spectral": q_spec,
            "spectral_aci": q_spec_aci,
        }
        for method, q in qs.items():
            rows.append(
                {
                    "method": method,
                    "date": row["Date"],
                    "t": t,
                    "covered": float(err <= q),
                    "width": 2 * q,
                    "season": int(row["season"]),
                    "n_eff": n_eff if method == "spectral" else (n_eff_spec_aci if method == "spectral_aci" else np.nan),
                    "spectral_bandwidth": selected_bandwidth if method in {"spectral", "spectral_aci"} else np.nan,
                }
            )
        detail_rows.append(
            {
                "date": row["Date"],
                "y": truth,
                "pred": pred,
                "split_lower": pred - split_q,
                "split_upper": pred + split_q,
                "aci_lower": pred - q_aci,
                "aci_upper": pred + q_aci,
                "spectral_aci_lower": pred - q_spec_aci,
                "spectral_aci_upper": pred + q_spec_aci,
            }
        )

    results = pd.DataFrame(rows)
    detail = pd.DataFrame(detail_rows)
    overall = (
        results.groupby("method", as_index=False)
        .agg(
            coverage=("covered", "mean"),
            avg_width=("width", "mean"),
            median_width=("width", "median"),
            avg_n_eff=("n_eff", "mean"),
            avg_bandwidth=("spectral_bandwidth", "mean"),
        )
        .sort_values("method")
    )
    by_season = (
        results.groupby(["method", "season"], as_index=False)
        .agg(coverage=("covered", "mean"), avg_width=("width", "mean"))
        .sort_values(["method", "season"])
    )
    return results, overall, by_season, detail


def plot_detail(detail: pd.DataFrame) -> None:
    # Use the last 365 days for a readable figure.
    d = detail.tail(365).copy()
    width, height = 1050, 460
    left, right, top, bottom = 70, 25, 45, 405
    x = _scale(np.arange(len(d), dtype=float), 0, len(d) - 1, left, width - right)
    cols = ["y", "pred", "split_lower", "split_upper", "spectral_aci_lower", "spectral_aci_upper"]
    y_min = min(float(d[c].min()) for c in cols)
    y_max = max(float(d[c].max()) for c in cols)
    pad = 0.05 * (y_max - y_min)
    y_min, y_max = y_min - pad, y_max + pad

    def sy(col: str) -> np.ndarray:
        return _scale(d[col].to_numpy(dtype=float), y_min, y_max, bottom, top)

    body = []
    body.append('<text x="70" y="28" class="title">German daily electricity consumption: final test year</text>')
    body.append('<line x1="70" y1="405" x2="1025" y2="405" stroke="#cbd5e0" />')
    body.append('<line x1="70" y1="45" x2="70" y2="405" stroke="#cbd5e0" />')
    body.append(_svg_polyline(x, sy("y"), "#111111", 1.0))
    body.append(_svg_polyline(x, sy("pred"), "#2b6cb0", 1.1))
    body.append(_svg_polyline(x, sy("split_upper"), "#718096", 1.0))
    body.append(_svg_polyline(x, sy("split_lower"), "#718096", 1.0))
    body.append(_svg_polyline(x, sy("spectral_aci_upper"), "#c05621", 1.2))
    body.append(_svg_polyline(x, sy("spectral_aci_lower"), "#c05621", 1.2))
    body.append('<text x="80" y="62" class="small">black: observed</text>')
    body.append('<text x="215" y="62" class="small">blue: forecast</text>')
    body.append('<text x="350" y="62" class="small">gray: split bounds</text>')
    body.append('<text x="515" y="62" class="small">orange: spectral ACI bounds</text>')
    _write_svg(FIGURES / "realdata_electricity_example.svg", "\n".join(body), width, height)


def main() -> None:
    results, overall, by_season, detail = evaluate()
    results.to_csv(RESULTS / "realdata_electricity_raw_results.csv", index=False)
    overall.to_csv(RESULTS / "realdata_electricity_overall_summary.csv", index=False)
    by_season.to_csv(RESULTS / "realdata_electricity_by_season.csv", index=False)
    detail.to_csv(RESULTS / "realdata_electricity_example_path.csv", index=False)
    plot_detail(detail)
    print("Real-data electricity experiment complete")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("\nBy season")
    print(by_season.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()
