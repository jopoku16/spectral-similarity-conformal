"""
Real-data experiment: Seattle daily maximum temperature.

Data source: vega-datasets CSV for Seattle weather.
The task is one-step-ahead daily prediction of maximum temperature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from simulation_study import (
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
)

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "seattle_weather.csv"
PAPER_FIGURES = PROJECT / "paper" / "figures"
EXPORT_FIGURES = PROJECT / "exports_for_viewing" / "figures_png"
PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
EXPORT_FIGURES.mkdir(parents=True, exist_ok=True)


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    t = df["t"].to_numpy(dtype=float)
    doy = df["dayofyear"].to_numpy(dtype=float)
    cols = [np.ones(len(df)), t / 365.0, (t / 365.0) ** 2]
    for k in range(1, 4):
        cols.append(np.sin(2 * np.pi * k * doy / 365.25))
        cols.append(np.cos(2 * np.pi * k * doy / 365.25))
    cols.append(df["lag1"].to_numpy(dtype=float))
    cols.append(df["lag7"].to_numpy(dtype=float))
    cols.append(df["lag365"].to_numpy(dtype=float))
    return np.column_stack(cols)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = df.rename(columns={"date": "Date", "temp_max": "value"})
    df = df.dropna().sort_values("Date").reset_index(drop=True)
    df["dayofyear"] = df["Date"].dt.dayofyear
    df["season"] = ((df["Date"].dt.month % 12) // 3).astype(int)
    df["lag1"] = df["value"].shift(1)
    df["lag7"] = df["value"].shift(7)
    df["lag365"] = df["value"].shift(365)
    df = df.dropna().reset_index(drop=True)
    df["t"] = np.arange(len(df))
    return df


def fit_predict(df: pd.DataFrame, train_end: int) -> np.ndarray:
    x_train = design_matrix(df.iloc[:train_end])
    y_train = df.iloc[:train_end]["value"].to_numpy(dtype=float)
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
        exp_half_life=90.0,
        spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35),
        aci_gamma=0.02,
    )

    df["pred"] = fit_predict(df, train_end)
    df["resid"] = np.abs(df["value"] - df["pred"])

    features = local_spectral_features(df["value"].to_numpy(dtype=float), period=365, window=730)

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
        truth = float(row["value"])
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


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def save_both(img: Image.Image, name: str) -> None:
    img.save(PAPER_FIGURES / name)
    img.save(EXPORT_FIGURES / name)


def scale(values: np.ndarray, src_min: float, src_max: float, dst_min: float, dst_max: float) -> np.ndarray:
    if src_max == src_min:
        return np.full_like(values, (dst_min + dst_max) / 2, dtype=float)
    return dst_min + (values - src_min) * (dst_max - dst_min) / (src_max - src_min)


def draw_line(path_name: str, title: str, series: list[tuple[str, np.ndarray, str]], y_label: str = "") -> None:
    width, height = 1200, 650
    left, right, top, bottom = 80, 40, 65, 560
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = font(24)
    small_font = font(16)
    draw.text((left, 25), title, fill="#111111", font=title_font)
    draw.line((left, bottom, width - right, bottom), fill="#cbd5e0", width=2)
    draw.line((left, top, left, bottom), fill="#cbd5e0", width=2)
    all_y = np.concatenate([v for _, v, _ in series])
    y_min, y_max = float(np.nanmin(all_y)), float(np.nanmax(all_y))
    pad = 0.06 * max(1.0, y_max - y_min)
    y_min, y_max = y_min - pad, y_max + pad
    n = len(series[0][1])
    x = scale(np.arange(n, dtype=float), 0, max(1, n - 1), left, width - right)
    for label, values, color in series:
        y = scale(values.astype(float), y_min, y_max, bottom, top)
        points = list(zip(x.tolist(), y.tolist()))
        draw.line(points, fill=color, width=3)
    draw.text((left, bottom + 15), y_label, fill="#4a5568", font=small_font)
    lx = left
    for label, _, color in series:
        draw.rectangle((lx, height - 45, lx + 20, height - 28), fill=color)
        draw.text((lx + 28, height - 49), label, fill="#2d3748", font=small_font)
        lx += 180
    save_both(img, path_name)


def draw_bar(path_name: str, title: str, overall: pd.DataFrame, metric: str, target: float | None = None) -> None:
    width, height = 1200, 650
    left, right, top, bottom = 100, 40, 70, 545
    methods = overall["method"].tolist()
    values = overall[metric].to_numpy(dtype=float)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((left, 25), title, fill="#111111", font=font(24))
    draw.line((left, bottom, width - right, bottom), fill="#cbd5e0", width=2)
    draw.line((left, top, left, bottom), fill="#cbd5e0", width=2)
    max_v = max(float(values.max()), target or 0.0) * 1.12
    colors = {
        "aci": "#d69e2e",
        "exponential": "#718096",
        "rolling": "#4a5568",
        "spectral": "#38a169",
        "spectral_aci": "#c05621",
        "split": "#2b6cb0",
    }
    bar_w = (width - left - right) / len(methods) * 0.65
    for j, (method, value) in enumerate(zip(methods, values)):
        cx = left + (j + 0.5) * (width - left - right) / len(methods)
        y = float(scale(np.array([value]), 0, max_v, bottom, top)[0])
        draw.rectangle((cx - bar_w / 2, y, cx + bar_w / 2, bottom), fill=colors.get(method, "#718096"))
        draw.text((cx - bar_w / 2, y - 25), f"{value:.3f}", fill="#111111", font=font(15))
        draw.text((cx - bar_w / 2, bottom + 12), method.replace("_", " "), fill="#2d3748", font=font(14))
    if target is not None:
        y = float(scale(np.array([target]), 0, max_v, bottom, top)[0])
        draw.line((left, y, width - right, y), fill="#e53e3e", width=3)
        draw.text((width - right - 120, y - 25), f"target {target:.2f}", fill="#e53e3e", font=font(15))
    save_both(img, path_name)


def draw_heatmap(path_name: str, title: str, by_season: pd.DataFrame) -> None:
    width, height = 1100, 560
    left, top = 180, 90
    cell_w, cell_h = 170, 58
    methods = ["split", "rolling", "exponential", "aci", "spectral", "spectral_aci"]
    seasons = [0, 1, 2, 3]
    lookup = {(r.method, int(r.season)): float(r.coverage) for r in by_season.itertuples()}
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 30), title, fill="#111111", font=font(24))
    for c, season in enumerate(seasons):
        draw.text((left + c * cell_w + 45, top - 35), f"Season {season}", fill="#2d3748", font=font(16))
    for r, method in enumerate(methods):
        draw.text((35, top + r * cell_h + 18), method.replace("_", " "), fill="#2d3748", font=font(16))
        for c, season in enumerate(seasons):
            val = lookup.get((method, season), np.nan)
            diff = abs(val - 0.90)
            if diff <= 0.03:
                color = "#9ae6b4"
            elif val < 0.87:
                color = "#feb2b2"
            else:
                color = "#faf089"
            x0 = left + c * cell_w
            y0 = top + r * cell_h
            draw.rectangle((x0, y0, x0 + cell_w - 8, y0 + cell_h - 8), fill=color, outline="#ffffff")
            draw.text((x0 + 55, y0 + 17), f"{val:.3f}", fill="#111111", font=font(16))
    save_both(img, path_name)


def make_figures(overall: pd.DataFrame, by_season: pd.DataFrame, detail: pd.DataFrame) -> None:
    full = load_data()
    draw_line(
        "17_seattle_weather_data_series.png",
        "Seattle daily maximum temperature",
        [("temp max", full["value"].to_numpy(dtype=float), "#111111")],
        "daily observations",
    )
    draw_bar("18_seattle_weather_coverage_by_method.png", "Seattle weather: coverage by method", overall, "coverage", 0.90)
    draw_bar("19_seattle_weather_width_by_method.png", "Seattle weather: average interval width", overall, "avg_width")
    draw_heatmap("20_seattle_weather_seasonal_coverage_heatmap.png", "Seattle weather: seasonal coverage", by_season)
    d = detail.tail(180)
    draw_line(
        "21_seattle_weather_prediction_intervals.png",
        "Seattle weather: final test period intervals",
        [
            ("observed", d["y"].to_numpy(dtype=float), "#111111"),
            ("forecast", d["pred"].to_numpy(dtype=float), "#2b6cb0"),
            ("split upper", d["split_upper"].to_numpy(dtype=float), "#718096"),
            ("split lower", d["split_lower"].to_numpy(dtype=float), "#718096"),
            ("spectral ACI upper", d["spectral_aci_upper"].to_numpy(dtype=float), "#c05621"),
            ("spectral ACI lower", d["spectral_aci_lower"].to_numpy(dtype=float), "#c05621"),
        ],
        "last 180 test days",
    )


def main() -> None:
    results, overall, by_season, detail = evaluate()
    results.to_csv(RESULTS / "realdata_us_seattle_weather_raw_results.csv", index=False)
    overall.to_csv(RESULTS / "realdata_us_seattle_weather_overall_summary.csv", index=False)
    by_season.to_csv(RESULTS / "realdata_us_seattle_weather_by_season.csv", index=False)
    detail.to_csv(RESULTS / "realdata_us_seattle_weather_example_path.csv", index=False)
    make_figures(overall, by_season, detail)
    print("U.S. Seattle weather experiment complete")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("\nBy season")
    print(by_season.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()
