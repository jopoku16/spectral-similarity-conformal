"""
Simulation 2: slowly changing frequency.

The data-generating process has a drifting local frequency. The noise level is
larger when the local frequency is higher. This tests whether spectral weights
can adapt to uncertainty that is tied to oscillatory behavior.
"""

from __future__ import annotations

import math
from dataclasses import replace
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
    fit_forecaster,
    local_spectral_features,
    rolling_interval,
    spectral_interval,
    spectral_aci_intervals,
    summarize,
    weighted_quantile,
    _scale,
    _svg_polyline,
    _write_svg,
)


def generate_slow_frequency_series(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(cfg.n)
    u = t / cfg.n
    local_period = 24.0 - 8.0 * np.sin(2 * np.pi * u) + 3.0 * np.sin(6 * np.pi * u)
    local_frequency = 1.0 / local_period

    phase = np.cumsum(2 * np.pi * local_frequency)
    mean = np.sin(phase) + 0.35 * np.cos(0.5 * phase)

    freq_scaled = (local_frequency - local_frequency.min()) / (local_frequency.max() - local_frequency.min())
    sigma = 0.35 + 0.95 * freq_scaled

    eps = rng.normal(size=cfg.n)
    err = np.zeros(cfg.n)
    for i in range(1, cfg.n):
        err[i] = 0.30 * err[i - 1] + eps[i]
    err = err / np.std(err)

    y = mean + sigma * err
    freq_bin = pd.qcut(local_frequency, q=4, labels=False, duplicates="drop")
    return pd.DataFrame(
        {
            "t": t,
            "y": y,
            "mean": mean,
            "sigma": sigma,
            "local_period": local_period,
            "local_frequency": local_frequency,
            "regime": np.asarray(freq_bin, dtype=int),
        }
    )


def evaluate_once(cfg: SimulationConfig, rng: np.random.Generator, rep: int) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df = generate_slow_frequency_series(cfg, rng)
    df["pred"] = fit_forecaster(df, cfg)
    df["resid"] = np.abs(df["y"] - df["pred"])

    features = local_spectral_features(df["y"].to_numpy(), cfg.period)

    cal = df.iloc[cfg.train_end : cfg.cal_end]
    test = df.iloc[cfg.cal_end :].copy()
    cal_resid = cal["resid"].to_numpy()
    cal_times = cal["t"].to_numpy()
    cal_features = features[cfg.train_end : cfg.cal_end]

    split_q = equal_interval(cal_resid, cfg)
    selected_bandwidth = choose_spectral_bandwidth(cal_resid, cal_features, cfg)
    test_resid = test["resid"].to_numpy()
    test_features = features[cfg.cal_end :]
    practical_bounds = (0.005, 0.50)
    aci_q_values, _ = aci_intervals(cal_resid, test_resid, cfg, alpha_bounds=practical_bounds)
    spectral_aci_q_values, _, spectral_aci_n_eff = spectral_aci_intervals(
        cal_resid,
        cal_features,
        test_resid,
        test_features,
        cfg,
        selected_bandwidth,
        alpha_bounds=practical_bounds,
    )

    rows = []
    detail_rows = [] if rep == 0 else None

    for test_pos, (idx, row) in enumerate(test.iterrows()):
        t = int(row["t"])
        truth = float(row["y"])
        pred = float(row["pred"])
        err = abs(truth - pred)

        q_roll = rolling_interval(cal_resid, cal_times, t, cfg)
        q_exp = exp_weighted_interval(cal_resid, cal_times, t, cfg)
        q_aci = float(aci_q_values[test_pos])
        q_spec, n_eff = spectral_interval(cal_resid, cal_features, features[idx], cfg, bandwidth=selected_bandwidth)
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
                    "rep": rep,
                    "t": t,
                    "method": method,
                    "covered": float(err <= q),
                    "width": 2 * q,
                    "regime": int(row["regime"]),
                    "sigma": float(row["sigma"]),
                    "n_eff": n_eff if method == "spectral" else (n_eff_spec_aci if method == "spectral_aci" else np.nan),
                    "spectral_bandwidth": selected_bandwidth if method in {"spectral", "spectral_aci"} else np.nan,
                }
            )

        if detail_rows is not None:
            detail_rows.append(
                {
                    "t": t,
                    "y": truth,
                    "pred": pred,
                    "sigma": float(row["sigma"]),
                    "local_frequency": float(row["local_frequency"]),
                    "split_lower": pred - split_q,
                    "split_upper": pred + split_q,
                    "aci_lower": pred - q_aci,
                    "aci_upper": pred + q_aci,
                    "spectral_lower": pred - q_spec,
                    "spectral_upper": pred + q_spec,
                    "spectral_aci_lower": pred - q_spec_aci,
                    "spectral_aci_upper": pred + q_spec_aci,
                }
            )

    return pd.DataFrame(rows), (pd.DataFrame(detail_rows) if detail_rows is not None else None)


def plot_example(detail: pd.DataFrame) -> None:
    width, height = 1050, 650
    left, right = 70, 25
    top1, bottom1 = 55, 330
    top2, bottom2 = 405, 595
    t = detail["t"].to_numpy(dtype=float)
    x = _scale(t, t.min(), t.max(), left, width - right)

    y_cols = ["y", "pred", "split_lower", "split_upper", "spectral_lower", "spectral_upper"]
    y_min = min(float(detail[c].min()) for c in y_cols)
    y_max = max(float(detail[c].max()) for c in y_cols)
    pad = 0.08 * (y_max - y_min)
    y_min, y_max = y_min - pad, y_max + pad

    def sy(col: str) -> np.ndarray:
        return _scale(detail[col].to_numpy(dtype=float), y_min, y_max, bottom1, top1)

    freq = detail["local_frequency"].to_numpy(dtype=float)
    freq_y = _scale(freq, freq.min(), freq.max(), bottom2, top2)

    body = []
    body.append('<text x="70" y="30" class="title">Slowly changing frequency: one test period</text>')
    body.append('<line x1="70" y1="330" x2="1025" y2="330" stroke="#cbd5e0" />')
    body.append('<line x1="70" y1="55" x2="70" y2="330" stroke="#cbd5e0" />')
    body.append(_svg_polyline(x, sy("y"), "#111111", 1.1))
    body.append(_svg_polyline(x, sy("pred"), "#2b6cb0", 1.2))
    body.append(_svg_polyline(x, sy("split_upper"), "#718096", 1.0))
    body.append(_svg_polyline(x, sy("split_lower"), "#718096", 1.0))
    body.append(_svg_polyline(x, sy("spectral_upper"), "#38a169", 1.2))
    body.append(_svg_polyline(x, sy("spectral_lower"), "#38a169", 1.2))
    body.append('<text x="80" y="60" class="small">black: observed</text>')
    body.append('<text x="210" y="60" class="small">blue: forecast</text>')
    body.append('<text x="335" y="60" class="small">gray: split bounds</text>')
    body.append('<text x="500" y="60" class="small">green: spectral bounds</text>')

    body.append('<text x="70" y="382" class="title">Local frequency</text>')
    body.append('<line x1="70" y1="595" x2="1025" y2="595" stroke="#cbd5e0" />')
    body.append('<line x1="70" y1="405" x2="70" y2="595" stroke="#cbd5e0" />')
    body.append(_svg_polyline(x, freq_y, "#dd6b20", 1.6))
    body.append('<text x="75" y="625" class="small">time index</text>')
    _write_svg(FIGURES / "simulation2_example_intervals.svg", "\n".join(body), width, height)


def main() -> None:
    cfg = SimulationConfig(seed=20260614, n_rep=250, spectral_bandwidth_grid=(0.04, 0.06, 0.08, 0.12, 0.18, 0.25))
    rng = np.random.default_rng(cfg.seed)

    all_results = []
    example_detail = None
    for rep in range(cfg.n_rep):
        res, detail = evaluate_once(cfg, rng, rep)
        all_results.append(res)
        if detail is not None:
            example_detail = detail

    results = pd.concat(all_results, ignore_index=True)
    overall, by_regime = summarize(results)

    results.to_csv(RESULTS / "simulation2_raw_results.csv", index=False)
    overall.to_csv(RESULTS / "simulation2_overall_summary.csv", index=False)
    by_regime.to_csv(RESULTS / "simulation2_by_frequency_bin.csv", index=False)
    if example_detail is not None:
        example_detail.to_csv(RESULTS / "simulation2_example_path.csv", index=False)
        plot_example(example_detail)

    print("Simulation 2 complete")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("\nBy frequency bin")
    print(by_regime.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()

