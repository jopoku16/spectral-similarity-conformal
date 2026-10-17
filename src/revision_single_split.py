"""Single-split real-data experiments, rerun with intervals and the added methods.

The four single-split series (utilities, gasoline, Seattle, Germany) use the
same 60/20/20 chronological split, forecaster, features and settings as the
original scripts.  Added here, on the same split:

* the safeguard exactly as coded (calibration leave-one-out median ESS floor 20),
* the online per-point ESS gate (exploratory, added after the utilities failure),
* Conformal PID with and without the Theta scorecaster,
* moving-block bootstrap intervals (blocks of 20 test points) for every
  coverage and for paired differences from projected ACI.

The first three original methods (split, projected ACI, spectral ACI) are
recomputed and compared with the saved first-version tables (the comparison is
written to results/single_split_reproduction_check.txt), so any drift is visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import realdata_electricity as germany
import realdata_us_fred_electricity as utilities
import realdata_us_fred_gasoline as gasoline
import realdata_us_seattle_weather as seattle
from benchmark_rolling_origin import safeguarded_bandwidth
from benchmark_rolling_origin_v2 import ALPHA, conformal_pid, fixed_spectral_aci, gated_spectral_aci, scaled_aci
from simulation_study import (
    RESULTS,
    SimulationConfig,
    aci_intervals,
    choose_spectral_bandwidth,
    equal_interval,
    local_spectral_features,
    spectral_aci_intervals,
)

GRID = (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35)
BLOCK = 20
N_BOOT = 2000
SEED = 20261017

SPECS = [
    # name, module, value column, period, feature window
    ("U.S. utilities", utilities, "value", 12, 96),
    ("U.S. gasoline", gasoline, "value", 52, 208),
    ("Seattle temperature", seattle, "value", 365, 730),
    ("German electricity", germany, "Consumption", 7, 180),
]
LABELS = {
    "split": "Split",
    "aci": "Projected ACI",
    "scaled_aci": "Scaled ACI",
    "spectral_aci": "Projected Spectral ACI",
    "safe_spectral_aci": "Safe Projected Spectral ACI (rule as coded)",
    "gated_spectral_aci": "Gated Spectral ACI (exploratory)",
    "pid": "Conformal PID",
    "pid_scorecast": "Conformal PID + scorecaster",
    "spectral_aci_rc": "Projected Spectral ACI (rank corrected)",
    "phase_aci": "Phase ACI",
    "phase_aci_rc": "Phase ACI (rank corrected)",
    "recency_aci": "Recency ACI",
    "recency_aci_rc": "Recency ACI (rank corrected)",
}
PHASE_PERIOD = {"U.S. utilities": 12.0, "U.S. gasoline": 365.25 / 7.0, "Seattle temperature": 365.25, "German electricity": 7.0}


def block_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, max(n - BLOCK + 1, 1), size=n_blocks)
    return np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]


def run_dataset(name, module, column, period, window):
    df = module.load_data()
    n = len(df)
    train_end, cal_end = int(0.60 * n), int(0.80 * n)
    cfg = SimulationConfig(alpha=ALPHA, aci_gamma=0.02, spectral_bandwidth_grid=GRID)
    df["pred"] = module.fit_predict(df, train_end)
    df["resid"] = np.abs(df[column] - df["pred"])
    features = local_spectral_features(df[column].to_numpy(dtype=float), period=period, window=window)
    cal_scores = df["resid"].to_numpy()[train_end:cal_end]
    cal_features = features[train_end:cal_end]
    test_scores = df["resid"].to_numpy()[cal_end:]
    test_features = features[cal_end:]
    seasons = df["season"].to_numpy()[cal_end:]

    selected = choose_spectral_bandwidth(cal_scores, cal_features, cfg)
    safe = safeguarded_bandwidth(cal_features, selected, GRID, floor=20.0)
    bounds = (0.005, 0.50)

    radii = {}
    radii["split"] = np.full(len(test_scores), equal_interval(cal_scores, cfg))
    radii["aci"], _ = aci_intervals(cal_scores, test_scores, cfg, alpha_bounds=bounds)
    _, radii["scaled_aci"], _ = scaled_aci(cal_scores, test_scores, cfg.aci_gamma)
    radii["spectral_aci"], _, _ = spectral_aci_intervals(
        cal_scores, cal_features, test_scores, test_features, cfg, selected, alpha_bounds=bounds
    )
    radii["safe_spectral_aci"], _, _ = spectral_aci_intervals(
        cal_scores, cal_features, test_scores, test_features, cfg, safe, alpha_bounds=bounds
    )
    _, radii["gated_spectral_aci"], gated_bw, gated_uniform = gated_spectral_aci(
        cal_scores, cal_features, test_scores, test_features, selected, gamma=0.02, grid=GRID
    )
    _, radii["pid"], _ = conformal_pid(cal_scores, test_scores, period, scorecast=False)
    _, radii["pid_scorecast"], _ = conformal_pid(cal_scores, test_scores, period, scorecast=True)

    # Post hoc additions: the finite-sample rank, phase-aware weights and a recency control.
    radii["spectral_aci_rc"] = fixed_spectral_aci(
        cal_scores, cal_features, test_scores, test_features, selected, cfg.aci_gamma, corrected=True
    )
    angle = 2.0 * np.pi * np.arange(n, dtype=float) / PHASE_PERIOD[name]
    phase = np.column_stack([np.cos(angle), np.sin(angle)])
    cal_phase, test_phase = phase[train_end:cal_end], phase[cal_end:]
    b_phase = choose_spectral_bandwidth(cal_scores, cal_phase, cfg)
    cal_time = (np.arange(train_end, cal_end) - train_end)[:, None] / (cal_end - train_end)
    test_time = (np.arange(cal_end, n) - train_end)[:, None] / (cal_end - train_end)
    b_time = choose_spectral_bandwidth(cal_scores, cal_time, cfg)
    for key, (cf, tf, bw) in {"phase_aci": (cal_phase, test_phase, b_phase), "recency_aci": (cal_time, test_time, b_time)}.items():
        radii[key] = fixed_spectral_aci(cal_scores, cf, test_scores, tf, bw, cfg.aci_gamma, corrected=False)
        radii[key + "_rc"] = fixed_spectral_aci(cal_scores, cf, test_scores, tf, bw, cfg.aci_gamma, corrected=True)

    info = {
        "dataset": name,
        "n_calibration": len(cal_scores),
        "n_test": len(test_scores),
        "selected_bandwidth": selected,
        "safeguard_bandwidth": safe,
        "gated_median_bandwidth": gated_bw,
        "gated_share_uniform": gated_uniform,
    }
    points = []
    for key, r in radii.items():
        covered = (test_scores <= np.asarray(r)).astype(float)
        points.append(
            pd.DataFrame(
                {
                    "dataset": name,
                    "method": LABELS[key],
                    "i": np.arange(len(test_scores)),
                    "season": seasons,
                    "covered": covered,
                    "width": 2 * np.asarray(r),
                }
            )
        )
    return pd.concat(points, ignore_index=True), info


def summarise(points: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for name, group in points.groupby("dataset", sort=False):
        wide_cov = group.pivot(index="i", columns="method", values="covered")
        wide_w = group.pivot(index="i", columns="method", values="width")
        n = len(wide_cov)
        draws = [block_indices(n, rng) for _ in range(N_BOOT)]
        base = LABELS["aci"]
        for method in wide_cov.columns:
            cov, wid = wide_cov[method].to_numpy(), wide_w[method].to_numpy()
            boot_cov = np.array([cov[ix].mean() for ix in draws])
            row = {
                "dataset": name,
                "method": method,
                "n_test": n,
                "coverage": cov.mean(),
                "coverage_lo": np.quantile(boot_cov, 0.025),
                "coverage_hi": np.quantile(boot_cov, 0.975),
                "average_width": wid.mean(),
            }
            if method != base:
                dc = wide_cov[method].to_numpy() - wide_cov[base].to_numpy()
                dw = wide_w[method].to_numpy() - wide_w[base].to_numpy()
                bc = np.array([dc[ix].mean() for ix in draws])
                bw = np.array([dw[ix].mean() for ix in draws])
                row.update(
                    {
                        "cov_minus_aci": dc.mean(),
                        "cov_minus_aci_lo": np.quantile(bc, 0.025),
                        "cov_minus_aci_hi": np.quantile(bc, 0.975),
                        "width_minus_aci": dw.mean(),
                        "width_minus_aci_lo": np.quantile(bw, 0.025),
                        "width_minus_aci_hi": np.quantile(bw, 0.975),
                        "width_ratio_vs_aci": wid.mean() / wide_w[base].mean(),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


SAVED = {
    "U.S. utilities": "realdata_us_fred_electricity_overall_summary.csv",
    "U.S. gasoline": "realdata_us_fred_gasoline_overall_summary.csv",
    "Seattle temperature": "realdata_us_seattle_weather_overall_summary.csv",
    "German electricity": "realdata_electricity_overall_summary.csv",
}


def check_against_saved(points: pd.DataFrame) -> None:
    """Compare split, projected ACI and projected spectral ACI with the saved first-version tables."""
    lines = []
    worst = 0.0
    for dataset, name in SAVED.items():
        saved = pd.read_csv(RESULTS / name).set_index("method")
        now = points[points["dataset"] == dataset].groupby("method")[["covered", "width"]].mean()
        for key, label in (("split", "Split"), ("aci", "Projected ACI"), ("spectral_aci", "Projected Spectral ACI")):
            dc = abs(float(saved.loc[key, "coverage"]) - float(now.loc[label, "covered"]))
            dw = abs(float(saved.loc[key, "avg_width"]) - float(now.loc[label, "width"]))
            worst = max(worst, dc, dw / max(float(saved.loc[key, "avg_width"]), 1e-12))
            lines.append(f"{dataset}, {label}: |coverage difference| {dc:.2e}, |width difference| {dw:.2e}")
    lines.append(f"largest difference (coverage, or relative width) {worst:.2e}")
    (RESULTS / "single_split_reproduction_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1])


def main() -> None:
    rng = np.random.default_rng(SEED)
    all_points, infos = [], []
    for spec in SPECS:
        pts, info = run_dataset(*spec)
        all_points.append(pts)
        infos.append(info)
        print("Finished", spec[0], flush=True)
    points = pd.concat(all_points, ignore_index=True)
    points.to_csv(RESULTS / "single_split_v2_points.csv", index=False)
    pd.DataFrame(infos).to_csv(RESULTS / "single_split_v2_info.csv", index=False)
    summary = summarise(points, rng)
    summary.to_csv(RESULTS / "single_split_v2_summary.csv", index=False)
    by_season = points.groupby(["dataset", "method", "season"], as_index=False).agg(
        coverage=("covered", "mean"), n=("covered", "size")
    )
    by_season.to_csv(RESULTS / "single_split_v2_by_season.csv", index=False)
    check_against_saved(points)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(infos).to_string(index=False))
    print(summary[["dataset", "method", "coverage", "coverage_lo", "coverage_hi", "average_width", "cov_minus_aci", "cov_minus_aci_lo", "cov_minus_aci_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
