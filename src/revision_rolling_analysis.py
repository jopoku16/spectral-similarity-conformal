"""Analysis of the rolling-origin v2 results: tables with intervals.

Reads ``rolling_origin_v2_raw.csv`` and ``rolling_origin_v2_points.csv`` and
writes the paired comparisons used in the revised paper.

Interval methods (both are indicative, not exact):

* origin bootstrap: the 36 origins are resampled as if independent;
* series bootstrap: the 9 series are resampled, then the 4 origins inside each
  chosen series.  This respects the dependence between origins of one series and
  is the more conservative of the two.

The conditional metric (mean absolute deviation of coverage from 0.90 across
seasonal phase bins with at least 5 test points) was added after the first
analysis and is reported as post hoc.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulation_study import RESULTS

SEED = 20261017
N_BOOT = 4000
TARGET = 0.90
MAIN = [
    "Split",
    "Projected ACI",
    "Scaled ACI",
    "AgACI-EWA",
    "Conformal PID",
    "Conformal PID + scorecaster",
    "Projected Spectral ACI",
    "Safe Projected Spectral ACI",
    "Spectral AgACI-EWA",
    "Gated Spectral ACI",
]


def check_reproduction(raw: pd.DataFrame) -> None:
    old = pd.read_csv(RESULTS / "rolling_origin_benchmark_raw.csv")
    merged = old.merge(raw, on=["dataset", "origin", "method"], suffixes=("_old", "_new"))
    print("Reproduction check on the five original methods:", len(merged), "rows")
    for column in ["coverage", "average_width", "interval_score", "normalized_interval_score"]:
        print(f"  max |difference| in {column}: {np.abs(merged[column + '_old'] - merged[column + '_new']).max():.3e}")


def two_level_bootstrap(values: pd.Series, datasets: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    """Series-level cluster bootstrap of the mean over origins."""
    frame = pd.DataFrame({"v": values.to_numpy(), "d": datasets.to_numpy()})
    groups = [g["v"].to_numpy() for _, g in frame.groupby("d")]
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        picked = rng.integers(0, len(groups), size=len(groups))
        chunk = []
        for k in picked:
            g = groups[k]
            chunk.append(g[rng.integers(0, len(g), size=len(g))])
        means[b] = np.concatenate(chunk).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def origin_bootstrap(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sign_flip_p(series_means: np.ndarray) -> float:
    """Exact two-sided sign-flip test of a zero mean over series means."""
    k = len(series_means)
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * k)).reshape(k, -1).T
    flipped = (signs * series_means[None, :]).mean(axis=1)
    return float(np.mean(np.abs(flipped) >= abs(series_means.mean()) - 1e-12))


def paired(raw: pd.DataFrame, metric: str, reference: str, rng: np.random.Generator) -> pd.DataFrame:
    wide = raw.pivot_table(index=["dataset", "origin"], columns="method", values=metric)
    datasets = pd.Series(wide.index.get_level_values("dataset"), index=wide.index)
    rows = []
    for method in MAIN:
        if method == reference or method not in wide:
            continue
        diff = (wide[method] - wide[reference]).dropna()
        d = diff.to_numpy()
        lo_o, hi_o = origin_bootstrap(d, rng)
        lo_s, hi_s = two_level_bootstrap(diff, datasets.loc[diff.index], rng)
        by_series = diff.groupby(datasets.loc[diff.index].to_numpy()).mean().to_numpy()
        rows.append(
            {
                "metric": metric,
                "method": method,
                "reference": reference,
                "mean_difference": d.mean(),
                "origin_lo": lo_o,
                "origin_hi": hi_o,
                "series_lo": lo_s,
                "series_hi": hi_s,
                "series_signflip_p": sign_flip_p(by_series),
                "worse_series": int((by_series > 0).sum()),
                "better_series": int((by_series < 0).sum()),
                "series": len(by_series),
                "worse_origins": int((d > 0).sum()),
                "better_origins": int((d < 0).sum()),
                "ties": int((d == 0).sum()),
                "origins": len(d),
            }
        )
    return pd.DataFrame(rows)


def conditional_metric(points: pd.DataFrame) -> pd.DataFrame:
    cell = points.groupby(["dataset", "origin", "method", "phase_bin"], as_index=False).agg(
        coverage=("covered", "mean"), n=("covered", "size")
    )
    cell = cell[cell["n"] >= 5].copy()
    cell["abs_dev"] = (cell["coverage"] - TARGET).abs()
    counts = cell.groupby(["dataset", "origin", "method"])["phase_bin"].transform("size")
    cell = cell[counts >= 2]
    out = cell.groupby(["dataset", "origin", "method"], as_index=False).agg(
        mean_abs_bin_deviation=("abs_dev", "mean"), worst_abs_bin_deviation=("abs_dev", "max"), bins=("abs_dev", "size")
    )
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    raw = pd.read_csv(RESULTS / "rolling_origin_v2_raw.csv")
    points = pd.read_csv(RESULTS / "rolling_origin_v2_points.csv")
    check_reproduction(raw)

    raw["abs_coverage_error"] = (raw["coverage"] - TARGET).abs()
    raw["signed_coverage_error"] = raw["coverage"] - TARGET
    main_raw = raw[raw["method"].isin(MAIN)]
    overall = (
        main_raw.groupby("method", as_index=False)
        .agg(
            mean_coverage=("coverage", "mean"),
            mean_abs_coverage_error=("abs_coverage_error", "mean"),
            mean_normalized_width=("normalized_width", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            origins=("coverage", "size"),
        )
        .set_index("method")
        .loc[[m for m in MAIN if m in set(main_raw["method"])]]
        .reset_index()
    )
    overall.to_csv(RESULTS / "rolling_v2_overall.csv", index=False)

    parts = []
    for reference in ("Projected ACI", "AgACI-EWA", "Scaled ACI"):
        for metric in ("abs_coverage_error", "normalized_interval_score", "normalized_width"):
            parts.append(paired(raw, metric, reference, rng))
    paired_table = pd.concat(parts, ignore_index=True)
    paired_table.to_csv(RESULTS / "rolling_v2_paired.csv", index=False)

    cond = conditional_metric(points)
    cond.to_csv(RESULTS / "rolling_v2_conditional_per_origin.csv", index=False)
    cond_main = cond[cond["method"].isin(MAIN)]
    cond_overall = (
        cond_main.groupby("method", as_index=False)
        .agg(
            mean_abs_bin_deviation=("mean_abs_bin_deviation", "mean"),
            worst_abs_bin_deviation=("worst_abs_bin_deviation", "mean"),
            origins=("bins", "size"),
        )
    )
    cond_overall.to_csv(RESULTS / "rolling_v2_conditional_overall.csv", index=False)
    cond_parts = []
    for reference in ("Projected ACI", "AgACI-EWA"):
        cond_parts.append(paired(cond_main.rename(columns={"mean_abs_bin_deviation": "mean_abs_bin_deviation"}), "mean_abs_bin_deviation", reference, rng))
    pd.concat(cond_parts, ignore_index=True).to_csv(RESULTS / "rolling_v2_conditional_paired.csv", index=False)

    by_dataset = (
        main_raw.groupby(["dataset", "method"], as_index=False)
        .agg(
            mean_coverage=("coverage", "mean"),
            mean_normalized_width=("normalized_width", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            worst_origin_coverage=("coverage", "min"),
        )
    )
    by_dataset.to_csv(RESULTS / "rolling_v2_by_dataset.csv", index=False)

    sensitivity = raw[raw["method"].str.startswith("Conformal PID (lr")]
    if len(sensitivity):
        sens = (
            pd.concat([sensitivity, raw[raw["method"] == "Conformal PID"]])
            .groupby("method", as_index=False)
            .agg(
                mean_coverage=("coverage", "mean"),
                mean_abs_coverage_error=("abs_coverage_error", "mean"),
                mean_normalized_interval_score=("normalized_interval_score", "mean"),
            )
        )
        sens.to_csv(RESULTS / "rolling_v2_pid_sensitivity.csv", index=False)
        print(sens.round(4).to_string(index=False))

    extras = raw[raw["method"].isin(["Conformal PID", "Conformal PID + scorecaster"])]
    print("PID cap/floor share (mean over origins):")
    print(extras.groupby("method")["pid_cap_or_floor_share"].agg(["mean", "max"]).round(4))


    # Secondary analyses ------------------------------------------------------
    test_sizes = raw.groupby("dataset")["n_test"].first()
    long_series = test_sizes[test_sizes >= 40].index
    long_raw = raw[raw["dataset"].isin(long_series)]
    parts_long = []
    for reference in ("Projected ACI", "AgACI-EWA"):
        for metric in ("abs_coverage_error", "normalized_interval_score"):
            parts_long.append(paired(long_raw, metric, reference, rng))
    pd.concat(parts_long, ignore_index=True).to_csv(RESULTS / "rolling_v2_paired_long_series.csv", index=False)
    long_overall = (
        long_raw[long_raw["method"].isin(MAIN)]
        .groupby("method", as_index=False)
        .agg(
            mean_coverage=("coverage", "mean"),
            mean_abs_coverage_error=("abs_coverage_error", "mean"),
            mean_normalized_width=("normalized_width", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            origins=("coverage", "size"),
        )
    )
    long_overall.to_csv(RESULTS / "rolling_v2_overall_long_series.csv", index=False)
    test_sizes.rename("n_test").to_csv(RESULTS / "rolling_v2_test_sizes.csv")

    gamma_path = RESULTS / "rolling_origin_v2_raw_gamma0.02.csv"
    if gamma_path.exists():
        g = pd.read_csv(gamma_path)
        g["abs_coverage_error"] = (g["coverage"] - TARGET).abs()
        g_overall = g.groupby("method", as_index=False).agg(
            mean_coverage=("coverage", "mean"),
            mean_abs_coverage_error=("abs_coverage_error", "mean"),
            mean_normalized_width=("normalized_width", "mean"),
            mean_normalized_interval_score=("normalized_interval_score", "mean"),
            origins=("coverage", "size"),
        )
        g_overall.to_csv(RESULTS / "rolling_v2_gamma002_overall.csv", index=False)
        g_pairs = []
        for metric in ("abs_coverage_error", "normalized_interval_score"):
            g_pairs.append(paired(g, metric, "Projected ACI", rng))
        pd.concat(g_pairs, ignore_index=True).to_csv(RESULTS / "rolling_v2_gamma002_paired.csv", index=False)

    pd.set_option("display.width", 250)
    print(overall.round(4).to_string(index=False))
    print(paired_table.round(4).to_string(index=False))
    print(cond_overall.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
