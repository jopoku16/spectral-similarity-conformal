"""Tables for the phase-aware weights on the rolling-origin benchmark.

Combines the saved results of the main benchmark, the rank-corrected spectral
check and the phase benchmark.  Paired differences use the same two bootstrap
intervals and the exact sign-flip test over the nine series as the rest of the
paper.  The phase-bin conditional measure is computed from point-level results.

Output: results/rolling_v2_phase_overall.csv, rolling_v2_phase_paired.csv,
rolling_v2_phase_conditional.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import revision_rolling_analysis as ana
from revision_rolling_analysis import conditional_metric, paired
from simulation_study import RESULTS

TARGET = 0.90
PHASE_METHODS = [
    "Phase ACI",
    "Phase ACI (rank corrected)",
    "Spectral + phase ACI",
    "Spectral + phase ACI (rank corrected)",
    "Recency ACI",
    "Recency ACI (rank corrected)",
]
BASE_METHODS = [
    "Projected ACI",
    "Scaled ACI",
    "AgACI-EWA",
    "Conformal PID",
    "Conformal PID + scorecaster",
    "Projected Spectral ACI",
    "Projected Spectral ACI (rank corrected)",
]


def main() -> None:
    base = pd.read_csv(RESULTS / "rolling_origin_v2_raw.csv")
    phase = pd.read_csv(RESULTS / "rolling_v2_phase_raw.csv")
    both = pd.concat([base[base["method"].isin(BASE_METHODS)], phase], ignore_index=True)
    both["abs_coverage_error"] = (both["coverage"] - TARGET).abs()

    order = BASE_METHODS + PHASE_METHODS
    overall = both.groupby("method").agg(
        mean_coverage=("coverage", "mean"),
        mean_abs_coverage_error=("abs_coverage_error", "mean"),
        mean_normalized_width=("normalized_width", "mean"),
        mean_normalized_interval_score=("normalized_interval_score", "mean"),
        origins=("coverage", "size"),
    ).loc[order].reset_index()

    # Conditional measure from points.
    points_base = pd.read_csv(RESULTS / "rolling_origin_v2_points.csv", usecols=["dataset", "origin", "method", "t", "phase_bin", "covered"])
    points_base = points_base[points_base["method"].isin(BASE_METHODS)]
    points_phase = pd.read_csv(RESULTS / "rolling_v2_phase_points.csv")
    points = pd.concat([points_base, points_phase], ignore_index=True)
    cond = conditional_metric(points)
    cond_overall = cond.groupby("method").agg(mean_abs_bin_deviation=("mean_abs_bin_deviation", "mean"), origins=("bins", "size")).reset_index()
    overall = overall.merge(cond_overall[["method", "mean_abs_bin_deviation"]], on="method", how="left")
    overall.to_csv(RESULTS / "rolling_v2_phase_overall.csv", index=False)

    rng = np.random.default_rng(20261018)
    ana.MAIN = list(both["method"].unique())
    cond_for_paired = cond.rename(columns={"mean_abs_bin_deviation": "mean_abs_bin_deviation"})
    rows = []
    references = ["Projected ACI", "Scaled ACI", "Conformal PID", "Projected Spectral ACI (rank corrected)"]
    sizes = both.groupby("dataset")["n_test"].first()
    long_names = sizes[sizes >= 40].index
    for reference in references:
        for metric in ("abs_coverage_error", "normalized_interval_score"):
            for subset, frame in (("all 36", both), ("long series", both[both["dataset"].isin(long_names)])):
                part = paired(frame, metric, reference, rng)
                part = part[part["method"].isin(PHASE_METHODS + ["Projected Spectral ACI (rank corrected)"])]
                rows.append(part.assign(subset=subset, reference=reference))
        cond_ana = cond_for_paired[cond_for_paired["method"].isin(PHASE_METHODS + BASE_METHODS)]
        part = paired(cond_ana, "mean_abs_bin_deviation", reference, rng)
        rows.append(part[part["method"].isin(PHASE_METHODS + ["Projected Spectral ACI (rank corrected)"])].assign(subset="all (phase bins, 32 origins)", reference=reference))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS / "rolling_v2_phase_paired.csv", index=False)
    cond.to_csv(RESULTS / "rolling_v2_phase_conditional.csv", index=False)

    long_overall = both[both["dataset"].isin(long_names)].groupby("method").agg(
        mean_coverage=("coverage", "mean"),
        mean_abs_coverage_error=("abs_coverage_error", "mean"),
        mean_normalized_width=("normalized_width", "mean"),
        mean_normalized_interval_score=("normalized_interval_score", "mean"),
    ).loc[order].reset_index()
    long_overall.to_csv(RESULTS / "rolling_v2_phase_overall_long.csv", index=False)

    by_dataset = both[both["method"].isin(["Projected ACI", "Phase ACI", "Phase ACI (rank corrected)", "Spectral + phase ACI (rank corrected)", "Projected Spectral ACI (rank corrected)", "Recency ACI (rank corrected)"])].pivot_table(
        index="dataset", columns="method", values="coverage"
    )
    by_dataset.to_csv(RESULTS / "rolling_v2_phase_by_dataset_coverage.csv")

    rc = phase[phase["share_target_above_one"].notna()]
    cap = rc.groupby("method")[["share_target_above_one", "median_kernel_mass", "n_test"]].apply(
        lambda d: pd.Series({
            "share_target_above_one_weighted": float(np.average(d["share_target_above_one"], weights=d["n_test"])),
            "median_of_origin_median_kernel_mass": float(d["median_kernel_mass"].median()),
            "origins_with_median_mass_below_30": int((d["median_kernel_mass"] < 30).sum()),
        })
    )
    cap.to_csv(RESULTS / "rolling_v2_phase_cap_share.csv")
    print(cap.round(3).to_string())

    pd.set_option("display.width", 250)
    print(overall.round(4).to_string(index=False))
    print(long_overall.round(4).to_string(index=False))
    show = out[["subset", "reference", "metric", "method", "mean_difference", "series_lo", "series_hi", "series_signflip_p", "worse_series", "better_series"]]
    print(show.round(4).to_string(index=False))
    print(by_dataset.round(3).to_string())


if __name__ == "__main__":
    main()
