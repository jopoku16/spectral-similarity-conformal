"""Check that the interval-score gap between spectral ACI and projected ACI is not an artefact of the quantile rule.

Projected ACI uses the order statistic of rank ceil((N + 1)(1 - a)).  The
weighted quantile of the spectral methods in the first version uses the plain
weighted quantile, which differs by about one order statistic and matters when the
pool has 20 to 30 points.  Here the spectral methods are rerun with the
finite-sample rank of Corollary 2 (``corrected=True``), which reproduces
projected ACI exactly when the weights are equal.  The bandwidth choice, the
safeguard, the features and the forecasts are unchanged.

Output: results/rolling_v2_rank_corrected_raw.csv, rolling_v2_rank_corrected_paired.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark_rolling_origin import fit_one_step_forecast, interval_score, load_series, safeguarded_bandwidth, series_specs
from benchmark_rolling_origin_v2 import ALPHA, ESS_FLOOR, FRACTIONS, GAMMA, GRID, fixed_spectral_aci
from revision_rolling_analysis import paired
from simulation_study import RESULTS, SimulationConfig, choose_spectral_bandwidth, local_spectral_features


def aci_rank_share(cal_scores: np.ndarray, test_scores: np.ndarray) -> float:
    """Share of test steps where projected ACI asks for a rank above the pool size (so it returns the largest residual)."""
    from simulation_study import equal_interval

    history = list(map(float, cal_scores))
    alpha_t, hits = ALPHA, 0
    for score in test_scores:
        n = len(history)
        hits += int(np.ceil((n + 1) * (1.0 - alpha_t)) > n)
        radius = equal_interval(np.asarray(history), SimulationConfig(alpha=alpha_t))
        miss = float(score > radius)
        alpha_t = float(np.clip(alpha_t + GAMMA * (ALPHA - miss), 0.005, 0.50))
        history.append(float(score))
    return hits / max(len(test_scores), 1)


def compute_corrected() -> pd.DataFrame:
    rows = []
    for spec in series_specs():
        values = load_series(spec)
        n = len(values)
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
            cal_s, cal_f = scores[train_end:test_start], feats[train_end:test_start]
            test_s, test_f = scores[test_start:test_end], feats[test_start:test_end]
            err = signed[test_start:test_end]
            cfg = SimulationConfig(alpha=ALPHA, aci_gamma=GAMMA, spectral_bandwidth_grid=GRID)
            selected = choose_spectral_bandwidth(cal_s, cal_f, cfg)
            safe = safeguarded_bandwidth(cal_f, selected, GRID, floor=ESS_FLOOR)
            scale = max(float(np.median(cal_s)), 1e-8)
            for label, bw in (("Projected Spectral ACI (rank corrected)", selected), ("Safe Projected Spectral ACI (rank corrected)", safe)):
                diag: dict = {}
                r = fixed_spectral_aci(cal_s, cal_f, test_s, test_f, bw, GAMMA, corrected=True, diagnostics=diag)
                covered = (err >= -r) & (err <= r)
                score = interval_score(err, -r, r, ALPHA)
                rows.append(
                    {
                        "dataset": spec.name, "origin": origin, "method": label, "n_test": len(test_s),
                        "coverage": float(covered.mean()), "average_width": float(2 * r.mean()),
                        "normalized_width": float(2 * r.mean() / scale),
                        "normalized_interval_score": float(score.mean() / scale),
                        "share_target_above_one": float(np.mean(diag["target_above_one"])),
                        "median_kernel_mass": float(np.median(diag["kernel_mass"])),
                        "aci_share_rank_above_pool": aci_rank_share(cal_s, test_s),
                    }
                )
        print("finished", spec.name, flush=True)
    corrected = pd.DataFrame(rows)
    corrected.to_csv(RESULTS / "rolling_v2_rank_corrected_raw.csv", index=False)
    return corrected


def main() -> None:
    path = RESULTS / "rolling_v2_rank_corrected_raw.csv"
    corrected = pd.read_csv(path) if path.exists() else compute_corrected()
    base = pd.read_csv(RESULTS / "rolling_origin_v2_raw.csv")
    base = base[base["method"].isin(["Projected ACI", "Scaled ACI", "AgACI-EWA", "Conformal PID", "Projected Spectral ACI", "Safe Projected Spectral ACI"])]
    both = pd.concat([base, corrected], ignore_index=True)
    both["abs_coverage_error"] = (both["coverage"] - 0.90).abs()
    rng = np.random.default_rng(20261017)
    import revision_rolling_analysis as ana

    ana.MAIN = list(both["method"].unique())
    refs = ["Projected ACI", "Scaled ACI", "Conformal PID", "AgACI-EWA"]
    parts = [paired(both, m, r, rng).assign(reference=r) for r in refs for m in ("abs_coverage_error", "normalized_interval_score")]
    long_series = both.groupby("dataset")["n_test"].first()
    long_names = long_series[long_series >= 40].index
    parts_long = [paired(both[both["dataset"].isin(long_names)], m, "Projected ACI", rng).assign(subset="long series", reference="Projected ACI") for m in ("abs_coverage_error", "normalized_interval_score")]
    no_nile = [paired(both[both["dataset"] != "Nile flow"], m, "Projected ACI", rng).assign(subset="without Nile", reference="Projected ACI") for m in ("abs_coverage_error", "normalized_interval_score")]
    out = pd.concat([p.assign(subset="all 36") for p in parts] + parts_long + no_nile, ignore_index=True)
    out = out[out["method"].str.contains("rank corrected") | out["method"].isin(["Projected Spectral ACI", "Safe Projected Spectral ACI"])]
    out.to_csv(RESULTS / "rolling_v2_rank_corrected_paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["subset", "reference", "metric", "method", "mean_difference", "series_lo", "series_hi", "series_signflip_p", "worse_series", "better_series"]].round(4).to_string(index=False))
    summary = both.groupby("method")[["coverage", "abs_coverage_error", "normalized_width", "normalized_interval_score"]].mean()
    summary.to_csv(RESULTS / "rolling_v2_rank_corrected_overall.csv")
    long_sum = both[both["dataset"].isin(long_names)].groupby("method")[["coverage", "abs_coverage_error", "normalized_width", "normalized_interval_score"]].mean()
    long_sum.to_csv(RESULTS / "rolling_v2_rank_corrected_overall_long.csv")
    raw_corrected = corrected.copy()
    weights = raw_corrected["n_test"]
    cap = raw_corrected.groupby("method").apply(lambda g: pd.Series({
        "share_target_above_one_weighted": float(np.average(g["share_target_above_one"], weights=g["n_test"])),
        "median_of_origin_median_kernel_mass": float(g["median_kernel_mass"].median()),
        "origins_with_median_mass_below_30": int((g["median_kernel_mass"] < 30).sum()),
        "aci_share_rank_above_pool_weighted": float(np.average(g["aci_rank_share"] if "aci_rank_share" in g else g["aci_share_rank_above_pool"], weights=g["n_test"])),
    }))
    cap.to_csv(RESULTS / "rolling_v2_rank_corrected_cap_share.csv")
    print(cap.round(4).to_string())
    print(summary.round(4).to_string())
    print(long_sum.round(4).to_string())


if __name__ == "__main__":
    main()
