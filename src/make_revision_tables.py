"""Build the LaTeX tables of the revised paper from the saved result files.

Every number in the generated tables comes from a CSV in ``results/``.  Run
after all experiments and analysis scripts have finished.  Output goes to
``tables/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
TABLES = PROJECT / "tables"
TABLES.mkdir(exist_ok=True)
TARGET = 0.90

SIM_LABELS = {
    "split": "Split",
    "aci": "Projected ACI",
    "scaled_aci": "Scaled ACI",
    "agaci": "AgACI",
    "pid": "Conformal PID",
    "spectral_aci": "Projected spectral ACI",
    "gated_spectral_aci": "Gated spectral ACI",
    "spectral_agaci": "Spectral AgACI",
    "oracle_aci": "Oracle regime ACI",
}
SIM_ORDER = [k for k in SIM_LABELS if k != "gated_spectral_aci"]  # gated equals spectral ACI to within 0.0007 in every simulation


def f(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}"


def interval(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:+.{digits}f} ({lo:+.{digits}f}, {hi:+.{digits}f})"


# ----------------------------------------------------------------------------
# Simulations
# ----------------------------------------------------------------------------
def raw_cells(name: str) -> pd.DataFrame:
    frame = pd.read_csv(
        RESULTS / name,
        usecols=["rep", "method", "covered", "width", "regime"],
        dtype={"rep": "int32", "method": "category", "covered": "float32", "width": "float32", "regime": "int8"},
    )
    frame["method"] = frame["method"].astype(str)
    cells = frame.groupby(["rep", "method", "regime"], as_index=False).agg(
        coverage=("covered", "mean"), width=("width", "mean"), n=("covered", "size")
    )
    return cells


def load_cells(experiment: str) -> pd.DataFrame:
    parts = []
    if experiment in ("1", "2"):
        raw = raw_cells("simulation1_raw_results.csv" if experiment == "1" else "simulation2_raw_results.csv")
        parts.append(raw[raw["method"].isin(["split", "aci", "spectral_aci"])])
        for name in (f"simulation_{experiment}_cells.csv", f"simulation{experiment}_extra_cells.csv"):
            path = RESULTS / name
            if path.exists():
                parts.append(pd.read_csv(path))
    else:
        parts.append(pd.read_csv(RESULTS / f"simulation_{experiment}_cells.csv"))
    cells = pd.concat(parts, ignore_index=True)
    cells = cells.drop_duplicates(subset=["rep", "method", "regime"], keep="first")
    return cells


def rep_metrics(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.assign(abs_dev=(cells["coverage"] - TARGET).abs(), cw=cells["coverage"] * cells["n"], ww=cells["width"] * cells["n"])
    grouped = cells.groupby(["rep", "method"])
    out = grouped.agg(
        cw=("cw", "sum"), ww=("ww", "sum"), n=("n", "sum"),
        mean_abs_dev=("abs_dev", "mean"), min_cov=("coverage", "min"),
    ).reset_index()
    out["coverage"] = out["cw"] / out["n"]
    out["width"] = out["ww"] / out["n"]
    out["worst_under"] = TARGET - out["min_cov"]
    return out


def simulation_summary(experiment: str) -> pd.DataFrame:
    metrics = rep_metrics(load_cells(experiment))
    wide = {m: metrics.pivot(index="rep", columns="method", values=m) for m in ("coverage", "width", "mean_abs_dev", "worst_under")}
    rows = []
    reps = wide["coverage"].shape[0]
    for method in SIM_ORDER:
        if method not in wide["coverage"].columns:
            continue
        row = {"method": SIM_LABELS[method], "key": method, "reps": reps}
        for m in wide:
            v = wide[m][method]
            row[m] = v.mean()
            row[m + "_se"] = v.std(ddof=1) / np.sqrt(reps)
        for m in ("mean_abs_dev", "width"):
            d = wide[m][method] - wide[m]["aci"]
            se = d.std(ddof=1) / np.sqrt(reps)
            row[m + "_diff"] = d.mean()
            row[m + "_lo"] = d.mean() - 1.96 * se
            row[m + "_hi"] = d.mean() + 1.96 * se
        rows.append(row)
    return pd.DataFrame(rows)


def write_simulation_table() -> None:
    names = {"1": "Simulation 1: recurring regimes", "2": "Simulation 2: gradual frequency change", "1b": "Simulation 1b: equal scale, different noise shape", "3": "Simulation 3: exogenous features"}
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Coverage & Width & Regime dev. & Worst short. & Dev. minus ACI (95\\% CI) & Width minus ACI (95\\% CI) \\\\",
        "\\midrule",
    ]
    all_rows = []
    for k, (exp, title) in enumerate(names.items()):
        path_ok = (RESULTS / f"simulation_{exp}_cells.csv").exists()
        if not path_ok:
            continue
        summary = simulation_summary(exp)
        summary.assign(experiment=exp).to_csv(RESULTS / f"simulation_{exp}_summary_revision.csv", index=False)
        all_rows.append(summary)
        if k:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}} ({int(summary['reps'].iloc[0])} repetitions)}} \\\\")
        for _, r in summary.iterrows():
            if r["key"] == "aci":
                dev = width = "--"
            else:
                dev = interval(r["mean_abs_dev_diff"], r["mean_abs_dev_lo"], r["mean_abs_dev_hi"], 4)
                width = interval(r["width_diff"], r["width_lo"], r["width_hi"], 3)
            lines.append(
                f"{r['method']} & {f(r['coverage'], 4)} & {f(r['width'], 3)} & {f(r['mean_abs_dev'], 4)} & {f(r['worst_under'], 3)} & {dev} & {width} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "simulation_regime_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bound_check_table() -> None:
    path = RESULTS / "simulation_3_bound_check.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Regime & True coverage, spectral & True coverage, equal weights & Mismatch weight $W_M$ & $n_{\\mathrm{eff}}$ & $\\varepsilon_n$ & Share with deficit $\\le W_M+\\varepsilon_n$ & Share with deficit $\\le W_M$ \\\\",
        "\\midrule",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"{int(r['regime'])} & {f(r['true_conditional_coverage'],3)} & {f(r['uniform_true_conditional_coverage'],3)} & {f(r['mismatch_weight'],3)} & {f(r['n_eff'],1)} & {f(r['eps_n'],3)} & {f(r['deficit_within_bound'],3)} & {f(r['deficit_within_mismatch'],3)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "simulation3_bound_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# Rolling origin
# ----------------------------------------------------------------------------
def write_rolling_tables() -> None:
    overall = pd.read_csv(RESULTS / "rolling_v2_overall.csv")
    paired = pd.read_csv(RESULTS / "rolling_v2_paired.csv")
    cond = pd.read_csv(RESULTS / "rolling_v2_conditional_overall.csv").set_index("method")
    lines = [
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Method & Mean coverage & Mean abs. coverage error & Normalized width & Normalized interval score & Mean abs. phase-bin deviation \\\\",
        "\\midrule",
    ]
    for _, r in overall.iterrows():
        c = cond.loc[r["method"], "mean_abs_bin_deviation"] if r["method"] in cond.index else np.nan
        lines.append(
            f"{r['method']} & {f(r['mean_coverage'],3)} & {f(r['mean_abs_coverage_error'],3)} & {f(r['mean_normalized_width'],2)} & {f(r['mean_normalized_interval_score'],2)} & {f(c,3)} \\\\"
        )
    lines += ["\\midrule", "\\multicolumn{6}{l}{\\textit{Post hoc check: finite-sample rank in the weighted quantile}} \\\\"]
    lines += (TABLES / "rolling_rank_rows.tex").read_text(encoding="utf-8").strip().split("\n")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "rolling_overall.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for reference, tag in (("Projected ACI", "aci"), ("AgACI-EWA", "agaci"), ("Scaled ACI", "scaled")):
        sub = paired[paired["reference"] == reference]
        lines = [
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            f"Method minus {reference} & Metric & Mean difference & Origin bootstrap 95\\% & Series bootstrap 95\\% & Series sign-flip $p$ (series worse / better) \\\\",
            "\\midrule",
        ]
        order = [m for m in overall["method"] if m != reference]
        metric_names = {"abs_coverage_error": "Abs. coverage error", "normalized_interval_score": "Norm. interval score", "normalized_width": "Norm. width"}
        for method in order:
            for metric in ("abs_coverage_error", "normalized_interval_score"):
                row = sub[(sub["method"] == method) & (sub["metric"] == metric)]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    f"{method} & {metric_names[metric]} & {r['mean_difference']:+.3f} & ({r['origin_lo']:+.3f}, {r['origin_hi']:+.3f}) & ({r['series_lo']:+.3f}, {r['series_hi']:+.3f}) & {r['series_signflip_p']:.3f} ({int(r['worse_series'])} / {int(r['better_series'])}) \\\\"
                )
        if tag == "aci":
            lines += ["\\midrule", "\\multicolumn{6}{l}{\\textit{Post hoc check: finite-sample rank in the weighted quantile}} \\\\"]
            lines += (TABLES / "rolling_rank_paired_rows.tex").read_text(encoding="utf-8").strip().split("\n")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TABLES / f"rolling_paired_{tag}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    by_dataset = pd.read_csv(RESULTS / "rolling_v2_by_dataset.csv")
    methods = [m for m in overall["method"]]
    datasets = list(by_dataset["dataset"].drop_duplicates())
    for metric, fname, digits in (("mean_coverage", "rolling_by_dataset_coverage.tex", 3), ("mean_normalized_interval_score", "rolling_by_dataset_score.tex", 2)):
        wide = by_dataset.pivot(index="dataset", columns="method", values=metric).loc[datasets, methods]
        short = {"Split": "Split", "Projected ACI": "ACI", "Scaled ACI": "Scaled", "AgACI-EWA": "AgACI", "Conformal PID": "PID", "Conformal PID + scorecaster": "PID+sc", "Projected Spectral ACI": "Spec.", "Safe Projected Spectral ACI": "Safe", "Spectral AgACI-EWA": "Sp.Ag.", "Gated Spectral ACI": "Gated"}
        lines = ["\\begin{tabular}{l" + "r" * len(methods) + "}", "\\toprule", "Series & " + " & ".join(short.get(m, m) for m in methods) + " \\\\", "\\midrule"]
        for ds in datasets:
            lines.append(ds + " & " + " & ".join(f(wide.loc[ds, m], digits) for m in methods) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TABLES / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    long_overall = pd.read_csv(RESULTS / "rolling_v2_overall_long_series.csv")
    order = list(overall["method"])
    long_overall = long_overall.set_index("method").loc[[m for m in order if m in set(long_overall["method"])]].reset_index()
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Method & Mean coverage & Mean abs. coverage error & Normalized width & Normalized interval score \\\\", "\\midrule"]
    for _, r in long_overall.iterrows():
        lines.append(f"{r['method']} & {f(r['mean_coverage'],3)} & {f(r['mean_abs_coverage_error'],3)} & {f(r['mean_normalized_width'],2)} & {f(r['mean_normalized_interval_score'],2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "rolling_long_series.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    gamma = pd.read_csv(RESULTS / "rolling_v2_gamma002_overall.csv")
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Method ($\\gamma=0.02$) & Mean coverage & Mean abs. coverage error & Normalized width & Normalized interval score \\\\", "\\midrule"]
    for _, r in gamma.iterrows():
        lines.append(f"{r['method']} & {f(r['mean_coverage'],3)} & {f(r['mean_abs_coverage_error'],3)} & {f(r['mean_normalized_width'],2)} & {f(r['mean_normalized_interval_score'],2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "rolling_gamma.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


    sens = pd.read_csv(RESULTS / "rolling_v2_pid_sensitivity.csv")
    names = {"Conformal PID (lr 0.05)": "Step 0.05", "Conformal PID": "Step 0.10 (main)", "Conformal PID (lr 0.2)": "Step 0.20"}
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Conformal PID & Mean coverage & Mean abs. coverage error & Normalized interval score \\\\", "\\midrule"]
    for key in ("Conformal PID (lr 0.05)", "Conformal PID", "Conformal PID (lr 0.2)"):
        r = sens[sens["method"] == key].iloc[0]
        lines.append(f"{names[key]} & {f(r['mean_coverage'],3)} & {f(r['mean_abs_coverage_error'],3)} & {f(r['mean_normalized_interval_score'],2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "pid_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sizes = pd.read_csv(RESULTS / "rolling_v2_test_sizes.csv")
    lines = ["\\begin{tabular}{lr}", "\\toprule", "Series & Test points per origin \\\\", "\\midrule"]
    for _, r in sizes.sort_values("n_test").iterrows():
        lines.append(f"{r['dataset']} & {int(r['n_test'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "rolling_test_sizes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# Single splits
# ----------------------------------------------------------------------------
DECIMALS = {"U.S. utilities": 2, "U.S. gasoline": 3, "Seattle temperature": 2, "German electricity": 1}


MAIN_SINGLE_ORDER = ["Split", "Projected ACI", "Scaled ACI", "Conformal PID", "Conformal PID + scorecaster", "Projected Spectral ACI", "Safe Projected Spectral ACI (rule as coded)", "Gated Spectral ACI (exploratory)"]
ALL_SINGLE_ORDER = MAIN_SINGLE_ORDER + ["Projected Spectral ACI (rank corrected)", "Phase ACI", "Phase ACI (rank corrected)", "Recency ACI", "Recency ACI (rank corrected)"]


def write_single_split_table(order=MAIN_SINGLE_ORDER, filename="single_split.tex") -> None:
    s = pd.read_csv(RESULTS / "single_split_v2_summary.csv")
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Series & Method & Coverage (95\\% block bootstrap) & Average width & Coverage minus ACI (95\\%) & Width minus ACI (95\\%) \\\\",
        "\\midrule",
    ]
    datasets = list(s["dataset"].drop_duplicates())
    for k, ds in enumerate(datasets):
        d = s[s["dataset"] == ds].set_index("method")
        if k:
            lines.append("\\midrule")
        n_test = int(d["n_test"].iloc[0])
        for method in order:
            if method not in d.index:
                continue
            r = d.loc[method]
            label = method.replace(" (rule as coded)", "").replace(" (exploratory)", "")
            if method == "Projected ACI":
                diff = width = "--"
            else:
                diff = f"{r['cov_minus_aci']:+.3f} ({r['cov_minus_aci_lo']:+.3f}, {r['cov_minus_aci_hi']:+.3f})"
                k = DECIMALS[ds]
                width = f"{r['width_minus_aci']:+.{k}f} ({r['width_minus_aci_lo']:+.{k}f}, {r['width_minus_aci_hi']:+.{k}f})"
            first = f"{ds} ({n_test} test points)" if method == order[0] else ""
            lines.append(f"{first} & {label} & {r['coverage']:.3f} ({r['coverage_lo']:.3f}, {r['coverage_hi']:.3f}) & {r['average_width']:.{DECIMALS[ds]}f} & {diff} & {width} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_season_tables() -> None:
    """Coverage by season for the four single splits, from the v2 point-level results."""
    s = pd.read_csv(RESULTS / "single_split_v2_by_season.csv")
    order = ["Split", "Projected ACI", "Scaled ACI", "Conformal PID", "Conformal PID + scorecaster", "Projected Spectral ACI", "Safe Projected Spectral ACI (rule as coded)", "Gated Spectral ACI (exploratory)"]
    names = {"U.S. utilities": "utilities", "U.S. gasoline": "gasoline", "Seattle temperature": "seattle", "German electricity": "germany"}
    for dataset, tag in names.items():
        d = s[s["dataset"] == dataset]
        lines = [
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            "Method & Season 0 & Season 1 & Season 2 & Season 3 \\\\",
            "\\midrule",
        ]
        counts = d[d["method"] == "Split"].set_index("season")["n"]
        lines.append("Test points & " + " & ".join(str(int(counts.loc[k])) for k in range(4)) + " \\\\")
        lines.append("\\midrule")
        for method in order:
            row = d[d["method"] == method].set_index("season")["coverage"]
            label = method.replace(" (rule as coded)", "").replace(" (exploratory)", "")
            lines.append(label + " & " + " & ".join(f(row.loc[k], 3) for k in range(4)) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (TABLES / f"season_{tag}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_lag_table() -> None:
    d = pd.read_csv(RESULTS / "feature_lag_diagnostic.csv")
    lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Series & Window / period & Seasonal ordinate kept & Lag 1 & Half period & One period & Two periods \\\\",
        "\\midrule",
    ]
    for _, r in d.iterrows():
        kept = "yes" if r["seasonal_ordinate_retained"] else "no"
        lines.append(
            f"{r['series']} & {r['window_over_period']:.1f} & {kept} & {f(r['lag_1'],3)} & {f(r['lag_half_period'],3)} & {f(r['lag_one_period'],3)} & {f(r['lag_two_periods'],3)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "feature_lag.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rank_tables() -> None:
    """Rows for the rank-corrected spectral variants (post hoc sensitivity analysis)."""
    overall = pd.read_csv(RESULTS / "rolling_v2_rank_corrected_overall.csv").set_index("method")
    lines = []
    phase_overall = pd.read_csv(RESULTS / "rolling_v2_phase_overall.csv").set_index("method")
    for method in ("Projected Spectral ACI (rank corrected)", "Safe Projected Spectral ACI (rank corrected)"):
        r = overall.loc[method]
        bin_dev = f(phase_overall.loc[method, "mean_abs_bin_deviation"], 3) if method in phase_overall.index else "--"
        lines.append(
            f"{method} & {f(r['coverage'],3)} & {f(r['abs_coverage_error'],3)} & {f(r['normalized_width'],2)} & {f(r['normalized_interval_score'],2)} & {bin_dev} \\\\"
        )
    (TABLES / "rolling_rank_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    paired = pd.read_csv(RESULTS / "rolling_v2_rank_corrected_paired.csv")
    paired = paired[(paired["subset"] == "all 36") & (paired["reference"] == "Projected ACI") & paired["method"].str.contains("rank corrected")]
    lines = []
    metric_names = {"abs_coverage_error": "Abs. coverage error", "normalized_interval_score": "Norm. interval score"}
    for method in ("Projected Spectral ACI (rank corrected)", "Safe Projected Spectral ACI (rank corrected)"):
        for metric in ("abs_coverage_error", "normalized_interval_score"):
            r = paired[(paired["method"] == method) & (paired["metric"] == metric)].iloc[0]
            lines.append(
                f"{method} & {metric_names[metric]} & {r['mean_difference']:+.3f} & ({r['origin_lo']:+.3f}, {r['origin_hi']:+.3f}) & ({r['series_lo']:+.3f}, {r['series_hi']:+.3f}) & {r['series_signflip_p']:.3f} ({int(r['worse_series'])} / {int(r['better_series'])}) \\\\"
            )
    (TABLES / "rolling_rank_paired_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


PHASE_SIM_LABELS = {
    "aci": "Projected ACI",
    "spectral_aci": "Projected spectral ACI",
    "spectral_rc": "Projected spectral ACI, rank corrected",
    "phase24": "Phase ACI (period 24)",
    "phase24_rc": "Phase ACI (period 24), rank corrected",
    "phase480": "Phase ACI (period 480)",
    "phase480_rc": "Phase ACI (period 480), rank corrected",
    "recency": "Recency ACI",
    "recency_rc": "Recency ACI, rank corrected",
    "scaled_aci": "Scaled ACI",
    "oracle_aci": "Oracle regime ACI",
}


def phase_sim_summary(experiment: str) -> pd.DataFrame:
    cells = pd.concat([load_cells(experiment), pd.read_csv(RESULTS / f"simulation_{experiment}_phase_cells.csv")], ignore_index=True)
    cells = cells.drop_duplicates(subset=["rep", "method", "regime"], keep="first")
    metrics = rep_metrics(cells)
    wide = {m: metrics.pivot(index="rep", columns="method", values=m) for m in ("coverage", "width", "mean_abs_dev")}
    reps = wide["coverage"].shape[0]
    rows = []
    for key, label in PHASE_SIM_LABELS.items():
        if key not in wide["coverage"].columns:
            continue
        row = {"key": key, "method": label, "coverage": wide["coverage"][key].mean(), "width": wide["width"][key].mean(), "mean_abs_dev": wide["mean_abs_dev"][key].mean()}
        for m in ("mean_abs_dev", "width"):
            d = wide[m][key] - wide[m]["aci"]
            se = d.std(ddof=1) / np.sqrt(reps)
            row[m + "_diff"], row[m + "_lo"], row[m + "_hi"] = d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se
        rows.append(row)
    return pd.DataFrame(rows)


def write_phase_tables() -> None:
    # Rolling-origin overall table.
    overall = pd.read_csv(RESULTS / "rolling_v2_phase_overall.csv")
    keep = ["Projected ACI", "Scaled ACI", "Conformal PID", "Conformal PID + scorecaster", "Projected Spectral ACI", "Projected Spectral ACI (rank corrected)", "Phase ACI", "Phase ACI (rank corrected)", "Spectral + phase ACI", "Spectral + phase ACI (rank corrected)", "Recency ACI", "Recency ACI (rank corrected)"]
    overall = overall.set_index("method").loc[keep].reset_index()
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Method & Mean coverage & Mean abs. coverage error & Normalized width & Normalized interval score & Phase-bin deviation \\\\", "\\midrule"]
    for _, r in overall.iterrows():
        lines.append(f"{r['method']} & {f(r['mean_coverage'],3)} & {f(r['mean_abs_coverage_error'],3)} & {f(r['mean_normalized_width'],2)} & {f(r['mean_normalized_interval_score'],2)} & {f(r['mean_abs_bin_deviation'],3)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "phase_rolling_overall.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Paired differences from ACI and from rank-corrected spectral ACI.
    paired = pd.read_csv(RESULTS / "rolling_v2_phase_paired.csv")
    metric_names = {"abs_coverage_error": "Abs. coverage error", "normalized_interval_score": "Norm. interval score", "mean_abs_bin_deviation": "Phase-bin deviation"}
    lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Method minus reference & Metric & Mean difference & Series bootstrap 95\\% & Sign-flip $p$ (worse / better) \\\\", "\\midrule"]
    blocks = [("Projected ACI", ["Phase ACI", "Phase ACI (rank corrected)", "Recency ACI", "Recency ACI (rank corrected)"]), ("Projected Spectral ACI (rank corrected)", ["Phase ACI (rank corrected)", "Recency ACI (rank corrected)"])]
    for k, (reference, methods) in enumerate(blocks):
        if k:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{Reference: {reference}}}}} \\\\")
        for method in methods:
            for metric, subset in (("abs_coverage_error", "all 36"), ("normalized_interval_score", "all 36"), ("mean_abs_bin_deviation", "all (phase bins, 32 origins)")):
                row = paired[(paired["reference"] == reference) & (paired["method"] == method) & (paired["metric"] == metric) & (paired["subset"] == subset)]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(f"{method} & {metric_names[metric]} & {r['mean_difference']:+.3f} & ({r['series_lo']:+.3f}, {r['series_hi']:+.3f}) & {r['series_signflip_p']:.3f} ({int(r['worse_series'])} / {int(r['better_series'])}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "phase_rolling_paired.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Simulations.
    names = {"1": "Simulation 1", "2": "Simulation 2", "1b": "Simulation 1b", "3": "Simulation 3"}
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Method & Coverage & Regime dev. & Dev. minus ACI (95\\% CI) \\\\", "\\midrule"]
    for k, (exp, title) in enumerate(names.items()):
        if not (RESULTS / f"simulation_{exp}_phase_cells.csv").exists():
            continue
        summary = phase_sim_summary(exp)
        summary.assign(experiment=exp).to_csv(RESULTS / f"simulation_{exp}_phase_summary.csv", index=False)
        if k:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for _, r in summary.iterrows():
            if r["key"] in ("scaled_aci", "oracle_aci", "aci"):
                continue
            lines.append(f"{r['method']} & {f(r['coverage'],4)} & {f(r['mean_abs_dev'],4)} & {r['mean_abs_dev_diff']:+.4f} ({r['mean_abs_dev_lo']:+.4f}, {r['mean_abs_dev_hi']:+.4f}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "phase_sim_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_phase_tables()
    write_season_tables()
    write_lag_table()
    write_rank_tables()
    write_simulation_table()
    write_bound_check_table()
    write_rolling_tables()
    write_single_split_table()
    write_single_split_table(ALL_SINGLE_ORDER, "single_split_all.tex")
    print("tables written to", TABLES)
