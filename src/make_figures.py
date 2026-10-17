"""Figures for the revised paper.  Every figure is drawn from files in results/ or from the public series.

fig_lag_distance      feature distance against lag (nine series), Section 8.2
fig_rolling_forest    paired differences from projected ACI on the rolling-origin study, Section 9
fig_sim_regime        regime-level deviation of coverage in the four simulations, Section 6
fig_german_weekday    residual scale and interval width by day of week, German electricity, Section 9

Output: figures/<name>.pdf and figures/<name>.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_revision_tables as mrt
import realdata_electricity as germany
from benchmark_rolling_origin import load_series, series_specs
from simulation_study import local_spectral_features

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
FIGURES.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
GRAY, GREEN, ORANGE, BLUE, BLACK = "#6b7280", "#2f855a", "#c05621", "#2b6cb0", "#111111"


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_lag_distance() -> None:
    rng = np.random.default_rng(1)
    specs = series_specs()
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 3.5), sharey=True)
    for ax, spec in zip(axes.ravel(), specs):
        values = load_series(spec)
        feats = local_spectral_features(values, spec.period, window=spec.spectral_window)
        period = spec.period
        n = len(values)
        max_lag = min(max(int(2.5 * period), 12), n - spec.spectral_window - 30)
        # typical distance between two random times after the window has filled
        pool = np.arange(spec.spectral_window, n)
        a, b = rng.choice(pool, 4000), rng.choice(pool, 4000)
        typical = float(np.median(np.linalg.norm(feats[a] - feats[b], axis=1)))
        lags = np.unique(np.round(np.linspace(1, max_lag, 80)).astype(int))
        dist = []
        for lag in lags:
            idx = np.arange(spec.spectral_window + lag, n)  # both windows full
            dist.append(float(np.median(np.linalg.norm(feats[idx] - feats[idx - lag], axis=1))) / typical)
        ax.plot(lags / period, dist, color=BLACK, lw=1.1)
        for mark in (1.0, 2.0):
            ax.axvline(mark, color=GRAY, lw=0.6, ls=":")
        ax.set_xticks([0, 1, 2])
        ax.set_title(f"{spec.name} (w/p = {spec.spectral_window / period:.1f})", fontsize=7)
        ax.set_xlim(0, max(2.55, 0.0) if max_lag >= 2.5 * period else max_lag / period * 1.02)
        ax.set_ylim(0, 1.6)
    for ax in axes[-1]:
        ax.set_xlabel("lag in periods")
    for ax in axes[:, 0]:
        ax.set_ylabel("relative distance")
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    save(fig, "fig_lag_distance")


# ---------------------------------------------------------------------------
def fig_rolling_forest() -> None:
    base = pd.read_csv(RESULTS / "rolling_v2_paired.csv")
    base = base[(base["reference"] == "Projected ACI")]
    phase = pd.read_csv(RESULTS / "rolling_v2_phase_paired.csv")
    phase = phase[(phase["reference"] == "Projected ACI") & (phase["subset"] == "all 36")]
    rows = [
        ("Scaled ACI", base, GRAY, "s"),
        ("AgACI-EWA", base, GRAY, "s"),
        ("Conformal PID", base, GRAY, "s"),
        ("Conformal PID + scorecaster", base, GRAY, "s"),
        ("Projected Spectral ACI", base, GREEN, "o"),
        ("Projected Spectral ACI (rank corrected)", phase, GREEN, "o"),
        ("Phase ACI", phase, ORANGE, "^"),
        ("Phase ACI (rank corrected)", phase, ORANGE, "^"),
        ("Recency ACI", phase, BLUE, "D"),
        ("Recency ACI (rank corrected)", phase, BLUE, "D"),
    ]
    labels = {
        "AgACI-EWA": "AgACI",
        "Projected Spectral ACI": "Spectral ACI",
        "Projected Spectral ACI (rank corrected)": "Spectral ACI, rank corrected",
        "Phase ACI (rank corrected)": "Phase ACI, rank corrected",
        "Recency ACI (rank corrected)": "Recency ACI, rank corrected",
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.45), sharey=True)
    for ax, metric, title in (
        (axes[0], "abs_coverage_error", "Absolute coverage error (lower is better)"),
        (axes[1], "normalized_interval_score", "Normalized interval score (lower is better)"),
    ):
        for k, (method, frame, color, marker) in enumerate(rows):
            r = frame[(frame["method"] == method) & (frame["metric"] == metric)].iloc[0]
            y = len(rows) - 1 - k
            ax.plot([r["series_lo"], r["series_hi"]], [y, y], color=color, lw=1.2)
            ax.plot(r["mean_difference"], y, marker, color=color, ms=4.2)
        ax.axvline(0, color=BLACK, lw=0.7)
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel("difference from projected ACI")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([labels.get(m, m) for m, *_ in rows][::-1])
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_rolling_forest")


# ---------------------------------------------------------------------------
def fig_sim_regime() -> None:
    names = {"1": "Simulation 1", "1b": "Simulation 1b", "2": "Simulation 2", "3": "Simulation 3"}
    methods = [
        ("aci", "Projected ACI", BLACK, "o"),
        ("scaled_aci", "Scaled ACI", GRAY, "s"),
        ("pid", "Conformal PID", GRAY, "s"),
        ("spectral_aci", "Spectral ACI", GREEN, "o"),
        ("phase480", "Phase ACI (period 480)", ORANGE, "^"),
        ("recency", "Recency ACI", BLUE, "D"),
        ("oracle_aci", "Oracle regime ACI", BLACK, "x"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.2), sharey=True)
    for ax, (exp, title) in zip(axes, names.items()):
        cells = pd.concat([mrt.load_cells(exp), pd.read_csv(RESULTS / f"simulation_{exp}_phase_cells.csv")], ignore_index=True)
        cells = cells.drop_duplicates(subset=["rep", "method", "regime"], keep="first")
        metrics = mrt.rep_metrics(cells)
        wide = metrics.pivot(index="rep", columns="method", values="mean_abs_dev")
        reps = wide.shape[0]
        for k, (key, label, color, marker) in enumerate(methods):
            if key not in wide.columns:
                continue
            y = len(methods) - 1 - k
            mean, se = wide[key].mean(), wide[key].std(ddof=1) / np.sqrt(reps)
            ax.plot([mean - 1.96 * se, mean + 1.96 * se], [y, y], color=color, lw=1.2)
            ax.plot(mean, y, marker, color=color, ms=4.2)
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel("regime deviation")
        ax.set_xlim(left=0)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([m[1] for m in methods][::-1])
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_sim_regime")


# ---------------------------------------------------------------------------
def fig_german_weekday() -> None:
    scale = pd.read_csv(RESULTS / "german_weekday_scale.csv")
    points = pd.read_csv(RESULTS / "single_split_v2_points.csv", usecols=["dataset", "method", "i", "width"])
    points = points[points["dataset"] == "German electricity"]
    df = germany.load_data()
    n = len(df)
    weekday = df["dayofweek"].to_numpy()[int(0.80 * n) :]
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
    width = 0.38
    for k, (block, color) in enumerate((("calibration", GRAY), ("test", BLACK))):
        v = scale[scale["block"] == block].sort_values("dayofweek")["mean_abs_residual"].to_numpy()
        axes[0].bar(np.arange(7) + (k - 0.5) * width, v, width, color=color, label=f"{block} block")
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels(days)
    axes[0].set_ylabel("mean absolute residual")
    axes[0].set_title("Residual size by day of week", fontsize=7.4)
    axes[0].legend(frameon=False)
    for method, color, marker in (("Projected ACI", BLACK, "o"), ("Projected Spectral ACI", GREEN, "s"), ("Phase ACI", ORANGE, "^")):
        sub = points[points["method"] == method].sort_values("i")
        w = sub["width"].to_numpy()
        means = [w[weekday == d].mean() for d in range(7)]
        axes[1].plot(range(7), means, marker + "-", color=color, ms=3.8, lw=1.0, label=method.replace("Projected ", ""))
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(days)
    axes[1].set_ylabel("mean interval width")
    axes[1].set_title("Interval width by day of week, test block", fontsize=7.4)
    axes[1].legend(frameon=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_german_weekday")


if __name__ == "__main__":
    fig_lag_distance()
    fig_rolling_forest()
    fig_sim_regime()
    fig_german_weekday()
    print("figures written to", FIGURES)
