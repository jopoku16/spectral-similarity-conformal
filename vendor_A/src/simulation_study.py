"""
Simulation study for spectrally weighted conformal prediction.

This script runs the first controlled experiment for the paper:
recurring seasonal regimes. The point is to test whether spectral
similarity can reuse calibration residuals from earlier matching regimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"
FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


@dataclass
class SimulationConfig:
    n: int = 2400
    train_end: int = 480
    cal_end: int = 1440
    period: int = 24
    alpha: float = 0.10
    n_rep: int = 250
    seed: int = 20260613
    rolling_window: int = 240
    exp_half_life: float = 120.0
    spectral_bandwidth: float = 0.18
    spectral_bandwidth_grid: tuple[float, ...] = (0.12, 0.18, 0.25, 0.35)
    aci_gamma: float = 0.02


def fourier_design(t: np.ndarray, period: int, harmonics: int = 3) -> np.ndarray:
    cols = [np.ones_like(t, dtype=float)]
    for k in range(1, harmonics + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)


def regime_labels(t: np.ndarray) -> np.ndarray:
    """Recurring regimes in long blocks. They return after long gaps."""
    phase = t % 480
    labels = np.zeros_like(t, dtype=int)
    labels[(phase >= 120) & (phase < 240)] = 1
    labels[(phase >= 240) & (phase < 360)] = 2
    labels[phase >= 360] = 3
    return labels


def local_spectral_features(y: np.ndarray, period: int, window: int = 96) -> np.ndarray:
    """Compute causal local spectral features using a rolling FFT window.

    The feature at index i uses observations strictly before i. This keeps the
    feature available at one-step-ahead prediction time and avoids future leakage.
    The features are normalized powers at the first few Fourier frequencies.
    """
    n = len(y)
    freqs_to_keep = np.arange(1, 7)
    features = np.zeros((n, len(freqs_to_keep)))

    for i in range(n):
        end = i
        start = max(0, end - window)
        segment = y[start:end]
        if len(segment) == 0:
            continue
        segment = segment - np.mean(segment)
        if len(segment) < window:
            padded = np.zeros(window)
            padded[-len(segment) :] = segment
            segment = padded
        fft_vals = np.fft.rfft(segment)
        power = np.abs(fft_vals) ** 2
        selected = power[freqs_to_keep]
        denom = selected.sum()
        if denom > 0:
            selected = selected / denom
        features[i, :] = selected

    return features


def generate_series(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(cfg.n)
    labels = regime_labels(t)

    periods_by_regime = np.array([36.0, 24.0, 12.0, 18.0])
    amplitudes = np.array([0.85, 1.00, 1.25, 0.95])
    local_period = periods_by_regime[labels]
    mean = (
        amplitudes[labels] * np.sin(2 * np.pi * t / local_period)
        + 0.25 * np.cos(2 * np.pi * t / (2 * local_period))
    )

    sigma_by_regime = np.array([0.28, 0.55, 1.25, 0.42])
    sigma = sigma_by_regime[labels]

    # Mild dependence in the errors keeps the experiment realistic.
    eps = rng.normal(size=cfg.n)
    err = np.zeros(cfg.n)
    for i in range(1, cfg.n):
        err[i] = 0.35 * err[i - 1] + eps[i]
    err = err / np.std(err)

    y = mean + sigma * err
    return pd.DataFrame({"t": t, "y": y, "mean": mean, "sigma": sigma, "regime": labels})


def fit_forecaster(df: pd.DataFrame, cfg: SimulationConfig) -> np.ndarray:
    train = df.iloc[: cfg.train_end]
    x_train = fourier_design(train["t"].to_numpy(), cfg.period, harmonics=3)
    y_train = train["y"].to_numpy()
    beta, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
    x_all = fourier_design(df["t"].to_numpy(), cfg.period, harmonics=3)
    return x_all @ beta


def weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    if not 0.0 < level <= 1.0:
        raise ValueError("level must lie in (0, 1]")
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cdf = np.cumsum(sorted_weights)
    idx = np.searchsorted(cdf, level, side="left")
    idx = min(idx, len(sorted_values) - 1)
    return float(sorted_values[idx])


def equal_interval(resid: np.ndarray, cfg: SimulationConfig) -> float:
    return equal_interval_at_alpha(resid, cfg.alpha)


def equal_interval_at_alpha(resid: np.ndarray, alpha: float) -> float:
    """Return the split-conformal radius under the theorem's conventions."""
    if alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float("-inf")
    level = 1 - alpha
    n = len(resid)
    # Conservative split conformal finite-sample quantile.
    rank = min(math.ceil((n + 1) * level), n)
    return float(np.sort(resid)[rank - 1])


def rolling_interval(resid: np.ndarray, cal_times: np.ndarray, test_time: int, cfg: SimulationConfig) -> float:
    mask = cal_times < test_time
    available = resid[mask]
    if len(available) == 0:
        available = resid
    available = available[-cfg.rolling_window :]
    return equal_interval(available, cfg)


def exp_weighted_interval(resid: np.ndarray, cal_times: np.ndarray, test_time: int, cfg: SimulationConfig) -> float:
    age = np.maximum(test_time - cal_times, 0)
    weights = np.exp(-np.log(2) * age / cfg.exp_half_life)
    weights = weights / weights.sum()
    return weighted_quantile(resid, weights, 1 - cfg.alpha)


def spectral_interval(
    resid: np.ndarray,
    cal_features: np.ndarray,
    test_feature: np.ndarray,
    cfg: SimulationConfig,
    bandwidth: float | None = None,
) -> tuple[float, float]:
    if bandwidth is None:
        bandwidth = cfg.spectral_bandwidth
    dist = np.linalg.norm(cal_features - test_feature[None, :], axis=1)
    weights = np.exp(-(dist**2) / (2 * bandwidth**2))
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()
    n_eff = 1.0 / np.sum(weights**2)
    if cfg.alpha <= 0.0:
        return float("inf"), n_eff
    if cfg.alpha >= 1.0:
        return float("-inf"), n_eff
    q = weighted_quantile(resid, weights, 1 - cfg.alpha)
    return q, n_eff


def choose_spectral_bandwidth(
    cal_resid: np.ndarray,
    cal_features: np.ndarray,
    cfg: SimulationConfig,
) -> float:
    """Choose the spectral bandwidth on a validation part of calibration data."""
    n_cal = len(cal_resid)
    if n_cal < 10:
        raise ValueError("At least ten calibration scores are needed to tune bandwidth")
    split = min(max(5, int(0.70 * n_cal)), n_cal - 5)
    ref_resid = cal_resid[:split]
    ref_features = cal_features[:split]
    val_resid = cal_resid[split:]
    val_features = cal_features[split:]

    candidates = []
    for bandwidth in cfg.spectral_bandwidth_grid:
        q_values = []
        covered = []
        for resid, feature in zip(val_resid, val_features):
            q, _ = spectral_interval(ref_resid, ref_features, feature, cfg, bandwidth=bandwidth)
            q_values.append(q)
            covered.append(float(resid <= q))
        coverage = float(np.mean(covered))
        avg_width = float(2 * np.mean(q_values))
        candidates.append((bandwidth, coverage, avg_width))

    feasible = [c for c in candidates if c[1] >= 1 - cfg.alpha]
    if feasible:
        return min(feasible, key=lambda x: x[2])[0]
    return min(candidates, key=lambda x: (abs(x[1] - (1 - cfg.alpha)), x[2]))[0]


def aci_intervals(
    initial_resid: np.ndarray,
    test_resid: np.ndarray,
    cfg: SimulationConfig,
    alpha_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ACI baseline; alpha_bounds selects the finite practical version."""
    history = list(float(x) for x in initial_resid)
    alpha_t = cfg.alpha
    q_values = []
    covered = []
    for resid in test_resid:
        q = equal_interval_at_alpha(np.asarray(history, dtype=float), alpha_t)
        miss = float(resid > q)
        q_values.append(q)
        covered.append(1.0 - miss)
        alpha_t = alpha_t + cfg.aci_gamma * (cfg.alpha - miss)
        if alpha_bounds is not None:
            alpha_t = float(np.clip(alpha_t, alpha_bounds[0], alpha_bounds[1]))
        history.append(float(resid))
    return np.asarray(q_values), np.asarray(covered)


def spectral_aci_intervals(
    initial_resid: np.ndarray,
    initial_features: np.ndarray,
    test_resid: np.ndarray,
    test_features: np.ndarray,
    cfg: SimulationConfig,
    bandwidth: float,
    alpha_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spectral ACI; alpha_bounds selects the finite practical version."""
    history_resid = list(float(x) for x in initial_resid)
    history_features = [np.asarray(z, dtype=float) for z in initial_features]
    alpha_t = cfg.alpha
    q_values = []
    covered = []
    n_eff_values = []
    for resid, feature in zip(test_resid, test_features):
        tmp_cfg = SimulationConfig(alpha=alpha_t)
        q, n_eff = spectral_interval(
            np.asarray(history_resid, dtype=float),
            np.vstack(history_features),
            np.asarray(feature, dtype=float),
            tmp_cfg,
            bandwidth=bandwidth,
        )
        miss = float(resid > q)
        q_values.append(q)
        covered.append(1.0 - miss)
        n_eff_values.append(n_eff)
        alpha_t = alpha_t + cfg.aci_gamma * (cfg.alpha - miss)
        if alpha_bounds is not None:
            alpha_t = float(np.clip(alpha_t, alpha_bounds[0], alpha_bounds[1]))
        history_resid.append(float(resid))
        history_features.append(np.asarray(feature, dtype=float))
    return np.asarray(q_values), np.asarray(covered), np.asarray(n_eff_values)


def evaluate_once(cfg: SimulationConfig, rng: np.random.Generator, rep: int) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df = generate_series(cfg, rng)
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
                    "regime": int(row["regime"]),
                    "sigma": float(row["sigma"]),
                    "split_lower": pred - split_q,
                    "split_upper": pred + split_q,
                    "rolling_lower": pred - q_roll,
                    "rolling_upper": pred + q_roll,
                    "exponential_lower": pred - q_exp,
                    "exponential_upper": pred + q_exp,
                    "aci_lower": pred - q_aci,
                    "aci_upper": pred + q_aci,
                    "spectral_aci_lower": pred - q_spec_aci,
                    "spectral_aci_upper": pred + q_spec_aci,
                    "spectral_lower": pred - q_spec,
                    "spectral_upper": pred + q_spec,
                }
            )

    return pd.DataFrame(rows), (pd.DataFrame(detail_rows) if detail_rows is not None else None)


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    by_regime = (
        results.groupby(["method", "regime"], as_index=False)
        .agg(coverage=("covered", "mean"), avg_width=("width", "mean"))
        .sort_values(["method", "regime"])
    )
    return overall, by_regime


def _svg_polyline(xs: np.ndarray, ys: np.ndarray, color: str, width: float = 1.5) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" />'


def _svg_polygon(xs: np.ndarray, lower: np.ndarray, upper: np.ndarray, color: str, opacity: float) -> str:
    upper_pts = [(x, y) for x, y in zip(xs, upper)]
    lower_pts = [(x, y) for x, y in zip(xs[::-1], lower[::-1])]
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in upper_pts + lower_pts)
    return f'<polygon points="{pts}" fill="{color}" fill-opacity="{opacity}" stroke="none" />'


def _scale(values: np.ndarray, lo: float, hi: float, out_lo: float, out_hi: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if hi == lo:
        return np.full_like(values, (out_lo + out_hi) / 2)
    return out_lo + (values - lo) * (out_hi - out_lo) / (hi - lo)


def _write_svg(path: Path, body: str, width: int, height: int) -> None:
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect x="0" y="0" width="{width}" height="{height}" fill="white" />
<style>text {{ font-family: Arial, sans-serif; fill: #1a202c; }} .small {{ font-size: 12px; }} .title {{ font-size: 17px; font-weight: 600; }}</style>
{body}
</svg>
'''
    path.write_text(svg, encoding="utf-8")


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

    sigma = detail["sigma"].to_numpy(dtype=float)
    sig_y = _scale(sigma, sigma.min(), sigma.max(), bottom2, top2)

    body = []
    body.append('<text x="70" y="30" class="title">One simulated test period</text>')
    body.append('<line x1="70" y1="330" x2="1025" y2="330" stroke="#cbd5e0" />')
    body.append('<line x1="70" y1="55" x2="70" y2="330" stroke="#cbd5e0" />')
    body.append(_svg_polygon(x, sy("split_lower"), sy("split_upper"), "#a0aec0", 0.35))
    body.append(_svg_polygon(x, sy("spectral_lower"), sy("spectral_upper"), "#38a169", 0.28))
    body.append(_svg_polyline(x, sy("y"), "#111111", 1.1))
    body.append(_svg_polyline(x, sy("pred"), "#2b6cb0", 1.2))
    body.append('<text x="80" y="60" class="small">black: observed</text>')
    body.append('<text x="210" y="60" class="small">blue: forecast</text>')
    body.append('<text x="335" y="60" class="small">gray: split interval</text>')
    body.append('<text x="500" y="60" class="small">green: spectral interval</text>')

    body.append('<text x="70" y="382" class="title">Recurring uncertainty regimes</text>')
    body.append('<line x1="70" y1="595" x2="1025" y2="595" stroke="#cbd5e0" />')
    body.append('<line x1="70" y1="405" x2="70" y2="595" stroke="#cbd5e0" />')
    body.append(_svg_polyline(x, sig_y, "#dd6b20", 1.6))
    body.append('<text x="75" y="625" class="small">time index</text>')
    body.append('<text x="10" y="195" class="small" transform="rotate(-90 10,195)">response</text>')
    body.append('<text x="10" y="520" class="small" transform="rotate(-90 10,520)">noise scale</text>')

    _write_svg(FIGURES / "simulation1_example_intervals.svg", "\n".join(body), width, height)


def plot_summary(overall: pd.DataFrame, by_regime: pd.DataFrame) -> None:
    order = ["split", "rolling", "exponential", "aci", "spectral", "spectral_aci"]
    colors = {"split": "#718096", "rolling": "#805ad5", "exponential": "#3182ce", "aci": "#d69e2e", "spectral": "#38a169", "spectral_aci": "#c05621"}
    overall = overall.set_index("method").loc[order].reset_index()

    width, height = 980, 420
    body = ['<text x="50" y="30" class="title">Simulation 1 overall summary</text>']

    # Coverage chart.
    chart_left, chart_top, chart_w, chart_h = 65, 65, 380, 290
    body.append(f'<line x1="{chart_left}" y1="{chart_top + chart_h}" x2="{chart_left + chart_w}" y2="{chart_top + chart_h}" stroke="#cbd5e0" />')
    body.append(f'<line x1="{chart_left}" y1="{chart_top}" x2="{chart_left}" y2="{chart_top + chart_h}" stroke="#cbd5e0" />')
    y90 = _scale(np.array([0.90]), 0.80, 1.00, chart_top + chart_h, chart_top)[0]
    body.append(f'<line x1="{chart_left}" y1="{y90:.2f}" x2="{chart_left + chart_w}" y2="{y90:.2f}" stroke="#111111" stroke-dasharray="5,4" />')
    for k, row in overall.iterrows():
        method = row["method"]
        x0 = chart_left + 8 + k * 60
        bar_h = chart_top + chart_h - _scale(np.array([row["coverage"]]), 0.80, 1.00, chart_top + chart_h, chart_top)[0]
        y0 = chart_top + chart_h - bar_h
        body.append(f'<rect x="{x0}" y="{y0:.2f}" width="48" height="{bar_h:.2f}" fill="{colors[method]}" />')
        body.append(f'<text x="{x0-8}" y="{chart_top + chart_h + 20}" class="small">{method}</text>')
    body.append('<text x="65" y="55" class="small">coverage</text>')
    body.append('<text x="368" y="82" class="small">90%</text>')

    # Width chart.
    chart_left2 = 550
    max_width = float(overall["avg_width"].max()) * 1.10
    body.append(f'<line x1="{chart_left2}" y1="{chart_top + chart_h}" x2="{chart_left2 + chart_w}" y2="{chart_top + chart_h}" stroke="#cbd5e0" />')
    body.append(f'<line x1="{chart_left2}" y1="{chart_top}" x2="{chart_left2}" y2="{chart_top + chart_h}" stroke="#cbd5e0" />')
    for k, row in overall.iterrows():
        method = row["method"]
        x0 = chart_left2 + 8 + k * 60
        bar_h = chart_top + chart_h - _scale(np.array([row["avg_width"]]), 0.0, max_width, chart_top + chart_h, chart_top)[0]
        y0 = chart_top + chart_h - bar_h
        body.append(f'<rect x="{x0}" y="{y0:.2f}" width="48" height="{bar_h:.2f}" fill="{colors[method]}" />')
        body.append(f'<text x="{x0-8}" y="{chart_top + chart_h + 20}" class="small">{method}</text>')
    body.append('<text x="550" y="55" class="small">average width</text>')
    _write_svg(FIGURES / "simulation1_overall_summary.svg", "\n".join(body), width, height)

    width, height = 900, 450
    body = ['<text x="55" y="30" class="title">Coverage by recurring regime</text>']
    pivot = by_regime.pivot(index="regime", columns="method", values="coverage")[order]
    left, top, chart_w, chart_h = 65, 65, 780, 300
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#cbd5e0" />')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#cbd5e0" />')
    y90 = _scale(np.array([0.90]), 0.70, 1.00, top + chart_h, top)[0]
    body.append(f'<line x1="{left}" y1="{y90:.2f}" x2="{left + chart_w}" y2="{y90:.2f}" stroke="#111111" stroke-dasharray="5,4" />')
    for r_idx, regime in enumerate(pivot.index):
        group_x = left + 65 + r_idx * 175
        for k, method in enumerate(order):
            x0 = group_x + k * 21
            val = float(pivot.loc[regime, method])
            bar_h = top + chart_h - _scale(np.array([val]), 0.70, 1.00, top + chart_h, top)[0]
            y0 = top + chart_h - bar_h
            body.append(f'<rect x="{x0}" y="{y0:.2f}" width="15" height="{bar_h:.2f}" fill="{colors[method]}" />')
        body.append(f'<text x="{group_x+25}" y="{top + chart_h + 24}" class="small">regime {regime}</text>')
    legend_x = 100
    for k, method in enumerate(order):
        body.append(f'<rect x="{legend_x + k*112}" y="398" width="14" height="14" fill="{colors[method]}" />')
        body.append(f'<text x="{legend_x + 18 + k*112}" y="410" class="small">{method}</text>')
    _write_svg(FIGURES / "simulation1_coverage_by_regime.svg", "\n".join(body), width, height)

def main() -> None:
    cfg = SimulationConfig()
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

    results.to_csv(RESULTS / "simulation1_raw_results.csv", index=False)
    overall.to_csv(RESULTS / "simulation1_overall_summary.csv", index=False)
    by_regime.to_csv(RESULTS / "simulation1_by_regime.csv", index=False)
    if example_detail is not None:
        example_detail.to_csv(RESULTS / "simulation1_example_path.csv", index=False)
        plot_example(example_detail)
    plot_summary(overall, by_regime)

    print("Simulation 1 complete")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print("\nBy regime")
    print(by_regime.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()







