"""Tests 3d (German electricity single split, other forecasters) and 3e (four single splits, one-rule forecaster),
plus the guard against A's saved single-split summary. Frozen rules F4, F8.

    python scripts/run_test3d.py guard
    python scripts/run_test3d.py 3e
    python scripts/run_test3d.py 3d          # needs outputs/test3a_verdict.json to exist (rules F2)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import engine as E
import forecasters as F
import test2_lib as T
import realdata_electricity as germany
import realdata_us_fred_electricity as utilities
import realdata_us_fred_gasoline as gasoline
import realdata_us_seattle_weather as seattle
from benchmark_rolling_origin import fit_one_step_forecast
from simulation_study import SimulationConfig, choose_spectral_bandwidth, local_spectral_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "vendor_A" / "results"
RULES_HASH = (ROOT / "TEST_RULES.sha256").read_text().split()[0]
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
GRID7 = (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35)
CFG = SimulationConfig(alpha=0.10, aci_gamma=0.02, spectral_bandwidth_grid=GRID7)
SPECS = [("U.S. utilities", utilities, "value", 12, 96), ("U.S. gasoline", gasoline, "value", 52, 208),
         ("Seattle temperature", seattle, "value", 365, 730), ("German electricity", germany, "Consumption", 7, 180)]
PHASE_PERIOD = {"U.S. utilities": 12.0, "U.S. gasoline": 365.25 / 7.0, "Seattle temperature": 365.25, "German electricity": 7.0}
LABEL = {"split": "Split", "aci": "Projected ACI", "spec_plain": "Projected Spectral ACI", "spec_rc": "Projected Spectral ACI (rank corrected)",
         "phase_plain": "Phase ACI", "phase_rc": "Phase ACI (rank corrected)", "rec_plain": "Recency ACI", "rec_rc": "Recency ACI (rank corrected)"}
BLOCK, NBOOT = 20, 2000
STEPS = E.BASE_STEPS


def block_indices(n, rng):
    nb = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, max(n - BLOCK + 1, 1), size=nb)
    return np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])[:n]


def run_methods(name, df, column, period, window, pred, train_end, cal_end):
    """All methods at all ten steps and at the selected steps, for one forecaster."""
    values = df[column].to_numpy(dtype=float)
    n = len(values)
    signed = values - pred
    sc = np.abs(signed)
    feats = local_spectral_features(values, period, window=window)
    cal_s, test_s = sc[train_end:cal_end], sc[cal_end:]
    cal_f, test_f = feats[train_end:cal_end], feats[cal_end:]
    ang = 2.0 * np.pi * np.arange(n, dtype=float) / PHASE_PERIOD[name]
    ph = np.column_stack([np.cos(ang), np.sin(ang)])
    cal_p, test_p = ph[train_end:cal_end], ph[cal_end:]
    cal_t = ((np.arange(train_end, cal_end) - train_end) / (cal_end - train_end))[:, None]
    test_t = ((np.arange(cal_end, n) - train_end) / (cal_end - train_end))[:, None]
    bw = dict(spec=choose_spectral_bandwidth(cal_s, cal_f, CFG), phase=choose_spectral_bandwidth(cal_s, cal_p, CFG), rec=choose_spectral_bandwidth(cal_s, cal_t, CFG))
    feat = {"spec": (cal_f, test_f), "phase": (cal_p, test_p), "rec": (cal_t, test_t)}
    L = len(cal_s)
    s = min(max(5, int(0.70 * L)), L - 5)
    out = {}
    n_ = len(cal_s)
    rk = int(min(np.ceil((n_ + 1) * 0.9 - E.RANK_TOL), n_))
    out["split"] = dict(r={"step": np.full((1, len(test_s)), np.sort(cal_s)[rk - 1])}, sel=None)
    r_t = E.aci_paths(cal_s, test_s, STEPS)[0]
    r_s = E.aci_paths(cal_s[:s], cal_s[s:], STEPS)[0]
    out["aci"] = dict(r=r_t, sel=int(np.argmin(E.interval_score_sym(cal_s[s:][None, :], r_s).mean(axis=1))))
    for which in ("spec", "phase", "rec"):
        cf, tf = feat[which]
        kp = E.kernel_paths(cal_s, cf, test_s, tf, bw[which], STEPS)
        ks = E.kernel_paths(cal_s[:s], cf[:s], cal_s[s:], cf[s:], bw[which], STEPS)
        for rk_ in ("plain", "rc"):
            out[f"{which}_{rk_}"] = dict(r=kp[rk_]["radii"], sel=int(np.argmin(E.interval_score_sym(cal_s[s:][None, :], ks[rk_]["radii"]).mean(axis=1))))
    return out, test_s, bw


def summarise(out, test_s, draws, step_mode):
    """step_mode: 'fixed' (step 0.02) or 'selected'. Returns dict method -> (cov series, width series, IS)."""
    idx02 = int(np.argmin(np.abs(STEPS - 0.02)))
    res = {}
    for m, d in out.items():
        if m == "split":
            r = d["r"]["step"][0]
            st = np.nan
        else:
            k = idx02 if step_mode == "fixed" else d["sel"]
            r = d["r"][k]
            st = float(STEPS[k])
        res[m] = dict(cov=(test_s <= r).astype(float), wid=2.0 * r, isc=float(E.interval_score_sym(test_s, r).mean()), step=st)
    return res


def boot_diff(a, b, draws):
    """paired block bootstrap interval for mean(b - a)."""
    dd = b - a
    bs = np.array([dd[ix].mean() for ix in draws])
    return float(dd.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def load_split(name):
    spec = [s for s in SPECS if s[0] == name][0]
    mod = spec[1]
    df = mod.load_data()
    n = len(df)
    return spec, df, int(0.60 * n), int(0.80 * n)


def guard():
    E.set_rank_tol(0.0)
    saved = pd.read_csv(RES / "single_split_v2_summary.csv")
    lines = [f"Guard for 3d and 3e against A's saved single-split summary; rank tolerance 0; tolerance 1e-6; rules sha256 {RULES_HASH}"]
    ok = True
    for name, mod, col, period, window in SPECS:
        spec, df, tr, ce = load_split(name)
        pred = mod.fit_predict(df, tr)
        out, test_s, bw = run_methods(name, df, col, period, window, pred, tr, ce)
        res = summarise(out, test_s, None, "fixed")
        for m, lab in LABEL.items():
            row = saved[(saved.dataset == name) & (saved.method == lab)]
            if len(row) != 1:
                lines.append(f"{name}: {lab} not in saved file")
                continue
            dc = abs(res[m]["cov"].mean() - float(row.coverage.iloc[0]))
            dw = abs(res[m]["wid"].mean() - float(row.average_width.iloc[0])) / abs(float(row.average_width.iloc[0]))
            good = dc <= 1e-6 and dw <= 1e-6
            ok &= good
            lines.append(f"{name:22s} {lab:42s} |dcov| {dc:.2e}  rel|dwidth| {dw:.2e}  {'ok' if good else 'FAIL'}")
    lines.append(f"GUARD {'PASSED' if ok else 'FAILED'}")
    text = "\n".join(lines)
    print(text)
    (OUT / "guard_test3de.txt").write_text(text + "\n")
    E.set_rank_tol(1e-9)
    return ok


def meta_write(path):
    import platform, scipy, statsmodels
    Path(str(path) + ".meta.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                                                          statsmodels=statsmodels.__version__, rules_sha256=RULES_HASH, command=" ".join(sys.argv), written=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))


def report_split(name, df, col, period, window, pred, tr, ce, draws, tag, rows):
    out, test_s, bw = run_methods(name, df, col, period, window, pred, tr, ce)
    folder = OUTDIR / "pertime" / "test3de"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name.replace(' ', '_').replace('.', '')}_{tag}.npz", test_abs_error=test_s,
             **{m: (d["r"]["step"] if m == "split" else d["r"]).astype(np.float32) for m, d in out.items()},
             **{"selected_index_" + m: d["sel"] for m, d in out.items() if m != "split"})
    for mode in ("fixed", "selected"):
        res = summarise(out, test_s, draws, mode)
        base = res["aci"]
        for m, r in res.items():
            row = dict(dataset=name, forecaster=tag, step_mode=mode, method=LABEL[m], step=r["step"], coverage=float(r["cov"].mean()), width=float(r["wid"].mean()),
                       interval_score=r["isc"], n_test=len(test_s))
            if m != "aci":
                c, clo, chi = boot_diff(base["cov"], r["cov"], draws)
                w, wlo, whi = boot_diff(base["wid"], r["wid"], draws)
                row.update(cov_minus_aci=c, cov_lo=clo, cov_hi=chi, width_minus_aci=w, width_lo=wlo, width_hi=whi, width_ratio=float(r["wid"].mean() / base["wid"].mean()),
                           is_minus_aci=r["isc"] - base["isc"])
            rows.append(row)
    return bw


def run_3e():
    rng = np.random.default_rng(20261224)
    rows = []
    for name, mod, col, period, window in SPECS:
        spec, df, tr, ce = load_split(name)
        n = len(df)
        draws = [block_indices(n - ce, rng) for _ in range(NBOOT)]
        pred = fit_one_step_forecast(df[col].to_numpy(dtype=float), period, tr)
        report_split(name, df, col, period, window, pred, tr, ce, draws, "one_rule_regression", rows)
        print("3e done", name, flush=True)
    pd.DataFrame(rows).to_csv(OUTDIR / "test3e_single_splits_one_rule.csv", index=False)
    meta_write(OUTDIR / "test3e_single_splits_one_rule.csv")


def dow_regression(df, train_end):
    t = df["t"].to_numpy(dtype=float)
    dow = df["dayofweek"].to_numpy()
    cols = [np.ones(len(df)), t / 365.25]
    for k in range(1, 4):
        cols += [np.sin(2 * np.pi * k * t / 365.25), np.cos(2 * np.pi * k * t / 365.25)]
    for d in range(1, 7):
        cols.append((dow == d).astype(float))
    cols += [df["lag1"].to_numpy(dtype=float), df["lag7"].to_numpy(dtype=float)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X[:train_end], df["Consumption"].to_numpy(dtype=float)[:train_end], rcond=None)
    return X @ beta


def run_3d():
    if not (OUT / "test3a_verdict.json").exists() and not (OUTDIR / "test3a_verdict.json").exists():
        sys.exit("3a verdict file missing: run run_test3a.py first (rules F2)")
    name, mod, col, period, window = SPECS[3]
    spec, df, tr, ce = load_split(name)
    n = len(df)
    values = df[col].to_numpy(dtype=float)
    rng = np.random.default_rng(20261223)
    draws = [block_indices(n - ce, rng) for _ in range(NBOOT)]
    rows = []
    forecasters = {}
    forecasters["original_one_weekly_harmonic"] = mod.fit_predict(df, tr)
    forecasters["full_day_of_week_dummies"] = dow_regression(df, tr)
    t0 = time.time()
    ar_pred, info = F.arima(values, 7, tr, n)
    print("ARIMA selected:", {k: v for k, v in info.items() if k != "failures"}, f"{time.time() - t0:.0f} s", flush=True)
    (OUTDIR / "test3d_arima_info.json").write_text(json.dumps(info, indent=1, default=str))
    if ar_pred is not None:
        # parameters are fixed on the training block; one-step forecasts for calibration and test
        p = np.full(n, np.nan)
        p[tr:n] = ar_pred
        p[:tr] = values[:tr]
        forecasters["arima"] = p
    for tag, pred in forecasters.items():
        report_split(name, df, col, period, window, pred, tr, ce, draws, tag, rows)
        print("3d done", tag, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTDIR / "test3d_german_other_forecasters.csv", index=False)
    meta_write(OUTDIR / "test3d_german_other_forecasters.csv")
    # decision
    verdict = dict(rules_sha256=RULES_HASH, forecasters={}, note="rows: rank (plain, finite-sample) x step (0.02, selected, smaller-step tie-break)")
    for tag in ("full_day_of_week_dummies", "arima"):
        if tag not in forecasters:
            verdict["forecasters"][tag] = dict(result="not run (no ARIMA fit)")
            continue
        combos = {}
        for rk_, lab in (("plain", "Phase ACI"), ("rc", "Phase ACI (rank corrected)")):
            for mode in ("fixed", "selected"):
                r = tab[(tab.forecaster == tag) & (tab.method == lab) & (tab.step_mode == mode)].iloc[0]
                ok = bool(r.width_hi < 0 and r.cov_minus_aci >= -0.01)
                combos[f"{rk_}/{mode}"] = dict(width_diff=float(r.width_minus_aci), width_lo=float(r.width_lo), width_hi=float(r.width_hi), cov_diff=float(r.cov_minus_aci), width_ratio=float(r.width_ratio), pass_=ok)
        npass = sum(c["pass_"] for c in combos.values())
        res = "PASS" if npass == 4 else ("FAIL" if npass == 0 else "not decided")
        verdict["forecasters"][tag] = dict(combos=combos, result=res)
    rs = [v["result"] for v in verdict["forecasters"].values()]
    verdict["overall"] = "PASS" if all(r == "PASS" for r in rs) else ("FAIL" if any(r == "FAIL" for r in rs) else "not decided")
    (OUTDIR / "test3d_verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    E.set_rank_tol(1e-9)
    {"guard": lambda: sys.exit(0 if guard() else 1), "3e": run_3e, "3d": run_3d}[sys.argv[1]]()
