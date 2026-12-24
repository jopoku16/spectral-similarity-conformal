"""Rolling-origin interval comparison for Test 2 (and Test 3c with other forecasters). Frozen rules F7.

Functions only; run through run_test2.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import engine as E
from benchmark_rolling_origin import fit_one_step_forecast, load_series, series_specs
from benchmark_rolling_origin_v2 import ALPHA, FRACTIONS, GRID, conformal_pid
from simulation_study import SimulationConfig, choose_spectral_bandwidth, local_spectral_features

PHASE_PERIOD = {
    "U.S. utilities": 12.0, "U.S. gasoline": 365.25 / 7.0, "Seattle temperature": 365.25, "German electricity": 7.0,
    "Mauna Loa CO2": 365.25 / 7.0, "Sunspots": 11.0, "El Nino": 12.0, "U.S. real GDP": 4.0, "Nile flow": 10.0,
}
CFG = SimulationConfig(alpha=ALPHA, aci_gamma=0.005, spectral_bandwidth_grid=GRID)
KERNEL_METHODS = ("spec_rc", "spec_plain", "rec_rc", "rec_plain", "phase_rc", "phase_plain")
EQUAL_METHODS = ("aci", "scaled")


def origin_geometry(n: int, fraction: float):
    cal_len = max(20, int(round(0.20 * n)))
    test_len = max(10, int(round(0.10 * n)))
    test_start = int(round(fraction * n))
    test_end = min(n, test_start + test_len)
    train_end = test_start - cal_len
    return train_end, test_start, test_end, cal_len


def pick(sel_scores: np.ndarray):
    """Tie readings of F7: smallest and largest step among those with the lowest selection score."""
    m = sel_scores.min()
    close = np.where(np.abs(sel_scores - m) <= 1e-12 * max(abs(m), 1e-300) + 1e-15)[0]
    return int(close[0]), int(close[-1]), int(len(close))


def run_origin(spec, values, origin, fraction, pred, store=None):
    """All methods at all steps for one origin. `pred` = one-step forecasts for every index (only train_end.. used)."""
    n = len(values)
    train_end, test_start, test_end, cal_len = origin_geometry(n, fraction)
    signed = values - pred
    scores = np.abs(signed)
    feats = local_spectral_features(values, spec.period, window=spec.spectral_window)
    cal_s, test_s = scores[train_end:test_start], scores[test_start:test_end]
    cal_f, test_f = feats[train_end:test_start], feats[test_start:test_end]
    err = signed[test_start:test_end]
    L = len(cal_s)
    s = min(max(5, int(0.70 * L)), L - 5)
    scale = max(float(np.median(cal_s)), 1e-8)
    coords = np.column_stack([np.cos(2 * np.pi * np.arange(n) / PHASE_PERIOD[spec.name]), np.sin(2 * np.pi * np.arange(n) / PHASE_PERIOD[spec.name])])
    cal_p, test_p = coords[train_end:test_start], coords[test_start:test_end]
    cal_t = ((np.arange(train_end, test_start) - train_end) / cal_len)[:, None]
    test_t = ((np.arange(test_start, test_end) - train_end) / cal_len)[:, None]
    bw = dict(
        spec=choose_spectral_bandwidth(cal_s, cal_f, CFG),
        rec=choose_spectral_bandwidth(cal_s, cal_t, CFG),
        phase=choose_spectral_bandwidth(cal_s, cal_p, CFG),
    )
    steps = E.BASE_STEPS
    rows = []

    def metrics_sym(r):
        r = np.atleast_2d(r)
        cov = (test_s[None, :] <= r).mean(axis=1)
        isc = E.interval_score_sym(test_s[None, :], r).mean(axis=1)
        return cov, 2.0 * r.mean(axis=1), isc

    def add(method, kind, step, cov, wid, isc, cap=np.nan, extra=None):
        rows.append(dict(dataset=spec.name, origin=origin, method=method, kind=kind, step=step, coverage=float(cov), average_width=float(wid),
                         interval_score=float(isc), normalized_interval_score=float(isc / scale), normalized_width=float(wid / scale),
                         cap_share=float(cap), n_test=len(test_s), n_cal=L, **(extra or {})))

    def stage(method, init_s, init_f, new_s, new_f, which):
        """returns radii [S,T] (and cap flags [S,T] for rc)"""
        if method == "aci":
            return E.aci_paths(init_s, new_s, steps)[0], None
        if method == "scaled":
            return E.scaled_paths(init_s, new_s, steps)[0], None
        b = bw[which]
        kp = E.kernel_paths(init_s, init_f, new_s, new_f, b, steps)
        rk = "rc" if method.endswith("_rc") else "plain"
        return kp[rk]["radii"], (kp[rk]["above"] if rk == "rc" else None)

    feat_of = {"spec": (cal_f, test_f), "rec": (cal_t, test_t), "phase": (cal_p, test_p)}
    for method in EQUAL_METHODS + KERNEL_METHODS:
        which = method.split("_")[0]
        which = which if which in feat_of else None
        if which:
            cf, tf = feat_of[which]
        else:
            cf = tf = None
        # selection stage
        r_sel, _ = stage(method, cal_s[:s], None if cf is None else cf[:s], cal_s[s:], None if cf is None else cf[s:], which)
        sel_is = E.interval_score_sym(cal_s[s:][None, :], r_sel).mean(axis=1)
        i_small, i_large, nties = pick(sel_is)
        # test stage
        r, above = stage(method, cal_s, cf, test_s, tf, which)
        cov, wid, isc = metrics_sym(r)
        if store is not None:
            store[method] = r.astype(np.float32)
        capv = above.mean(axis=1) if above is not None else np.full(len(steps), np.nan)
        for k, st in enumerate(steps):
            add(method, "step", float(st), cov[k], wid[k], isc[k], capv[k])
        for kind, k in (("sel_small", i_small), ("sel_large", i_large)):
            add(method, kind, float(steps[k]), cov[k], wid[k], isc[k], capv[k], dict(selection_ties=nties))
    # PID with tracker step selection
    pid_sel = []
    pid_test = []
    for lr in E.PID_STEPS:
        rs = conformal_pid(cal_s[:s], cal_s[s:], spec.period, scorecast=False, lr=float(lr))[1]
        pid_sel.append(E.interval_score_sym(cal_s[s:], rs).mean())
        pid_test.append(conformal_pid(cal_s, test_s, spec.period, scorecast=False, lr=float(lr))[1])
    pid_test = np.vstack(pid_test)
    if store is not None:
        store["pid"] = pid_test.astype(np.float32)
    cov, wid, isc = metrics_sym(pid_test)
    i_small, i_large, nties = pick(np.array(pid_sel))
    for k, st in enumerate(E.PID_STEPS):
        add("pid", "step", float(st), cov[k], wid[k], isc[k])
    for kind, k in (("sel_small", i_small), ("sel_large", i_large)):
        add("pid", kind, float(E.PID_STEPS[k]), cov[k], wid[k], isc[k], np.nan, dict(selection_ties=nties))
    # AgACI (no tuning): asymmetric intervals as in the release
    for name, gam in (("agaci5", E.AGACI5), ("agaci10", E.BASE_STEPS)):
        lo, up = E.agaci_paths(cal_s, test_s, err, gam)
        if store is not None:
            store[name + "_lower"], store[name + "_upper"] = lo.astype(np.float32), up.astype(np.float32)
        covered = ((err >= lo) & (err <= up)).mean()
        isc = E.interval_score_asym(err, lo, up).mean()
        add(name, "step", np.nan, covered, (up - lo).mean(), isc)
        add(name, "sel_small", np.nan, covered, (up - lo).mean(), isc)
        add(name, "sel_large", np.nan, covered, (up - lo).mean(), isc)
    # split
    n_ = len(cal_s)
    rk = int(min(np.ceil((n_ + 1) * (1 - ALPHA) - E.RANK_TOL), n_))
    rsplit = np.full((1, len(test_s)), np.sort(cal_s)[rk - 1])
    if store is not None:
        store["split"] = rsplit.astype(np.float32)
        store["signed_test_error"] = err.astype(np.float32)
    cov, wid, isc = metrics_sym(rsplit)
    for kind in ("step", "sel_small", "sel_large"):
        add("split", kind, np.nan, cov[0], wid[0], isc[0])
    return rows


def regression_pred(spec, values, train_end):
    return fit_one_step_forecast(values, spec.period, train_end)


def task(args):
    spec_i, origin, fraction, predfile = args
    spec = series_specs()[spec_i]
    values = load_series(spec)
    n = len(values)
    train_end, test_start, test_end, cal_len = origin_geometry(n, fraction)
    if predfile is None:
        pred = regression_pred(spec, values, train_end)
    else:
        pred = np.full(n, np.nan)
        pred[train_end:test_end] = np.load(predfile)
        # the features and scores outside the calibration and test blocks are not used
        pred = np.where(np.isfinite(pred), pred, values)
    store = {}
    rows = run_origin(spec, values, origin, fraction, pred, store)
    return rows, store, (spec.name, origin)
