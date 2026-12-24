"""Simulation designs and per-repetition runner for Tests 1A and 1B (frozen rules F3, F6, F9).

Run nothing from here directly; see run_test1.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.special import gamma as gamma_fn, ndtr
from scipy.signal import fftconvolve
from scipy.stats import t as student_t

import engine as E
from simulation_study import SimulationConfig, choose_spectral_bandwidth, fit_forecaster, generate_series, local_spectral_features, regime_labels
from simulation_slow_frequency import generate_slow_frequency_series
from revision_simulation_new import generate_exogenous_series, generate_shape_series
from benchmark_rolling_origin_v2 import conformal_pid

N, TRAIN_END, CAL_END = 2400, 480, 1440
DESIGN_CODE = {"1": 1, "1b": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6a": 7, "6b": 8}
A_SEEDS = {"1": 20260613, "2": 20260614, "1b": 20261018, "3": 20261019}
GRID_SIM1 = (0.12, 0.18, 0.25, 0.35)
GRID_SIM2 = (0.04, 0.06, 0.08, 0.12, 0.18, 0.25)
MASTER_SEED = 20261222
DECIDING_1A = ("1", "1b", "3")
SIX = ("4", "5", "6a", "6b")


def make_cfg(design: str) -> SimulationConfig:
    if design == "2":
        return SimulationConfig(spectral_bandwidth_grid=GRID_SIM2)
    return SimulationConfig(spectral_bandwidth_grid=GRID_SIM1)


def rep_rng(design: str, stream: int, rep: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, DESIGN_CODE[design], stream, rep]))


# ---------------------------------------------------------------------------
# new generators (F9)
# ---------------------------------------------------------------------------
def gen_garch(rng):
    z = rng.standard_normal(N)
    e = np.empty(N)
    s2 = np.empty(N)
    s2[0] = 1.0
    e[0] = np.sqrt(s2[0]) * z[0]
    for i in range(1, N):
        s2[i] = 0.05 + 0.10 * e[i - 1] ** 2 + 0.85 * s2[i - 1]
        e[i] = np.sqrt(s2[i]) * z[i]
    return dict(y=e, pred=np.zeros(N), sigma=np.sqrt(s2))


def gen_longmem(rng, d=0.3, burn=3600, total=6000):
    w = rng.standard_normal(total)
    psi = np.empty(total)
    psi[0] = 1.0
    for k in range(1, total):
        psi[k] = psi[k - 1] * (k - 1 + d) / k
    x = fftconvolve(w, psi)[:total]
    x = x[burn:] / np.sqrt(gamma_fn(1 - 2 * d) / gamma_fn(1 - d) ** 2)
    assert len(x) == N
    # OLS on a constant and y(t-1), training block t = 1..479
    ytr, xtr = x[1:TRAIN_END], x[: TRAIN_END - 1]
    X = np.column_stack([np.ones(len(xtr)), xtr])
    beta, *_ = np.linalg.lstsq(X, ytr, rcond=None)
    pred = np.zeros(N)
    pred[1:] = beta[0] + beta[1] * x[:-1]
    return dict(y=x, pred=pred, sigma=None)


def gen_smooth(rng, signal):
    t = np.arange(N)
    sigma = np.exp(0.6 * np.sin(2 * np.pi * t / 700))
    z = rng.standard_normal(N)
    mean = np.sin(2 * np.pi * t / 24) if signal else np.zeros(N)
    return dict(y=mean + sigma * z, pred=mean, sigma=sigma)


# ---------------------------------------------------------------------------
# build the data of one repetition
# ---------------------------------------------------------------------------
def build(design: str, rng: np.random.Generator) -> dict:
    cfg = make_cfg(design)
    if design == "1":
        df = generate_series(cfg, rng)
        pred = fit_forecaster(df, cfg)
        y, fsrc, regimes, sigma, window = df["y"].to_numpy(), df["y"].to_numpy(), df["regime"].to_numpy(), None, 96
    elif design == "2":
        df = generate_slow_frequency_series(cfg, rng)
        pred = fit_forecaster(df, cfg)
        y, fsrc, regimes, sigma, window = df["y"].to_numpy(), df["y"].to_numpy(), df["regime"].to_numpy(), None, 96
    elif design == "1b":
        df = generate_shape_series(cfg, rng)
        y, pred, fsrc, regimes, sigma, window = df["y"].to_numpy(), df["pred"].to_numpy(), df["feature_source"].to_numpy(), df["regime"].to_numpy(), None, 96
    elif design == "3":
        df = generate_exogenous_series(cfg, rng)
        y, pred, fsrc, regimes, sigma, window = df["y"].to_numpy(), df["pred"].to_numpy(), df["feature_source"].to_numpy(), df["regime"].to_numpy(), df["sigma"].to_numpy(), 48
    else:
        if design == "4":
            g = gen_garch(rng)
        elif design == "5":
            g = gen_longmem(rng)
        elif design == "6a":
            g = gen_smooth(rng, False)
        elif design == "6b":
            g = gen_smooth(rng, True)
        else:
            raise ValueError(design)
        y, pred, sigma = g["y"], g["pred"], g["sigma"]
        fsrc, regimes, window = y, None, 96
    feats = local_spectral_features(fsrc, 24, window=window)
    return dict(design=design, cfg=cfg, y=y, pred=pred, feats=feats, regimes=regimes, sigma=sigma)


# ---------------------------------------------------------------------------
# bins and conditional coverage for the test block
# ---------------------------------------------------------------------------
def test_bins(design: str, d: dict):
    T = N - CAL_END
    if design in ("1", "1b", "2", "3"):
        lab = np.asarray(d["regimes"])[CAL_END:].astype(int)
        nb = 4
        return lab, nb
    if design == "5":
        return (np.arange(T) // 120).astype(int), 8
    sig = d["sigma"][CAL_END:]
    qs = np.quantile(sig, [0.25, 0.5, 0.75])
    return np.searchsorted(qs, sig, side="right").astype(int), 4


def cond_cov_fn(design: str, d: dict):
    """Return f(r [S,T]) -> true conditional coverage [S,T], or None when the law is not known (1, 2, 5)."""
    if design in ("3", "4", "6a", "6b"):
        sig = d["sigma"][CAL_END:]
        return lambda r: 2.0 * ndtr(r / sig[None, :]) - 1.0
    if design == "1b":
        reg = np.asarray(d["regimes"])[CAL_END:].astype(int)
        m, s = np.sqrt(0.9), np.sqrt(0.1)

        def f(r):
            out = np.empty_like(r)
            for g in range(4):
                k = reg == g
                x = r[:, k]
                if g == 0:
                    out[:, k] = 2.0 * ndtr(x) - 1.0
                elif g == 1:
                    out[:, k] = 2.0 * student_t.cdf(x * np.sqrt(3.0), 3) - 1.0
                elif g == 2:
                    out[:, k] = np.minimum(x / np.sqrt(3.0), 1.0)
                else:
                    out[:, k] = 0.5 * (ndtr((x - m) / s) - ndtr((-x - m) / s)) + 0.5 * (ndtr((x + m) / s) - ndtr((-x + m) / s))
            return out

        return f
    return None


# ---------------------------------------------------------------------------
# metrics of a radii array
# ---------------------------------------------------------------------------
def metrics(r: np.ndarray, alev, abs_err, bins, nb, ccfn):
    """r: [S,T]. Returns dict of arrays over S."""
    r = np.atleast_2d(r)
    S = r.shape[0]
    cov = (abs_err[None, :] <= r)
    out = dict(
        IS=E.interval_score_sym(abs_err[None, :], r).mean(axis=1),
        COV=cov.mean(axis=1),
        WID=2.0 * r.mean(axis=1),
    )
    b = np.full((S, nb), np.nan)
    for g in range(nb):
        k = bins == g
        if k.any():
            b[:, g] = cov[:, k].mean(axis=1)
    out["BIN"] = b
    if ccfn is not None:
        out["CCE"] = np.abs(ccfn(r) - 0.90).mean(axis=1)
    else:
        out["CCE"] = np.full(S, np.nan)
    if alev is not None:
        out["SHLO"] = (alev <= E.LO + 1e-12).mean(axis=1)
        out["SHHI"] = (alev >= E.HI - 1e-12).mean(axis=1)
    else:
        out["SHLO"] = np.full(S, np.nan)
        out["SHHI"] = np.full(S, np.nan)
    return out


# ---------------------------------------------------------------------------
# one repetition: all variants
# ---------------------------------------------------------------------------
def run_rep(d: dict, steps=None, with_plain=True, with_pid=True, with_agaci=True, with_bw_all=True):
    """Returns (res, radii, info). res: variant -> metrics dict; radii: variant -> [S,T] float64."""
    design, cfg = d["design"], d["cfg"]
    y, pred, feats = d["y"], d["pred"], d["feats"]
    steps = E.STEP_GRID if steps is None else np.asarray(steps, dtype=float)
    err = y - pred
    sc = np.abs(err)
    cal_s, test_s = sc[TRAIN_END:CAL_END], sc[CAL_END:]
    test_err = err[CAL_END:]
    cal_f, test_f = feats[TRAIN_END:CAL_END], feats[CAL_END:]
    bins, nb = test_bins(design, d)
    ccfn = cond_cov_fn(design, d)
    n_cal = CAL_END - TRAIN_END
    idx = np.arange(N)
    ct = ((idx[TRAIN_END:CAL_END] - TRAIN_END) / n_cal)[:, None]
    tt = ((idx[CAL_END:] - TRAIN_END) / n_cal)[:, None]
    bw_spec = choose_spectral_bandwidth(cal_s, cal_f, cfg)
    bw_rec = choose_spectral_bandwidth(cal_s, ct, cfg)
    abs_test = test_s
    res, radii = {}, {}
    info = dict(bw_spec=bw_spec, bw_rec=bw_rec)

    def put(name, r, alev=None, st=None):
        r = np.atleast_2d(r)
        radii[name] = r
        res[name] = metrics(r, alev, abs_test, bins, nb, ccfn)

    # split
    n = len(cal_s)
    rk = int(min(np.ceil((n + 1) * (1 - E.ALPHA) - E.RANK_TOL), n))
    put("split", np.full((1, len(test_s)), np.sort(cal_s)[rk - 1]))
    r, al = E.aci_paths(cal_s, test_s, steps)
    put("aci", r, al)
    r, al = E.scaled_paths(cal_s, test_s, steps)
    put("scaled", r, al)
    if design in ("1", "1b", "2", "3"):
        reg_cal = np.asarray(d["regimes"])[TRAIN_END:CAL_END]
        reg_test = np.asarray(d["regimes"])[CAL_END:]
        r, al = E.oracle_paths(cal_s, reg_cal, test_s, reg_test, steps, rank="rc")
        put("oracle_rc", r, al)
        if with_plain:
            r, al = E.oracle_paths(cal_s, reg_cal, test_s, reg_test, steps, rank="plain")
            put("oracle_plain", r, al)
    # spectral at each grid bandwidth (joint sensitivity) and at the selected one
    grid = cfg.spectral_bandwidth_grid if with_bw_all else (bw_spec,)
    done = {}
    for bw in grid:
        kp = E.kernel_paths(cal_s, cal_f, test_s, test_f, bw, steps)
        done[bw] = kp
        put(f"spec_rc@{bw}", kp["rc"]["radii"], kp["rc"]["alev"])
        if with_plain:
            put(f"spec_plain@{bw}", kp["plain"]["radii"], kp["plain"]["alev"])
    kp = done.get(bw_spec) or E.kernel_paths(cal_s, cal_f, test_s, test_f, bw_spec, steps)
    put("spec_rc", kp["rc"]["radii"], kp["rc"]["alev"])
    if with_plain:
        put("spec_plain", kp["plain"]["radii"], kp["plain"]["alev"])
    kr = E.kernel_paths(cal_s, ct, test_s, tt, bw_rec, steps)
    put("rec_rc", kr["rc"]["radii"], kr["rc"]["alev"])
    if with_plain:
        put("rec_plain", kr["plain"]["radii"], kr["plain"]["alev"])
    if with_pid:
        pr = np.vstack([conformal_pid(cal_s, test_s, 24, scorecast=False, lr=float(lr))[1] for lr in E.PID_STEPS])
        put("pid", pr)
    if with_agaci:
        _, up = E.agaci_paths(cal_s, test_s, test_err, E.AGACI5)
        put("agaci5", up)
        _, up = E.agaci_paths(cal_s, test_s, test_err, E.BASE_STEPS)
        put("agaci10", up)
    return res, radii, info
