"""Extension study of paper A (rules: a frozen rule file whose hash is held by the authors; neither is shipped).

    python code/study.py --stage dev            development origins 1 and 2 only; writes dev_results.csv, frozen_settings.json
    python code/study.py --stage eval           evaluation origins 3 and 4, ONE run, after the freeze file verifies;
                                                writes eval_results.csv and the P1, P2, P3 tables and verdict labels
    python code/study.py --stage eval --smoke   code-path test on DEVELOPMENT origins only (scratch folder, deleted, nothing printed)

Split S2 (rule file, section 3): development = rolling origins 1 and 2 (test blocks start at 0.55 n and 0.65 n),
evaluation = origins 3 and 4 (0.75 n and 0.85 n). Each test block is 0.10 n; the calibration window is the 0.20 n before it;
the forecaster is trained before the calibration window (geometry of test2_lib.origin_geometry).
In the development stage the series is read only up to the end of the development block (pandas nrows); the evaluation test
blocks are never loaded, and asserted absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJ = STUDY.parent
sys.path.insert(0, str(PROJ / "new_series" / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist

os.environ.setdefault("SERIES_SET", "new")
import engine as E  # noqa: E402
import test2_lib as T  # noqa: E402
import series_source as SS  # noqa: E402
from benchmark_rolling_origin import series_specs as first_series_specs  # noqa: E402
from benchmark_rolling_origin_v2 import FRACTIONS, GRID as RECENCY_GRID  # noqa: E402
from simulation_study import choose_spectral_bandwidth, local_spectral_features, weighted_quantile  # noqa: E402

E.set_rank_tol(1e-9)
ALPHA = E.ALPHA
STEP_GRID = E.STEP_GRID
DEFAULT_STEP = 0.005
assert STEP_GRID[0] == DEFAULT_STEP and len(STEP_GRID) == 12

FORECASTERS = ("arima", "regression")           # ARIMA primary, regression secondary
METHODS = ("aci_equal", "aci_recency", "spectral", "olcp", "rescp")
NEW_METHODS = ("aci_recency", "spectral", "olcp", "rescp")
REGIMES = ("default", "tuned", "joint")          # joint = sensitivity S1, reported, not deciding
C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
TAU_GRID = (0.05, 0.1, 0.2, 0.5, 1.0)
BW_GRID = tuple(float(b) for b in RECENCY_GRID)
assert BW_GRID == (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
PARAM_GRID = {"aci_equal": (None,), "aci_recency": BW_GRID, "spectral": BW_GRID, "olcp": C_GRID, "rescp": TAU_GRID}
PARAM_NAME = {"aci_equal": None, "aci_recency": "bandwidth", "spectral": "bandwidth", "olcp": "c", "rescp": "tau"}
L_FEAT = 6
N_RES, RHO, IN_SCALE, RES_SEED = 100, 0.9, 1.0, 20261226
BOOT_SEED, BOOT_DRAWS = 20261227, 20000
DEV_ORIGINS = (1, 2)
EVAL_ORIGINS = (3, 4)
assert not set(DEV_ORIGINS) & set(EVAL_ORIGINS)
MIN_N_MAIN = 400
SHORT_SERIES = ("Nile flow", "U.S. real GDP", "Sunspots")
KILLTEST_SERIES = ("EIA_CRUDE_STOCKS_W", "EIA_ETHANOL_PROD_W", "EIA_GASOLINE_STOCKS_W", "EIA_NATGAS_STORAGE_W",
                   "EIA_REFINERY_UTIL_W", "ONS_D7BT", "ZEN_SAUGEEN_DAY", "ZEN_USBIRTHS_DAY")
MATERIAL = 1.0          # percent
T_LEVEL = 0.9875        # two-sided 98.75 % interval
COV_COST_LINE = 0.01

OUT_DEV = STUDY / "dev_results.csv"
OUT_FROZEN = STUDY / "frozen_settings.json"
OUT_EVAL = STUDY / "eval_results.csv"
FROZEN_SHA = STUDY / "FROZEN.sha256"
PREREG = STUDY / "PREREG.md"
FROZEN_FILES = ["PREREG.md", "code/study.py", "code/sanity.py", "code/test_analysis.py", "frozen_settings.json"]

FREQ = {"U.S. utilities": "monthly", "U.S. gasoline": "weekly", "Seattle temperature": "daily", "German electricity": "daily",
        "Mauna Loa CO2": "weekly", "Sunspots": "annual", "El Nino": "monthly", "U.S. real GDP": "quarterly", "Nile flow": "annual"}
OBS_PER_YEAR = {"annual": 1, "quarterly": 4, "monthly": 12, "weekly": 52, "daily": 365}


# ----------------------------------------------------------------------------------------------
# series table and data views
# ----------------------------------------------------------------------------------------------
def count_rows(path: Path) -> int:
    """Number of data rows = non-blank lines minus the header. Reads bytes only; no value is parsed."""
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                n += 1
    return n - 1


def series_table():
    """All 21 series: the nine of the first run, then the twelve new ones in draw order. 'main' = at least 400 observations (E3)."""
    entries = []
    for si, sp in enumerate(first_series_specs()):
        entries.append(dict(name=sp.name, spec=sp, si=si, source="first", freq=FREQ[sp.name], arima_dir=PROJ / "outputs" / "arima_preds"))
    freq_new = dict(SS.NEW_TABLE)
    for si, sp in enumerate(SS.series_specs()):
        entries.append(dict(name=sp.name, spec=sp, si=si, source="new", freq=freq_new[sp.name], arima_dir=PROJ / "new_series" / "run" / "arima_preds"))
    for e in entries:
        e["n"] = count_rows(e["spec"].path)
        e["set"] = "main" if e["n"] >= MIN_N_MAIN else "short"
    short = tuple(e["name"] for e in entries if e["set"] == "short")
    assert set(short) == set(SHORT_SERIES), short
    assert sum(e["set"] == "main" for e in entries) == 18
    return entries


def geometry(n, origin, cap=None):
    """(train_end, test_start, test_end, cal_len). `cap` shortens the test block (used so that the development block never reaches
    the first evaluation test point, which can lie one index before the nominal end of origin 2's block)."""
    tr, ts, te, cl = T.origin_geometry(n, FRACTIONS[origin - 1])
    if cap is not None:
        te = min(te, cap)
    return tr, ts, te, cl


def dev_cap(n):
    """First index of the first evaluation test block: the development block ends strictly before it."""
    return T.origin_geometry(n, FRACTIONS[EVAL_ORIGINS[0] - 1])[1]


def read_values(spec, upto=None):
    """Same cleaning as benchmark_rolling_origin.load_series; `upto` reads only the first rows (pandas nrows)."""
    frame = pd.read_csv(spec.path, nrows=upto)
    v = pd.to_numeric(frame[spec.value_column], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("non-finite values in " + spec.name)
    return v


class View:
    """Values of one series that a stage may use. values has length n; entries at index >= known are NaN (never loaded)."""

    def __init__(self, entry, mode, origins):
        self.entry, self.mode, self.origins = entry, mode, tuple(origins)
        self.n = entry["n"]
        if mode == "dev":
            assert set(origins) <= set(DEV_ORIGINS), "development view asked for an evaluation origin"
            cap = dev_cap(self.n)
            self.cap = cap
            self.known = max(geometry(self.n, o, cap)[2] for o in origins)
            assert self.known <= cap
            v = read_values(entry["spec"], upto=self.known)
            assert len(v) == self.known
            self.values = np.full(self.n, np.nan)
            self.values[: self.known] = v
            assert np.isnan(self.values[self.known:]).all()
        else:
            self.cap = None
            self.known = self.n
            self.values = read_values(entry["spec"])
            assert len(self.values) == self.n, "row count mismatch for " + entry["name"]

    def geom(self, origin):
        assert origin in self.origins, f"origin {origin} not allowed in this view {self.origins}"
        g = geometry(self.n, origin, self.cap)
        assert g[2] <= self.known
        return g


def arima_file(entry, origin):
    return entry["arima_dir"] / f"arima_{entry['si']}_{origin}.npy"


# ----------------------------------------------------------------------------------------------
# reservoir (ResCP-style) and features
# ----------------------------------------------------------------------------------------------
_RES_CACHE: dict = {}


def reservoir_matrices(seed):
    """Input weights drawn first (uniform(-1,1), 100), then the 100x100 uniform(-1,1) matrix rescaled to spectral radius 0.9.
    `seed` is an int or a numpy SeedSequence."""
    key = seed if isinstance(seed, int) else tuple(seed.spawn_key) + (seed.entropy,)
    if key not in _RES_CACHE:
        rng = np.random.default_rng(seed)
        w_in = rng.uniform(-1.0, 1.0, N_RES) * IN_SCALE
        W = rng.uniform(-1.0, 1.0, (N_RES, N_RES))
        W *= RHO / np.max(np.abs(np.linalg.eigvals(W)))
        _RES_CACHE[key] = (w_in, W)
    return _RES_CACHE[key]


def reservoir_states(z, seed=RES_SEED):
    """Row t = state after the inputs z[0..t-1] (causal: z[t] is not in it). No leak, tanh."""
    w_in, W = reservoir_matrices(seed)
    S = np.empty((len(z), N_RES))
    r = np.zeros(N_RES)
    for t in range(len(z)):
        S[t] = r
        r = np.tanh(w_in * z[t] + W @ r)
    return S


def alt_seeds():
    """Four more seeds from SeedSequence(20261226) (children by spawn); reported, never used to choose anything."""
    return list(np.random.SeedSequence(RES_SEED).spawn(4))


def unit_rows(S):
    nrm = np.linalg.norm(S, axis=1, keepdims=True)
    return S / np.where(nrm > 0, nrm, 1.0)


class Bundle:
    """Everything one (series, forecaster, origin) needs. All data come from indices < te (asserted by the caller through View.geom)."""

    def __init__(self, entry, fc, origin, view):
        self.entry, self.name, self.fc, self.origin = entry, entry["name"], fc, origin
        spec = entry["spec"]
        n = view.n
        tr, ts, te, cl = view.geom(origin)
        self.tr, self.ts, self.te, self.cl = tr, ts, te, cl
        v = view.values
        if fc == "regression":
            pred = T.regression_pred(spec, v, tr)
        else:
            arr = np.load(arima_file(entry, origin))
            full_len = T.origin_geometry(n, FRACTIONS[origin - 1])[2] - tr
            assert len(arr) == full_len, "ARIMA forecast length does not match the geometry"
            pred = np.full(n, np.nan)
            pred[tr:te] = arr[: te - tr]
        scores = np.abs(v - pred)
        self.init_s, self.test_s = scores[tr:ts].copy(), scores[ts:te].copy()
        assert np.isfinite(self.init_s).all() and np.isfinite(self.test_s).all()
        self.scale = max(float(np.median(self.init_s)), 1e-8)
        # features, all from indices < te
        vk = v[:te]
        assert np.isfinite(vk).all()
        mu, sd = float(np.mean(vk[:tr])), float(np.std(vk[:tr]))
        sd = sd if sd > 1e-12 else 1.0
        self.z = (vk - mu) / sd
        self.f_spec = local_spectral_features(vk, spec.period, window=spec.spectral_window)[tr:te]
        assert tr >= L_FEAT
        self.f_olcp = np.stack([self.z[t - L_FEAT:t] for t in range(tr, te)])
        self.cal_t = ((np.arange(tr, ts) - tr) / cl)[:, None]
        self.test_t = ((np.arange(ts, te) - tr) / cl)[:, None]
        self.last_index = te - 1
        self._states = {}
        self._med = None

    @property
    def n0(self):
        return len(self.init_s)

    def states(self, seed=RES_SEED):
        key = seed if isinstance(seed, int) else tuple(seed.spawn_key) + (seed.entropy,)
        if key not in self._states:
            self._states[key] = unit_rows(reservoir_states(self.z, seed)[self.tr:self.te])
        return self._states[key]

    def med_dist(self):
        """Median pairwise distance of the OLCP-style features in the calibration window (features only, no scores)."""
        if self._med is None:
            d = float(np.median(pdist(self.f_olcp[: self.n0])))
            self._med = d if d > 1e-12 else 1.0
        return self._med


# ----------------------------------------------------------------------------------------------
# weighted ACI: OLCP-style and ResCP-style (generic route); recency and spectral go through engine.kernel_paths
# ----------------------------------------------------------------------------------------------
def multi_paths(init_s, test_s, base_fn, raw_fn, params, steps, check=None):
    """Radii [P,S,T] and cap flags [P,S,T]. At test time j, base_fn(end) is a vector over the first end = n0 + j points (calibration and
    test points seen so far); raw_fn(base, param) gives non-negative raw weights (peak 1, equal weights = all ones). Rank rule of
    engine.kernel_paths 'rc': target (1-a)(1+1/mass) - 1e-12 on the normalised cumulative weight, mass = sum of raw weights; a
    target above one returns the largest score (the 'cap'). a <- clip(a + step (0.10 - miss), 0.005, 0.50)."""
    steps = np.asarray(steps, dtype=float)
    n0, T_, P, S = len(init_s), len(test_s), len(params), len(steps)
    pool = E.SortedPool(init_s)
    a = np.full((P, S), ALPHA)
    radii = np.empty((P, S, T_))
    above = np.zeros((P, S, T_), dtype=bool)
    for j in range(T_):
        end = n0 + j
        base = base_fn(end)
        n = len(pool)
        for p, prm in enumerate(params):
            raw = raw_fn(base, prm)
            total = float(raw.sum())
            if not total > 0:
                raw = np.ones(end)
                total = float(end)
            w = raw / total
            if check is not None:
                check(j, p, raw, w)
            cdf = np.cumsum(w[pool.idx])
            target = (1.0 - a[p]) * (1.0 + 1.0 / total)
            above[p, :, j] = target > 1.0
            idx = np.minimum(np.searchsorted(cdf, target - 1e-12, side="left"), n - 1)
            r = pool.vals[idx]
            radii[p, :, j] = r
            miss = (test_s[j] > r).astype(float)
            a[p] = np.clip(a[p] + steps * (ALPHA - miss), E.LO, E.HI)
        pool.insert(float(test_s[j]), end)
    return radii, above


def olcp_fns(b):
    F = b.f_olcp
    med = b.med_dist()

    def base_fn(end):
        return np.linalg.norm(F[:end] - F[end][None, :], axis=1)

    def raw_fn(base, c):
        return np.exp(-base / (c * med))     # c = inf gives h = inf: all weights exactly 1

    return base_fn, raw_fn


def rescp_fns(b, seed=RES_SEED):
    S = b.states(seed)

    def base_fn(end):
        return S[:end] @ S[end]

    def raw_fn(base, tau):          # softmax numerator exp(cos/tau) times exp(-1/tau): weights in (0,1], equal weights = all ones
        return np.exp((base - 1.0) / tau)

    return base_fn, raw_fn


def run_grid(b, method, params, steps, check=None, seed=RES_SEED):
    """Radii [P,S,T] and cap flags [P,S,T] for a list of parameter values (None for ACI-equal) and steps."""
    steps = np.asarray(steps, dtype=float)
    if method == "aci_equal":
        radii, alev = E.aci_paths(b.init_s, b.test_s, steps)
        n_pool = b.n0 + np.arange(len(b.test_s))
        cap = (1.0 - alev) * (1.0 + 1.0 / n_pool[None, :]) > 1.0
        return radii[None], cap[None]
    if method in ("aci_recency", "spectral"):
        fc_, ft_ = (b.cal_t, b.test_t) if method == "aci_recency" else (b.f_spec[: b.n0], b.f_spec[b.n0:])
        rad, cap = [], []
        for bw in params:
            kp = E.kernel_paths(b.init_s, fc_, b.test_s, ft_, float(bw), steps, ranks=("rc",))
            rad.append(kp["rc"]["radii"])
            cap.append(kp["rc"]["above"])
        return np.stack(rad), np.stack(cap)
    if method == "olcp":
        base_fn, raw_fn = olcp_fns(b)
    elif method == "rescp":
        base_fn, raw_fn = rescp_fns(b, seed)
    else:
        raise ValueError(method)
    return multi_paths(b.init_s, b.test_s, base_fn, raw_fn, list(params), steps, check)


def score_block(b, radii, cap):
    """coverage, width, interval score, NIS, cap share, each [P,S]."""
    ts = b.test_s[None, None, :]
    cov = (ts <= radii).mean(axis=2)
    isc = E.interval_score_sym(ts, radii).mean(axis=2)
    return dict(cov=cov, wid=2.0 * radii.mean(axis=2), isc=isc, nis=isc / b.scale, cap=cap.mean(axis=2))


# ----------------------------------------------------------------------------------------------
# parameter rule (paper A): first 70 % of the calibration window as reference, last 30 % as validation;
# smallest mean width among parameters with validation coverage >= 0.90, else the one closest to 0.90
# ----------------------------------------------------------------------------------------------
def validate_generic(cal_s, dist_fn, raw_fn, grid):
    """dist_fn(val_rows, ref_rows) -> base matrix; raw_fn(base, param) -> raw weights. Returns the chosen grid index."""
    L = len(cal_s)
    split = min(max(5, int(0.70 * L)), L - 5)
    ref, val = cal_s[:split], cal_s[split:]
    base = dist_fn(slice(split, L), slice(0, split))            # [n_val, n_ref]
    cands = []
    for prm in grid:
        q_values, covered = [], []
        for i in range(len(val)):
            w = raw_fn(base[i], prm)
            if w.sum() <= 0:
                w = np.ones_like(w)
            w = w / w.sum()
            q = weighted_quantile(ref, w, 1 - ALPHA)
            q_values.append(q)
            covered.append(float(val[i] <= q))
        cands.append((prm, float(np.mean(covered)), float(2 * np.mean(q_values))))
    feasible = [i for i, c in enumerate(cands) if c[1] >= 1 - ALPHA]
    if feasible:
        return min(feasible, key=lambda i: cands[i][2])
    return min(range(len(cands)), key=lambda i: (abs(cands[i][1] - (1 - ALPHA)), cands[i][2]))


def rule_index(b, method, seed=RES_SEED):
    """Index into PARAM_GRID[method] chosen by the rule on this origin's calibration window only (scores before test_start)."""
    grid = PARAM_GRID[method]
    if method == "aci_equal":
        return 0
    cfg = T.CFG
    if method in ("aci_recency", "spectral"):
        feats = b.cal_t if method == "aci_recency" else b.f_spec[: b.n0]
        bw = choose_spectral_bandwidth(b.init_s, feats, cfg)
        return grid.index(float(bw))
    n0 = b.n0
    if method == "olcp":
        med = b.med_dist()
        F = b.f_olcp[:n0]
        dist_fn = lambda vs, rs: cdist(F[vs], F[rs])                       # noqa: E731
        raw_fn = lambda base, c: np.exp(-base / (c * med))                 # noqa: E731
    else:
        S = b.states(seed)[:n0]
        dist_fn = lambda vs, rs: S[vs] @ S[rs].T                           # noqa: E731
        raw_fn = lambda base, tau: np.exp((base - 1.0) / tau)              # noqa: E731
    return validate_generic(b.init_s, dist_fn, raw_fn, grid)


# ----------------------------------------------------------------------------------------------
# selection helpers
# ----------------------------------------------------------------------------------------------
def pick_step(nis_by_step):
    """Lowest mean NIS; ties (within 1e-12 relative) go to the smaller step (grid order is ascending)."""
    m = float(np.min(nis_by_step))
    ok = np.where(nis_by_step <= m + 1e-12 * abs(m) + 1e-15)[0]
    return int(ok[0])


def pick_joint(M):
    """argmin over [P,S]; ties to the smaller step, then the smaller parameter."""
    m = float(np.min(M))
    ok = np.argwhere(M <= m + 1e-12 * abs(m) + 1e-15)
    order = sorted(ok.tolist(), key=lambda ps: (ps[1], ps[0]))
    return tuple(order[0])


# ----------------------------------------------------------------------------------------------
# series features for P2 (data before 0.55 n only)
# ----------------------------------------------------------------------------------------------
def stl_strength(values, period):
    from statsmodels.tsa.seasonal import STL
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = STL(np.asarray(values, float), period=int(period)).fit()
        seas, rem = res.seasonal, res.resid
        return float(max(0.0, 1.0 - np.var(rem) / np.var(seas + rem)))
    except Exception as exc:  # reported, not hidden
        print(f"  STL failed ({exc})", flush=True)
        return float("nan")


# ----------------------------------------------------------------------------------------------
# development stage
# ----------------------------------------------------------------------------------------------
def dev_units(entries=None, verbose=True):
    """Yields (entry, view, fc, [bundles for origins 1, 2]). Units without stored ARIMA forecasts for both dev origins are skipped and reported."""
    for entry in (entries or series_table()):
        view = View(entry, "dev", DEV_ORIGINS)
        for fc in FORECASTERS:
            if fc == "arima" and not all(arima_file(entry, o).exists() for o in DEV_ORIGINS):
                print(f"  skipped (no ARIMA forecast): {entry['name']}", flush=True)
                continue
            bundles = []
            for o in DEV_ORIGINS:
                b = Bundle(entry, fc, o, view)
                assert b.last_index < view.known <= view.cap, "development bundle reaches past the development block"
                bundles.append(b)
            yield entry, view, fc, bundles


def stage_dev():
    t0 = time.time()
    rows, settings, sinfo, skipped = [], [], {}, []
    seen_units = set()
    for entry, view, fc, bundles in dev_units():
        name = entry["name"]
        seen_units.add((name, fc))
        if name not in sinfo:
            n = entry["n"]
            sinfo[name] = dict(set=entry["set"], n=n, freq=entry["freq"], obs_per_year=OBS_PER_YEAR[entry["freq"]], period=entry["spec"].period,
                               spectral_window=entry["spec"].spectral_window, dev_known=view.known, dev_cap=view.cap,
                               stl_seasonal_strength=stl_strength(view.values[: int(0.55 * n)], entry["spec"].period))
            assert int(0.55 * n) <= view.known
        for method in METHODS:
            params = list(PARAM_GRID[method])
            nis_o, cov_o, rule_p, ntest = [], [], [], []
            for b in bundles:
                radii, cap = run_grid(b, method, params, STEP_GRID)
                sc = score_block(b, radii, cap)
                nis_o.append(sc["nis"])
                cov_o.append(sc["cov"])
                ntest.append(len(b.test_s))
                ri = rule_index(b, method)
                rule_p.append(ri)
                for p, prm in enumerate(params):
                    for s, st in enumerate(STEP_GRID):
                        rows.append(dict(series=name, set=entry["set"], forecaster=fc, origin=b.origin, method=method, param_name=PARAM_NAME[method],
                                         param=prm, is_rule_param=bool(p == ri), step=float(st), coverage=sc["cov"][p, s], width=sc["wid"][p, s],
                                         interval_score=sc["isc"][p, s], nis=sc["nis"][p, s], cap_share=sc["cap"][p, s], n_cal=b.n0, n_test=len(b.test_s)))
            nis_o, cov_o = np.array(nis_o), np.array(cov_o)             # [O,P,S]
            rule_nis = np.stack([nis_o[o, rule_p[o], :] for o in range(len(bundles))]).mean(axis=0)   # mean over dev origins, [S]
            rule_cov = np.stack([cov_o[o, rule_p[o], :] for o in range(len(bundles))]).mean(axis=0)
            s_t = pick_step(rule_nis)
            base = dict(series=name, set=entry["set"], forecaster=fc, method=method, param_name=PARAM_NAME[method])
            settings.append(dict(base, regime="default", step=float(STEP_GRID[0]), param_mode="none" if method == "aci_equal" else "rule", param=None,
                                 dev_rule_param_by_origin=[params[i] for i in rule_p], dev_mean_nis=float(rule_nis[0]), dev_mean_coverage=float(rule_cov[0])))
            settings.append(dict(base, regime="tuned", step=float(STEP_GRID[s_t]), param_mode="none" if method == "aci_equal" else "rule", param=None,
                                 dev_rule_param_by_origin=[params[i] for i in rule_p], dev_mean_nis=float(rule_nis[s_t]), dev_mean_coverage=float(rule_cov[s_t])))
            p_j, s_j = pick_joint(nis_o.mean(axis=0))
            settings.append(dict(base, regime="joint", step=float(STEP_GRID[s_j]), param_mode="none" if method == "aci_equal" else "fixed", param=params[p_j],
                                 dev_rule_param_by_origin=None, dev_mean_nis=float(nis_o.mean(axis=0)[p_j, s_j]), dev_mean_coverage=float(cov_o.mean(axis=0)[p_j, s_j])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DEV, index=False)
    meta = dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S"), prereg_sha256=hashlib.sha256(PREREG.read_bytes()).hexdigest(),
        split="S2: development = origins 1 and 2 (test blocks from 0.55 n and 0.65 n; the origin-2 block is cut at the first evaluation test point); evaluation = origins 3 and 4",
        step_grid=[float(x) for x in STEP_GRID], default_step=DEFAULT_STEP, c_grid=list(C_GRID), tau_grid=list(TAU_GRID), bandwidth_grid=list(BW_GRID), L=L_FEAT,
        reservoir=dict(units=N_RES, spectral_radius=RHO, input_scaling=IN_SCALE, leak=0, seed=RES_SEED),
        parameter_rule="paper A rule on each origin's own calibration window (first 70 % reference, last 30 % validation); the same code runs in the evaluation stage on each evaluation origin; parameters are therefore not frozen for default/tuned",
        step_rule="tuned = lowest mean NIS over the development origins at the rule parameters; ties to the smaller step. joint (S1, sensitivity) = lowest mean NIS over (parameter, step) with the parameter fixed across origins",
        n_units=len(seen_units),
    )
    OUT_FROZEN.write_text(json.dumps(dict(meta=meta, series=sinfo, settings=settings), indent=1))
    print(f"dev stage done: {len(df)} grid rows, {len(settings)} frozen settings, {len(seen_units)} units, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------
# evaluation: run
# ----------------------------------------------------------------------------------------------
def verify_frozen():
    if not FROZEN_SHA.exists():
        sys.exit("REFUSED: the freeze file does not exist")
    want = {}
    for line in FROZEN_SHA.read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            want[name.strip().lstrip("*")] = h
    for name in FROZEN_FILES:
        p = STUDY / name
        if name not in want:
            sys.exit(f"REFUSED: {name} is not listed in the freeze file")
        if hashlib.sha256(p.read_bytes()).hexdigest() != want[name]:
            sys.exit(f"REFUSED: hash of {name} does not match the freeze file")
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != (STUDY / "PREREG.sha256").read_text().split()[0]:
        sys.exit("REFUSED: the rule file does not match its hash file")
    if OUT_EVAL.exists():
        sys.exit("REFUSED: eval_results.csv already exists; the evaluation is one run (record any repeat in the study report)")


def eval_rows_for_bundle(b, lookup, entry):
    """All eval rows of one bundle: methods x regimes (rule/fixed parameters, frozen step), plus ResCP seed variants (default and tuned)."""
    rows = []

    def add(method, regime, variant, prm, step, sc, p, s):
        rows.append(dict(series=b.name, set=entry["set"], forecaster=b.fc, origin=b.origin, method=method, regime=regime, variant=variant,
                         param_name=PARAM_NAME[method], param=prm, step=float(step), coverage=float(sc["cov"][p, s]), width=float(sc["wid"][p, s]),
                         interval_score=float(sc["isc"][p, s]), nis=float(sc["nis"][p, s]), cap_share=float(sc["cap"][p, s]),
                         n_test=len(b.test_s), n_cal=b.n0))

    def run_method(method, variant, seed, regimes):
        grid = PARAM_GRID[method]
        ri = rule_index(b, method, seed) if method != "aci_equal" else 0
        req = {}                                          # param value -> list of (regime, step)
        for rg in regimes:
            st = lookup[(b.name, b.fc, method, rg)]
            prm = None if method == "aci_equal" else (grid[ri] if st["param_mode"] == "rule" else st["param"])
            req.setdefault(prm, []).append((rg, st["step"]))
        for prm, lst in req.items():
            steps = [x[1] for x in lst]
            radii, cap = run_grid(b, method, [prm], steps, seed=seed)
            sc = score_block(b, radii, cap)
            for k, (rg, st) in enumerate(lst):
                add(method, rg, variant, prm, st, sc, 0, k)

    for method in METHODS:
        run_method(method, "main", RES_SEED, REGIMES)
    for k, sd in enumerate(alt_seeds(), start=1):
        run_method("rescp", f"seed{k}", sd, ("default", "tuned"))
    return rows


def run_eval(view_mode, origins, lookup, entries):
    rows = []
    for entry in entries:
        if not any((entry["name"], fc, "aci_equal", "default") in lookup for fc in FORECASTERS):
            print(f"  no settings for {entry['name']}", flush=True)
            continue
        view = View(entry, view_mode, origins)
        for fc in FORECASTERS:
            if (entry["name"], fc, "aci_equal", "default") not in lookup:
                continue
            for o in origins:
                if fc == "arima" and not arima_file(entry, o).exists():
                    print(f"  skipped (no ARIMA forecast): {entry['name']} origin {o}", flush=True)
                    continue
                b = Bundle(entry, fc, o, view)
                rows.extend(eval_rows_for_bundle(b, lookup, entry))
    return pd.DataFrame(rows)


def load_lookup():
    fr = json.loads(OUT_FROZEN.read_text())
    return fr, {(s["series"], s["forecaster"], s["method"], s["regime"]): s for s in fr["settings"]}


# ----------------------------------------------------------------------------------------------
# analyses (functions of the evaluation table only; tested on synthetic data in test_analysis.py)
# ----------------------------------------------------------------------------------------------
def sign_flip_p(x, chunk_bits=16):
    """Exact two-sided sign-flip p over the series means: share of the 2^k sign patterns with |mean| >= |observed mean| (tolerance 1e-12)."""
    x = np.asarray(x, float)
    k = len(x)
    obs = abs(x.mean())
    total = 1 << k
    hits = 0
    chunk = 1 << min(chunk_bits, k)
    bit = (1 << np.arange(k, dtype=np.int64))
    for start in range(0, total, chunk):
        ids = np.arange(start, min(start + chunk, total), dtype=np.int64)
        signs = 1.0 - 2.0 * ((ids[:, None] & bit[None, :]) > 0)
        hits += int((np.abs((signs * x[None, :]).mean(axis=1)) >= obs - 1e-12).sum())
    return hits / total


def t_interval(x, level=T_LEVEL):
    x = np.asarray(x, float)
    k = len(x)
    m = float(x.mean())
    if k < 2:
        return m, float("nan"), float("nan")
    se = float(x.std(ddof=1)) / np.sqrt(k)
    q = float(stats.t.ppf(1 - (1 - level) / 2, k - 1))
    return m, m - q * se, m + q * se


def boot_interval(x, level=T_LEVEL, draws=BOOT_DRAWS, seed=BOOT_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 - (1 - level) / 2)])
    return float(lo), float(hi)


def label_of(lo, hi, line=MATERIAL):
    if hi < -line:
        return "MATERIAL GAIN"
    if lo > -line:
        return "NO MATERIAL GAIN"
    return "UNDECIDED"


def combined_label(lo_t, hi_t, p_sf, lo_b, hi_b):
    """Stated only where the t interval, the bootstrap interval and the sign-flip p agree. Agreement = same label from (a) and (c);
    and the sign-flip test at 1 - 0.9875 is significant exactly when the t interval excludes zero."""
    lt, lb = label_of(lo_t, hi_t), label_of(lo_b, hi_b)
    sf_sig = p_sf < (1 - T_LEVEL)
    t_sig = (lo_t > 0) or (hi_t < 0)
    if lt == lb and sf_sig == t_sig:
        return lt, lt, lb
    return "NOT STATED (checks disagree)", lt, lb


def verdict_from(label_default, label_tuned):
    if label_tuned == "MATERIAL GAIN":
        return "GAIN SURVIVES TUNING"
    if label_default == "MATERIAL GAIN" and label_tuned == "NO MATERIAL GAIN":
        return "TUNING REMOVES THE GAIN"
    if label_default == "NO MATERIAL GAIN" and label_tuned == "NO MATERIAL GAIN":
        return "NO GAIN TO REMOVE"
    return "NOT DECIDED"


def series_level(df):
    """Mean over the evaluation origins of NIS, coverage, cap share, per series x forecaster x method x regime x variant."""
    g = df.groupby(["series", "set", "forecaster", "method", "regime", "variant"], as_index=False).agg(
        nis=("nis", "mean"), coverage=("coverage", "mean"), cap_share=("cap_share", "mean"), n_origins=("origin", "nunique"))
    return g


def add_D(sl):
    """D = 100 (NIS_m - NIS_ref) / NIS_ref per series, against ACI-equal and against ACI-recency of the same regime (variant main).
    ACI-equal has no joint-regime step of its own beyond the tuned one: the joint row of ACI-equal is the tuned row."""
    key = ["series", "set", "forecaster", "regime"]
    main = sl[sl.variant == "main"]
    out = sl.copy()
    for ref_name, col in (("aci_equal", "D_equal"), ("aci_recency", "D_recency")):
        ref = main[main.method == ref_name][key + ["nis"]].rename(columns={"nis": "nis_ref"})
        out = out.merge(ref, on=key, how="left")
        out[col] = 100.0 * (out["nis"] - out["nis_ref"]) / out["nis_ref"]
        out = out.drop(columns="nis_ref")
    out["G_equal"] = -out["D_equal"]
    return out


def groups(sl):
    names = sorted(sl.series.unique())
    main = sorted(sl[sl.set == "main"].series.unique())
    unseen = [s for s in main if s not in KILLTEST_SERIES]
    return {"main": main, "unseen": unseen, "all21": names}


def p1_table(sd):
    """sd = series-level frame with D columns. One row per forecaster x regime x method x comparator x series group."""
    rows = []
    grp = groups(sd)
    for gname, members in grp.items():
        for fc in FORECASTERS:
            for rg in REGIMES:
                for method in NEW_METHODS:
                    for comp, col in (("aci_equal", "D_equal"), ("aci_recency", "D_recency")):
                        if comp == "aci_recency" and method == "aci_recency":
                            continue
                        sub = sd[(sd.method == method) & (sd.regime == rg) & (sd.forecaster == fc) & (sd.variant == "main") & (sd.series.isin(members))]
                        x = sub.set_index("series")[col].dropna()
                        if len(x) < 3:
                            continue
                        m, lo, hi = t_interval(x.to_numpy())
                        p = sign_flip_p(x.to_numpy())
                        blo, bhi = boot_interval(x.to_numpy())
                        lab, lt, lb = combined_label(lo, hi, p, blo, bhi)
                        rows.append(dict(group=gname, forecaster=fc, regime=rg, method=method, comparator=comp, k=len(x), mean_D=m, sd_D=float(x.std(ddof=1)),
                                         t_lo=lo, t_hi=hi, signflip_p=p, boot_lo=blo, boot_hi=bhi, label_t=lt, label_boot=lb, label=lab))
    return pd.DataFrame(rows)


def p3_table(sd):
    """Coverage and cap share per forecaster x regime x method (group main 18, and the other groups); difference from ACI-equal."""
    rows = []
    grp = groups(sd)
    for gname, members in grp.items():
        for fc in FORECASTERS:
            for rg in REGIMES:
                sub = sd[(sd.forecaster == fc) & (sd.regime == rg) & (sd.variant == "main") & (sd.series.isin(members))].copy()
                sub["abs_err"] = (sub.coverage - (1 - ALPHA)).abs()
                eq = sub[sub.method == "aci_equal"].set_index("series")
                for method in METHODS:
                    mm = sub[sub.method == method].set_index("series")
                    common = mm.index.intersection(eq.index)
                    if len(common) < 3:
                        continue
                    d = (mm.loc[common, "abs_err"] - eq.loc[common, "abs_err"]).to_numpy()
                    m, lo, hi = t_interval(d)
                    rows.append(dict(group=gname, forecaster=fc, regime=rg, method=method, k=len(common), mean_coverage=float(mm.loc[common, "coverage"].mean()),
                                     mean_abs_cov_error=float(mm.loc[common, "abs_err"].mean()), mace_diff_vs_equal=m, mace_diff_t_lo=lo, mace_diff_t_hi=hi,
                                     mace_diff_signflip_p=sign_flip_p(d) if method != "aci_equal" else float("nan"), cap_share=float(mm.loc[common, "cap_share"].mean())))
    return pd.DataFrame(rows)


def verdict_table(p1, p3):
    """Section 7 labels per method x forecaster x comparator x group (default and tuned cells), plus the coverage-cost tag."""
    rows = []
    for (gname, fc, method, comp), g in p1.groupby(["group", "forecaster", "method", "comparator"]):
        cell = {r.regime: r.label for r in g.itertuples()}
        if "default" not in cell or "tuned" not in cell:
            continue
        v = verdict_from(cell["default"], cell["tuned"])
        cost = []
        for rg in ("default", "tuned"):
            if cell[rg] == "MATERIAL GAIN" and comp == "aci_equal":
                q = p3[(p3.group == gname) & (p3.forecaster == fc) & (p3.regime == rg) & (p3.method == method)]
                if len(q) and float(q.mace_diff_vs_equal.iloc[0]) > COV_COST_LINE:
                    cost.append(rg)
        rows.append(dict(group=gname, forecaster=fc, method=method, comparator=comp, label_default=cell["default"], label_tuned=cell["tuned"], label_joint=cell.get("joint"),
                         verdict=v, with_coverage_cost=",".join(cost)))
    return pd.DataFrame(rows)


def p2_tables(sd, info):
    """Survivors in the tuned regime (G >= 1 % against ACI-equal) with fixed series features; rank correlations. Descriptive only."""
    rows, corr = [], []
    for fc in FORECASTERS:
        for method in NEW_METHODS:
            sub = sd[(sd.forecaster == fc) & (sd.regime == "tuned") & (sd.method == method) & (sd.variant == "main") & (sd.set == "main")].copy()
            sub["n"] = sub.series.map(lambda s: info[s]["n"])
            sub["obs_per_year"] = sub.series.map(lambda s: info[s]["obs_per_year"])
            sub["freq"] = sub.series.map(lambda s: info[s]["freq"])
            sub["seasonal_strength"] = sub.series.map(lambda s: info[s]["stl_seasonal_strength"])
            sub["survivor"] = sub.G_equal >= MATERIAL
            for r in sub.itertuples():
                rows.append(dict(forecaster=fc, method=method, series=r.series, G_equal=r.G_equal, survivor=bool(r.survivor), freq=r.freq,
                                 obs_per_year=r.obs_per_year, n=r.n, seasonal_strength=r.seasonal_strength))
            for feat in ("n", "obs_per_year", "seasonal_strength"):
                ok = sub[["G_equal", feat]].dropna()
                rho = stats.spearmanr(ok.G_equal, ok[feat]) if len(ok) >= 4 and ok[feat].nunique() > 1 else None
                corr.append(dict(forecaster=fc, method=method, feature=feat, k=len(ok), n_survivors=int(sub.survivor.sum()),
                                 spearman_rho=float(rho[0]) if rho else float("nan")))
    return pd.DataFrame(rows), pd.DataFrame(corr)


def seed_table(sl):
    """ResCP seed sensitivity: D against ACI-equal for the main seed and the four more, per forecaster x regime (mean over main series)."""
    main = sl[(sl.set == "main")]
    rows = []
    eq = main[(main.method == "aci_equal") & (main.variant == "main")][["series", "forecaster", "regime", "nis"]].rename(columns={"nis": "nis_eq"})
    r = main[main.method == "rescp"].merge(eq, on=["series", "forecaster", "regime"])
    r["D"] = 100 * (r.nis - r.nis_eq) / r.nis_eq
    for (fc, rg, var), g in r.groupby(["forecaster", "regime", "variant"]):
        if rg == "joint":
            continue
        rows.append(dict(forecaster=fc, regime=rg, variant=var, k=len(g), mean_D=float(g.D.mean()), min_D=float(g.D.min()), max_D=float(g.D.max())))
    return pd.DataFrame(rows)


def analyse(df, info, outdir, write=True):
    """All tables from the evaluation table. Returns dict of frames."""
    sl = series_level(df)
    sd = add_D(sl)
    p1 = p1_table(sd)
    p3 = p3_table(sd)
    vt = verdict_table(p1, p3)
    p2, p2c = p2_tables(sd, info)
    seeds = seed_table(sl)
    res = dict(series_D=sd, P1=p1, P2_survivors=p2, P2_correlations=p2c, P3=p3, verdicts=vt, seed_sensitivity=seeds)
    if write:
        outdir = Path(outdir)
        sd.to_csv(outdir / "eval_series_D.csv", index=False)
        p1.to_csv(outdir / "eval_P1.csv", index=False)
        p2.to_csv(outdir / "eval_P2_survivors.csv", index=False)
        p2c.to_csv(outdir / "eval_P2_correlations.csv", index=False)
        p3.to_csv(outdir / "eval_P3.csv", index=False)
        vt.to_csv(outdir / "eval_verdicts.csv", index=False)
        seeds.to_csv(outdir / "eval_seed_sensitivity.csv", index=False)
        (outdir / "eval_verdicts.json").write_text(vt.to_json(orient="records", indent=1))
    return res


def stage_eval(smoke=False):
    t0 = time.time()
    if smoke:
        scratch = STUDY / "smoke_scratch"
        scratch.mkdir(exist_ok=True)
        view_mode, origins, outdir = "dev", DEV_ORIGINS, scratch
    else:
        verify_frozen()
        view_mode, origins, outdir = "eval", EVAL_ORIGINS, STUDY
    fr, lookup = load_lookup()
    entries = [e for e in series_table() if e["name"] in fr["series"]]
    df = run_eval(view_mode, origins, lookup, entries)
    df.to_csv(outdir / "eval_results.csv", index=False)
    res = analyse(df, fr["series"], outdir)
    if smoke:
        shutil.rmtree(outdir)
        print(f"smoke done: {len(df)} rows on development origins, analysis ran, scratch folder deleted ({time.time() - t0:.0f} s); nothing printed")
        return
    vt = res["verdicts"]
    print(f"eval stage done: {len(df)} rows, {time.time() - t0:.0f} s. Tables written to {outdir}.")
    print(vt[(vt.group == "main") & (vt.forecaster == "arima") & (vt.comparator == "aci_equal")][["method", "label_default", "label_tuned", "verdict", "with_coverage_cost"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "eval"), required=True)
    ap.add_argument("--smoke", action="store_true", help="eval code path on development origins only; nothing printed, scratch deleted")
    a = ap.parse_args()
    if a.stage == "dev":
        stage_dev()
    else:
        stage_eval(smoke=a.smoke)
