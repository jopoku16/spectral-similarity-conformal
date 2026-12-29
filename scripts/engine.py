"""Core engine: vectorised-over-steps implementations of the interval methods.

Frozen rules: the rule file of the first analysis (its hash is read from a small file that is not shipped).  New code written after the freeze.

Everything here is a re-implementation.  The pool of past scores and the kernel
weights do not depend on the step, so every function evaluates all steps from one pass
over the test times.  Conventions follow A's release v2.0.0 (see rule F5):

* ACI and scaled ACI and AgACI use the order statistic of rank min(ceil((n+1)(1-a)), n).
* Kernel methods: 'plain' = weighted quantile at level 1-a, 'rc' = finite-sample rank
  (target (1-a)(1+1/S) - 1e-12, S the unnormalised kernel mass; a target above one
  returns the largest residual).
* The level a is updated a <- clip(a + gamma (0.10 - miss), 0.005, 0.50).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor_A"
sys.path.insert(0, str(VENDOR / "src"))

ALPHA = 0.10
LO, HI = 0.005, 0.50
STEP_GRID = np.array([0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
BASE_STEPS = STEP_GRID[:10]
PID_STEPS = np.array([0.025, 0.05, 0.1, 0.2, 0.4])
AGACI5 = np.array([0.001, 0.005, 0.01, 0.02, 0.05])
EWA_ETA = 0.08


# --------------------------------------------------------------------------
# sorted pool helper
# --------------------------------------------------------------------------
class SortedPool:
    """Sorted values with their original positions (insertion keeps both)."""

    def __init__(self, values: np.ndarray):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="stable")
        self.vals = values[order]
        self.idx = order.astype(np.int64)

    def insert(self, value: float, position: int) -> None:
        pos = int(np.searchsorted(self.vals, value, side="right"))
        self.vals = np.insert(self.vals, pos, value)
        self.idx = np.insert(self.idx, pos, position)

    def __len__(self) -> int:
        return len(self.vals)


RANK_TOL = 1e-9  # main analysis: a float tie such as 973.0000000000001 counts as 973.  The guards set 0.0 (released behaviour).


def set_rank_tol(tol: float) -> None:
    global RANK_TOL
    RANK_TOL = float(tol)


def _rank_index(n: int, a: np.ndarray) -> np.ndarray:
    """0-based index of the order statistic of rank min(ceil((n+1)(1-a) - RANK_TOL), n)."""
    level = 1.0 - a
    rank = np.minimum(np.ceil((n + 1) * level - RANK_TOL), n).astype(np.int64)
    return rank - 1


# --------------------------------------------------------------------------
# equal-weight ACI
# --------------------------------------------------------------------------
def aci_paths(init_scores, test_scores, steps, alpha0=ALPHA):
    """Projected ACI for all steps. Returns radii [S,T] and level before each prediction [S,T]."""
    steps = np.asarray(steps, dtype=float)
    S, T = len(steps), len(test_scores)
    pool = SortedPool(init_scores)
    a = np.full(S, alpha0)
    radii = np.empty((S, T))
    alev = np.empty((S, T))
    for j in range(T):
        alev[:, j] = a
        r = pool.vals[_rank_index(len(pool), a)]
        radii[:, j] = r
        miss = (test_scores[j] > r).astype(float)
        a = np.clip(a + steps * (ALPHA - miss), LO, HI)
        pool.insert(float(test_scores[j]), len(pool))
    return radii, alev


# --------------------------------------------------------------------------
# scaled ACI (equal weights, scores divided by a causal local scale)
# --------------------------------------------------------------------------
def _local_scale_array(block: np.ndarray, window: int = 20, minimum: int = 5) -> np.ndarray:
    out = np.empty(len(block))
    for i in range(len(block)):
        if i >= minimum:
            v = float(np.mean(block[max(0, i - window): i]))
        else:
            v = float(np.mean(block[:minimum]))
        out[i] = max(v, 1e-8)
    return out


def scaled_paths(init_scores, test_scores, steps, alpha0=ALPHA):
    steps = np.asarray(steps, dtype=float)
    S, T = len(steps), len(test_scores)
    init_scores = np.asarray(init_scores, dtype=float)
    test_scores = np.asarray(test_scores, dtype=float)
    block = np.concatenate([init_scores, test_scores])
    n0 = len(init_scores)
    scale = _local_scale_array(block)
    pool = SortedPool(init_scores / scale[:n0])
    a = np.full(S, alpha0)
    radii = np.empty((S, T))
    alev = np.empty((S, T))
    for j in range(T):
        alev[:, j] = a
        r = pool.vals[_rank_index(len(pool), a)] * scale[n0 + j]
        radii[:, j] = r
        miss = (test_scores[j] > r).astype(float)
        a = np.clip(a + steps * (ALPHA - miss), LO, HI)
        pool.insert(float(test_scores[j]) / scale[n0 + j], len(pool))
    return radii, alev


# --------------------------------------------------------------------------
# oracle regime ACI
# --------------------------------------------------------------------------
_CDF_CACHE: dict[int, np.ndarray] = {}


def _equal_cdf(n: int) -> np.ndarray:
    c = _CDF_CACHE.get(n)
    if c is None:
        c = np.cumsum(np.full(n, 1.0 / n))
        _CDF_CACHE[n] = c
    return c


def oracle_paths(init_scores, init_regimes, test_scores, test_regimes, steps, rank="rc", alpha0=ALPHA):
    steps = np.asarray(steps, dtype=float)
    S, T = len(steps), len(test_scores)
    init_scores = np.asarray(init_scores, dtype=float)
    init_regimes = np.asarray(init_regimes)
    allp = SortedPool(init_scores)
    reg = {int(g): SortedPool(init_scores[init_regimes == g]) for g in np.unique(np.concatenate([init_regimes, test_regimes]))}
    a = np.full(S, alpha0)
    radii = np.empty((S, T))
    alev = np.empty((S, T))
    for j in range(T):
        alev[:, j] = a
        g = int(test_regimes[j])
        p = reg[g] if len(reg[g]) >= 5 else allp
        n = len(p)
        if rank == "rc":
            r = p.vals[_rank_index(n, a)]
        else:  # plain, as in the release: equal weights, searchsorted on the cumulative sum
            cdf = _equal_cdf(n)
            idx = np.minimum(np.searchsorted(cdf, 1.0 - a, side="left"), n - 1)
            r = p.vals[idx]
        radii[:, j] = r
        miss = (test_scores[j] > r).astype(float)
        a = np.clip(a + steps * (ALPHA - miss), LO, HI)
        s = float(test_scores[j])
        allp.insert(s, len(allp))
        reg[g].insert(s, len(reg[g]))
    return radii, alev


# --------------------------------------------------------------------------
# kernel-weighted ACI (spectral, recency, phase)
# --------------------------------------------------------------------------
def kernel_paths(init_scores, init_feats, test_scores, test_feats, bandwidth, steps, alpha0=ALPHA, ranks=("plain", "rc")):
    """Projected kernel-weighted ACI for all steps, both rank conventions from one pass.

    Returns dict rank -> dict(radii [S,T], alev [S,T], above_one [S,T] bool (rc only)),
    and 'mass' [T] the unnormalised kernel mass.
    """
    steps = np.asarray(steps, dtype=float)
    S, T = len(steps), len(test_scores)
    init_scores = np.asarray(init_scores, dtype=float)
    init_feats = np.asarray(init_feats, dtype=float)
    test_feats = np.asarray(test_feats, dtype=float)
    if init_feats.ndim == 1:
        init_feats = init_feats[:, None]
        test_feats = test_feats[:, None]
    n0 = len(init_scores)
    F = np.vstack([init_feats, test_feats])
    pool = SortedPool(init_scores)
    st = {rk: dict(a=np.full(S, alpha0), radii=np.empty((S, T)), alev=np.empty((S, T)), above=np.zeros((S, T), dtype=bool)) for rk in ranks}
    mass = np.empty(T)
    two_bw2 = 2.0 * bandwidth ** 2
    for j in range(T):
        end = n0 + j
        if np.isfinite(bandwidth):
            distance = np.linalg.norm(F[:end] - F[end][None, :], axis=1)
            raw = np.exp(-(distance ** 2) / two_bw2)
        else:
            raw = np.ones(end)
        total = float(raw.sum())
        if total <= 0:
            raw = np.ones(end)
            total = float(raw.sum())
        mass[j] = total
        cdf = np.cumsum((raw / total)[pool.idx])
        n = len(pool)
        for rk in ranks:
            d = st[rk]
            a = d["a"]
            d["alev"][:, j] = a
            if rk == "plain":
                idx = np.minimum(np.searchsorted(cdf, 1.0 - a, side="left"), n - 1)
            else:
                target = (1.0 - a) * (1.0 + 1.0 / total)
                d["above"][:, j] = target > 1.0
                idx = np.minimum(np.searchsorted(cdf, target - 1e-12, side="left"), n - 1)
            r = pool.vals[idx]
            d["radii"][:, j] = r
            miss = (test_scores[j] > r).astype(float)
            d["a"] = np.clip(a + steps * (ALPHA - miss), LO, HI)
        pool.insert(float(test_scores[j]), n0 + j)
    out = {rk: dict(radii=st[rk]["radii"], alev=st[rk]["alev"], above=st[rk]["above"]) for rk in ranks}
    out["mass"] = mass
    return out


# --------------------------------------------------------------------------
# AgACI-EWA (as in the release, with any set of experts)
# --------------------------------------------------------------------------
def _pinball(error: float, pred: np.ndarray, tau: float) -> np.ndarray:
    e = error - pred
    return np.where(e >= 0.0, tau * e, (tau - 1.0) * e)


def agaci_paths(init_scores, test_scores, test_errors, gammas, eta=EWA_ETA):
    """Returns (lower [T], upper [T]) exactly as the release's agaci_ewa_bounds."""
    gammas = np.asarray(gammas, dtype=float)
    k = len(gammas)
    pool = SortedPool(init_scores)
    ea = np.full(k, ALPHA)
    lw = np.full(k, 1.0 / k)
    uw = lw.copy()
    T = len(test_scores)
    lowers = np.empty(T)
    uppers = np.empty(T)
    for j in range(T):
        n = len(pool)
        lev = np.clip(ea, LO, HI)
        rad = pool.vals[_rank_index(n, lev)]
        el, eu = -rad, rad
        lowers[j] = float(np.sum(lw * el))
        uppers[j] = float(np.sum(uw * eu))
        if n % 2 == 1:
            med = float(pool.vals[n // 2])
        else:
            med = float(np.mean([pool.vals[n // 2 - 1], pool.vals[n // 2]]))
        scale = max(med, 1e-8)
        err = float(test_errors[j])
        ll = _pinball(err, el, ALPHA / 2.0) / scale
        ul = _pinball(err, eu, 1.0 - ALPHA / 2.0) / scale
        lw = lw * np.exp(-eta * np.clip(ll, 0.0, 50.0))
        uw = uw * np.exp(-eta * np.clip(ul, 0.0, 50.0))
        lw = lw / lw.sum()
        uw = uw / uw.sum()
        miss = (test_scores[j] > rad).astype(float)
        ea = np.clip(ea + gammas * (ALPHA - miss), LO, HI)
        pool.insert(float(test_scores[j]), n + j)
    return lowers, uppers


# --------------------------------------------------------------------------
# interval score etc.
# --------------------------------------------------------------------------
def interval_score_sym(abs_err: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Interval score of [-r, r] for |error| = abs_err (broadcasts over steps)."""
    return 2.0 * r + (2.0 / ALPHA) * np.maximum(abs_err - r, 0.0)


def interval_score_asym(err: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    width = upper - lower
    below = np.maximum(lower - err, 0.0)
    above = np.maximum(err - upper, 0.0)
    return width + (2.0 / ALPHA) * (below + above)


def sign_flip_p(series_means: np.ndarray) -> float:
    k = len(series_means)
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * k)).reshape(k, -1).T
    flipped = (signs * series_means[None, :]).mean(axis=1)
    return float(np.mean(np.abs(flipped) >= abs(series_means.mean()) - 1e-12))
