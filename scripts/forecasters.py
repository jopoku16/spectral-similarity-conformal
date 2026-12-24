"""Forecasters for Test 3 (frozen rules F8): regression, regression without Fourier terms, naive, seasonal naive,
AR(p) with trend and Fourier terms, ARIMA.  One-step forecasts with parameters fixed on the training block.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import engine as E  # noqa: F401  (sets paths to the vendored release)

ARIMA_MAXITER = 100


def design(values: np.ndarray, period: int, harmonics: int, lags: list[int]) -> np.ndarray:
    """A's rolling-study design (const, scaled time, harmonics, lags) with free harmonics and lags."""
    n = len(values)
    t = np.arange(n, dtype=float)
    cols = [np.ones(n), t / max(n - 1, 1)]
    for k in range(1, harmonics + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    for lag in lags:
        lagged = np.full(n, np.nan)
        lagged[lag:] = values[:-lag]
        cols.append(lagged)
    return np.column_stack(cols)


def fit_predict_design(values: np.ndarray, X: np.ndarray, fit_end: int) -> np.ndarray:
    """Least squares on rows t < fit_end with all columns finite; standardised as in A's fit_one_step_forecast."""
    valid = np.isfinite(X).all(axis=1) & (np.arange(len(values)) < fit_end)
    xtr = X[valid].copy()
    xall = X.copy()
    center = np.mean(xtr[:, 1:], axis=0)
    scale = np.std(xtr[:, 1:], axis=0)
    scale[scale < 1e-8] = 1.0
    xtr[:, 1:] = (xtr[:, 1:] - center) / scale
    xall[:, 1:] = (xall[:, 1:] - center) / scale
    beta, *_ = np.linalg.lstsq(xtr, values[valid], rcond=None)
    xall = np.where(np.isfinite(xall), xall, 0.0)
    return xall @ beta


def a_harmonics(period: int) -> int:
    return min(2, max(1, period // 2))


def a_lags(period: int) -> list[int]:
    return sorted({1, max(2, period)})


def regression(values, period, train_end):
    return fit_predict_design(values, design(values, period, a_harmonics(period), a_lags(period)), train_end)


def regression_nofourier(values, period, train_end):
    return fit_predict_design(values, design(values, period, 0, a_lags(period)), train_end)


def naive(values, period, train_end):
    p = np.full(len(values), np.nan)
    p[1:] = values[:-1]
    return p


def seasonal_naive(values, period, train_end):
    p = np.full(len(values), np.nan)
    p[period:] = values[:-period]
    return p


def ar_p(values, period, train_end):
    """AR(p) with A's trend and Fourier terms; p by one-step RMSE on the last 20% of the training block."""
    ts = int(0.8 * train_end)
    pmax = int(min(10, train_end // 5))
    best, best_rmse = None, np.inf
    for p in range(1, pmax + 1):
        X = design(values, period, a_harmonics(period), list(range(1, p + 1)))
        if (np.isfinite(X[:ts]).all(axis=1)).sum() < X.shape[1] + 3:
            continue
        pred = fit_predict_design(values, X, ts)
        rmse = float(np.sqrt(np.mean((values[ts:train_end] - pred[ts:train_end]) ** 2)))
        if np.isfinite(rmse) and rmse < best_rmse:
            best, best_rmse = p, rmse
    if best is None:
        best = 1
    X = design(values, period, a_harmonics(period), list(range(1, best + 1)))
    return fit_predict_design(values, X, train_end), dict(p=best)


# ---------------------------------------------------------------------------
# ARIMA
# ---------------------------------------------------------------------------
def fourier_exog(n: int, period: float) -> np.ndarray:
    t = np.arange(n, dtype=float)
    return np.column_stack([f(2 * np.pi * k * t / period) for k in (1, 2) for f in (np.sin, np.cos)])


def arima_grid(period: int):
    seas = [(0, 0, 0)]
    if period in (4, 7, 12):
        seas = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
    out = []
    for d in (0, 1):
        for p in (0, 1, 2):
            for q in (0, 1, 2):
                for s in seas:
                    out.append(((p, d, q), s))
    return out


def _one_step(res, y_new, exog_new, start, end):
    app = res.append(y_new, exog=exog_new, refit=False)
    return np.asarray(app.predict(start=start, end=end - 1))


def fit_one(y_tr, exog_tr, order, seas, period):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    sorder = (seas[0], seas[1], seas[2], period if seas != (0, 0, 0) else 0)
    trend = "c" if (order[1] + seas[1]) == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(y_tr, exog=exog_tr, order=order, seasonal_order=sorder, trend=trend)
        res = mod.fit(disp=False, maxiter=ARIMA_MAXITER)
    if not bool(res.mle_retvals.get("converged", False)) or not np.isfinite(res.llf):
        raise RuntimeError("did not converge")
    return res


def arima(values: np.ndarray, period: int, train_end: int, test_end: int):
    """Returns (pred for indices train_end..test_end-1, info dict)."""
    n = len(values)
    exog = fourier_exog(n, period) if period in (52, 365) else None
    ts = int(0.8 * train_end)
    scores = []
    failures = []
    for order, seas in arima_grid(period):
        try:
            res = fit_one(values[:ts], None if exog is None else exog[:ts], order, seas, period)
            pred = _one_step(res, values[ts:train_end], None if exog is None else exog[ts:train_end], ts, train_end)
            rmse = float(np.sqrt(np.mean((values[ts:train_end] - pred) ** 2)))
            if not np.isfinite(rmse):
                raise RuntimeError("non-finite forecast")
            scores.append((rmse, order, seas))
        except Exception as e:  # recorded, counts as not selected
            failures.append(f"{order}x{seas}: {type(e).__name__}: {str(e)[:60]}")
    # refit the best on the whole training block; if that fails, take the next best
    scores.sort(key=lambda x: x[0])
    for rmse, order, seas in scores:
        try:
            res = fit_one(values[:train_end], None if exog is None else exog[:train_end], order, seas, period)
            pred = _one_step(res, values[train_end:test_end], None if exog is None else exog[train_end:test_end], train_end, test_end)
            return pred, dict(order=str(order), seasonal=str(seas), selection_rmse=rmse, n_fits_ok=len(scores), n_fits_failed=len(failures), failures=failures[:10])
        except Exception as e:
            failures.append(f"refit {order}x{seas}: {type(e).__name__}")
    return None, dict(order=None, n_fits_ok=len(scores), n_fits_failed=len(failures), failures=failures[:10])
