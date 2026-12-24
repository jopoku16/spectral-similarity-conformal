"""Tests 3a and 3b: forecast accuracy and residual description. Frozen rules F8.

    python scripts/run_test3a.py            # writes outputs/test3a_*.csv, outputs/arima_preds/, outputs/test3a_verdict.json
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import engine as E
import forecasters as F
import test2_lib as T
from series_source import load_series, series_specs
from benchmark_rolling_origin_v2 import FRACTIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["RUN_DIR"])  # output folder of this run, set by the caller
RULES_HASH = (ROOT / "NEW_SERIES_RULES_FROZEN.sha256").read_text().split()[0]  # new-series rules (copy of the first-run script)
TEST_RULES_HASH = (ROOT.parent / "TEST_RULES.sha256").read_text().split()[0]
OUTDIR = OUT


def resid_stats(values, pred, train_end, test_start, test_end):
    e = (values - pred)[train_end:test_end]
    n = len(e)
    m = int(min(10, max(1, n // 5)))
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(e, lags=[m]).iloc[0]
        lba = acorr_ljungbox(np.abs(e), lags=[m]).iloc[0]
        try:
            arch = het_arch(e, nlags=int(min(5, max(1, n // 5))))
            arch_p = float(arch[1])
        except Exception:
            arch_p = np.nan
    acf1 = lambda x: float(np.corrcoef(x[:-1], x[1:])[0, 1])
    cal = np.abs((values - pred)[train_end:test_start])
    test = np.abs((values - pred)[test_start:test_end])
    return dict(acf1_resid=acf1(e), acf1_abs=acf1(np.abs(e)), lb_lag=m, lb_p_resid=float(lb["lb_pvalue"]), lb_p_abs=float(lba["lb_pvalue"]),
                arch_p=arch_p, abs_ratio_test_over_cal=float(test.mean() / cal.mean()))


def task(args):
    si, origin, frac = args
    spec = series_specs()[si]
    values = load_series(spec)
    n = len(values)
    tr, ts, te, cl = T.origin_geometry(n, frac)
    rows, res3b = [], []
    preds = {}
    preds["regression"] = F.regression(values, spec.period, tr)
    preds["regression_nofourier"] = F.regression_nofourier(values, spec.period, tr)
    preds["naive"] = F.naive(values, spec.period, tr)
    preds["seasonal_naive"] = F.seasonal_naive(values, spec.period, tr)
    arp, arinfo = F.ar_p(values, spec.period, tr)
    preds["ar_p"] = arp
    t0 = time.time()
    ar_pred, ainfo = F.arima(values, spec.period, tr, te)
    ainfo["seconds"] = time.time() - t0
    if ar_pred is not None:
        full = np.full(n, np.nan)
        full[tr:te] = ar_pred
        preds["arima"] = full
        (OUTDIR / "arima_preds").mkdir(parents=True, exist_ok=True)
        np.save(OUTDIR / "arima_preds" / f"arima_{si}_{origin}.npy", ar_pred)
    folder = OUTDIR / "pertime" / "test3a_forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{spec.name.replace(' ', '_').replace('.', '')}_origin{origin}.npz", train_end=tr, test_start=ts, test_end=te, values=values[tr:te].astype(np.float64),
             **{k: np.asarray(v)[tr:te].astype(np.float64) for k, v in preds.items()})
    for name, p in preds.items():
        e = (values - p)[ts:te]
        rows.append(dict(dataset=spec.name, origin=origin, model=name, rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), n_test=te - ts))
    for name in ("regression", "arima"):
        if name in preds:
            res3b.append(dict(dataset=spec.name, origin=origin, forecaster=name, **resid_stats(values, preds[name], tr, ts, te)))
    return rows, res3b, dict(dataset=spec.name, origin=origin, ar_p=arinfo["p"], **{k: v for k, v in ainfo.items()})


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(si, o, fr) for si in range(len(series_specs())) for o, fr in enumerate(FRACTIONS, start=1)]
    with mp.Pool(8) as pool:
        out = pool.map(task, tasks, chunksize=1)
    rows = [r for o in out for r in o[0]]
    r3b = [r for o in out for r in o[1]]
    info = [o[2] for o in out]
    acc = pd.DataFrame(rows)
    acc.to_csv(OUTDIR / "test3a_origin_accuracy.csv", index=False)
    pd.DataFrame(r3b).to_csv(OUTDIR / "test3b_residual_description.csv", index=False)
    pd.DataFrame(info).to_csv(OUTDIR / "test3a_model_selection_and_failures.csv", index=False)
    series = acc.groupby(["dataset", "model"])[["rmse", "mae"]].mean().reset_index()
    series.to_csv(OUTDIR / "test3a_series_accuracy.csv", index=False)
    wide = series.pivot(index="dataset", columns="model", values="rmse")
    ratio = (wide["regression"] / wide["arima"]).rename("regression_over_arima_rmse")
    n_above = int((ratio > 1.10).sum())
    n_arima = int(wide["arima"].notna().sum())
    failed_origins = [f"{i['dataset']} origin {i['origin']}" for i in info if i.get("order") is None]
    verdict = dict(rule="ARIMA becomes the main real-data analysis if the regression RMSE is more than 10% above ARIMA's on five or more of nine series (mean over origins)",
                   ratios={k: float(v) for k, v in ratio.items()}, series_above_1_10=n_above, series_with_arima=n_arima,
                   threshold=math.ceil(5 * n_arima / 9), main_forecaster="ARIMA" if n_above >= math.ceil(5 * n_arima / 9) else "regression", arima_origins_failed=failed_origins,
                   rules_sha256=RULES_HASH, test_rules_sha256=TEST_RULES_HASH, written=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=time.time() - t0)
    (OUTDIR / "test3a_verdict.json").write_text(json.dumps(verdict, indent=1))
    import platform, scipy, statsmodels
    (OUTDIR / "test3a_meta.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                                                           statsmodels=statsmodels.__version__, rules_sha256=RULES_HASH, test_rules_sha256=TEST_RULES_HASH, series_set=os.environ.get("SERIES_SET", "new"), command=" ".join(sys.argv), written=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    print(wide.round(4).to_string())
    print(ratio.round(3).to_string())
    print(json.dumps(verdict, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
