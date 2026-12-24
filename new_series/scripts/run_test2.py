"""Test 2 (regression forecaster) and Test 3c (other forecasters): compute per-origin results. Frozen rules F4, F7.

    python scripts/run_test2.py guard                 # guard against A's saved rolling-origin files (rank tolerance 0)
    python scripts/run_test2.py main                  # regression residuals -> outputs/test2_origin_results_regression.csv
    python scripts/run_test2.py arima                 # ARIMA residuals (needs outputs/arima_preds/*.npy from run_test3a.py)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import engine as E
import test2_lib as T
from series_source import load_series, series_specs
from benchmark_rolling_origin_v2 import FRACTIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["RUN_DIR"])  # output folder of this run, set by the caller
RULES_HASH = (ROOT / "NEW_SERIES_RULES_FROZEN.sha256").read_text().split()[0]  # new-series rules (copy of the first-run script)
TEST_RULES_HASH = (ROOT.parent / "TEST_RULES.sha256").read_text().split()[0]
RES = ROOT.parent / "vendor_A" / "results"


def tasks(predmode):
    out = []
    for si, spec in enumerate(series_specs()):
        n = len(load_series(spec))
        for origin, frac in enumerate(FRACTIONS, start=1):
            pf = None
            if predmode:
                tr, ts, te, cl = T.origin_geometry(n, frac)
                pf = str(OUT / "arima_preds" / f"{predmode}_{si}_{origin}.npy")
                if not Path(pf).exists():
                    print(f"  skipped (no ARIMA forecast): {spec.name} origin {origin}", flush=True)
                    continue
            out.append((si, origin, frac, pf))
    return out


def run_all(predmode=None):
    t0 = time.time()
    with mp.Pool(8) as pool:
        parts = pool.map(T.task, tasks(predmode), chunksize=1)
    rows = [r for p in parts for r in p[0]]
    run_all.stores = [(p[2], p[1]) for p in parts]
    return pd.DataFrame(rows), time.time() - t0


def versions():
    import platform, scipy, statsmodels
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, statsmodels=statsmodels.__version__,
                rules_sha256=RULES_HASH, test_rules_sha256=TEST_RULES_HASH, series_set=os.environ.get("SERIES_SET", "new"), command=" ".join(sys.argv), written=time.strftime("%Y-%m-%d %H:%M:%S"))


def save_pertime(outdir, tag):
    folder = outdir / "pertime" / f"test2_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    for (name, origin), store in run_all.stores:
        np.savez(folder / f"{name.replace(' ', '_').replace('.', '')}_origin{origin}.npz", **store)


GUARD = [
    ("rolling_origin_v2_raw.csv", "Projected ACI", "aci", 0.005), ("rolling_origin_v2_raw.csv", "Scaled ACI", "scaled", 0.005),
    ("rolling_origin_v2_raw.csv", "AgACI-EWA", "agaci5", None), ("rolling_origin_v2_raw.csv", "Conformal PID", "pid", 0.1),
    ("rolling_origin_v2_raw.csv", "Projected Spectral ACI", "spec_plain", 0.005), ("rolling_origin_v2_raw.csv", "Split", "split", None),
    ("rolling_v2_phase_raw.csv", "Projected Spectral ACI (rank corrected)", "spec_rc", 0.005), ("rolling_v2_phase_raw.csv", "Phase ACI", "phase_plain", 0.005),
    ("rolling_v2_phase_raw.csv", "Phase ACI (rank corrected)", "phase_rc", 0.005), ("rolling_v2_phase_raw.csv", "Recency ACI", "rec_plain", 0.005),
    ("rolling_v2_phase_raw.csv", "Recency ACI (rank corrected)", "rec_rc", 0.005),
    ("rolling_origin_v2_raw_gamma0.02.csv", "Projected ACI", "aci", 0.02), ("rolling_origin_v2_raw_gamma0.02.csv", "Projected Spectral ACI", "spec_plain", 0.02),
    ("rolling_origin_v2_raw_gamma0.02.csv", "Scaled ACI", "scaled", 0.02),
]


def guard():
    E.set_rank_tol(0.0)
    df, secs = run_all(None)
    lines = [f"Test 2 guard against A's saved rolling-origin files; rank tolerance 0; tolerance 1e-6; rules sha256 {RULES_HASH}; {secs:.0f} s"]
    ok = True
    for f, saved_name, mine, step in GUARD:
        saved = pd.read_csv(RES / f)
        saved = saved[saved.method == saved_name][["dataset", "origin", "coverage", "average_width", "normalized_interval_score"]]
        sub = df[(df.method == mine) & (df.kind == "step")]
        if step is not None:
            sub = sub[np.isclose(sub.step, step)]
        mg = saved.merge(sub, on=["dataset", "origin"], suffixes=("_old", "_new"))
        dc = (mg.coverage_old - mg.coverage_new).abs().max()
        dw = ((mg.average_width_old - mg.average_width_new).abs() / mg.average_width_old.abs().clip(lower=1e-12)).max()
        dn = ((mg.normalized_interval_score_old - mg.normalized_interval_score_new).abs() / mg.normalized_interval_score_old.abs().clip(lower=1e-12)).max()
        good = len(mg) == 36 and dc <= 1e-6 and dw <= 1e-6 and dn <= 1e-6
        ok &= good
        lines.append(f"{f:40s} {saved_name:42s} -> {mine:11s} step {step}: n={len(mg)}  max|dcov| {dc:.2e}  max rel dwidth {dw:.2e}  max rel dNIS {dn:.2e}  {'ok' if good else 'FAIL'}")
    lines.append(f"GUARD {'PASSED' if ok else 'FAILED'}")
    text = "\n".join(lines)
    print(text)
    (OUT / "guard_test2.txt").write_text(text + "\n")
    df.to_csv(OUT / "guard_test2_origin_results_tol0.csv", index=False)
    E.set_rank_tol(1e-9)
    return ok


def main():
    mode = sys.argv[1]
    E.set_rank_tol(1e-9)
    if mode == "guard":
        sys.exit(0 if guard() else 1)
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    outdir.mkdir(parents=True, exist_ok=True)
    if mode == "main":
        df, secs = run_all(None)
        df.to_csv(outdir / "test2_origin_results_regression.csv", index=False)
        (outdir / "test2_origin_results_regression.meta.json").write_text(json.dumps(versions(), indent=1))
        save_pertime(outdir, "regression")
        print(f"main done in {secs:.0f} s, {len(df)} rows")
    elif mode == "arima":
        df, secs = run_all("arima")
        df.to_csv(outdir / "test2_origin_results_arima.csv", index=False)
        (outdir / "test2_origin_results_arima.meta.json").write_text(json.dumps(versions(), indent=1))
        save_pertime(outdir, "arima")
        print(f"arima done in {secs:.0f} s, {len(df)} rows")


if __name__ == "__main__":
    mp.freeze_support()
    main()
