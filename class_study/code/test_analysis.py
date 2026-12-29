"""Tests of the evaluation analysis code (P1, P2, P3, verdict labels) on SYNTHETIC numbers only.
Nothing here uses real series or any evaluation result. Run: python code/test_analysis.py"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import study as K
import engine as E

print("SYNTHETIC TEST DATA ONLY (random numbers with planted effects); no real series, no evaluation result")
ok = True

# 1. sign-flip p against the engine's brute-force version, and a hand case
rng = np.random.default_rng(0)
x = rng.normal(size=12)
a, b = K.sign_flip_p(x), E.sign_flip_p(x)
print(f"sign-flip p, k=12: ours {a:.6f}, engine {b:.6f}")
ok &= abs(a - b) < 1e-12
ok &= abs(K.sign_flip_p(np.array([1.0, 1.0, 1.0])) - 0.25) < 1e-12      # only +++ and --- reach |mean| = 1: 2/8
# 2. t interval
m, lo, hi = K.t_interval(x)
from scipy import stats
q = stats.t.ppf(0.99375, 11)
ok &= abs(hi - (x.mean() + q * x.std(ddof=1) / np.sqrt(12))) < 1e-12
# 3. labels and verdicts
ok &= K.label_of(-5, -2) == "MATERIAL GAIN" and K.label_of(-0.5, 3) == "NO MATERIAL GAIN" and K.label_of(-3, 0.2) == "UNDECIDED"
V = K.verdict_from
ok &= V("MATERIAL GAIN", "NO MATERIAL GAIN") == "TUNING REMOVES THE GAIN"
ok &= V("MATERIAL GAIN", "MATERIAL GAIN") == "GAIN SURVIVES TUNING" and V("UNDECIDED", "MATERIAL GAIN") == "GAIN SURVIVES TUNING"
ok &= V("NO MATERIAL GAIN", "NO MATERIAL GAIN") == "NO GAIN TO REMOVE"
ok &= V("MATERIAL GAIN", "UNDECIDED") == "NOT DECIDED" and V("UNDECIDED", "NO MATERIAL GAIN") == "NOT DECIDED"

# 4. full pipeline on a synthetic evaluation table
names_main = [f"SYN_MAIN_{i:02d}" for i in range(18)]
names_short = ["SYN_SHORT_1", "SYN_SHORT_2", "SYN_SHORT_3"]
names_main[0:8] = list(K.KILLTEST_SERIES)                 # so that the unseen subset has 10 members
rows = []
rng = np.random.default_rng(7)
effect = {  # planted mean D (percent) by method and regime; 0 for aci_equal
    ("olcp", "default"): -8.0, ("olcp", "tuned"): 0.0, ("olcp", "joint"): 0.0,
    ("rescp", "default"): -5.0, ("rescp", "tuned"): -5.0, ("rescp", "joint"): -5.0,
    ("spectral", "default"): 0.0, ("spectral", "tuned"): 0.0, ("spectral", "joint"): 0.0,
    ("aci_recency", "default"): -2.0, ("aci_recency", "tuned"): -3.0, ("aci_recency", "joint"): -3.0,
}
for name in names_main + names_short:
    st = "main" if name in names_main else "short"
    for fc in K.FORECASTERS:
        for o in K.EVAL_ORIGINS:
            for rg in K.REGIMES:
                base = np.exp(rng.normal(2.0, 0.3))
                for method in K.METHODS:
                    eff = effect.get((method, rg), 0.0)
                    nis = base * (1 + eff / 100.0) * np.exp(rng.normal(0, 0.01))
                    cov = 0.9 + rng.normal(0, 0.01) + (0.03 if method == "olcp" else 0.0)
                    variants = ["main"] + ([f"seed{k}" for k in range(1, 5)] if (method == "rescp" and rg != "joint") else [])
                    for var in variants:
                        rows.append(dict(series=name, set=st, forecaster=fc, origin=o, method=method, regime=rg, variant=var, param_name="x", param=1.0,
                                         step=0.01, coverage=cov, width=1.0, interval_score=nis, nis=nis, cap_share=0.0, n_test=50, n_cal=100))
df = pd.DataFrame(rows)
info = {n: dict(n=500, obs_per_year=12, freq="monthly", stl_seasonal_strength=float(rng.uniform())) for n in names_main + names_short}
with tempfile.TemporaryDirectory() as td:
    res = K.analyse(df, info, td, write=True)
    files = sorted(p.name for p in Path(td).iterdir())
print("files written:", files)
ok &= {"eval_P1.csv", "eval_P2_survivors.csv", "eval_P3.csv", "eval_verdicts.csv", "eval_series_D.csv", "eval_seed_sensitivity.csv"} <= set(files)
vt = res["verdicts"]
sel = vt[(vt.group == "main") & (vt.forecaster == "arima") & (vt.comparator == "aci_equal")].set_index("method")
print(sel[["label_default", "label_tuned", "verdict", "with_coverage_cost"]].to_string())
ok &= sel.loc["olcp", "verdict"] == "TUNING REMOVES THE GAIN"      # planted -8 then 0
ok &= sel.loc["rescp", "verdict"] == "GAIN SURVIVES TUNING"        # planted -5 and -5
ok &= sel.loc["spectral", "verdict"] == "NO GAIN TO REMOVE"        # planted 0
ok &= "default" in sel.loc["olcp", "with_coverage_cost"]           # planted coverage +0.03 gives MACE diff > 0.01
ok &= sel.loc["rescp", "with_coverage_cost"] == ""
p1 = res["P1"]
ok &= set(p1.group) == {"main", "unseen", "all21"}
ok &= int(p1[(p1.group == "unseen")].k.max()) == 10 and int(p1[(p1.group == "main")].k.max()) == 18 and int(p1[(p1.group == "all21")].k.max()) == 21
p2 = res["P2_survivors"]
ok &= bool(p2[(p2.method == "rescp") & (p2.forecaster == "arima")].survivor.all())
print("synthetic checks:", "ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
