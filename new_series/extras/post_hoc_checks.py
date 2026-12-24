"""POST HOC checks, written after the run, outside scripts\\ and not part of the frozen rules. Descriptions only; no label changes.
  1. Independent recomputation of R1, R2, R3 (all 12 series, both tie readings, both forecasters) with separate code.
  2. The same rules with ABS_RETAIL_TURNOVER_M left out (11 series), because its column label was read, not matched exactly (frozen rules B1).
  3. Mean of the regression R1 score difference with and without that series.
  4. Test 3b counts of the stored run.
Run: python extras/post_hoc_checks.py   (from new_series; reads run\\ only)"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[1] / "run"
def exact_p(v):
    n = len(v); s = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    return float(np.mean(np.abs((s * v).mean(axis=1)) >= abs(v.mean()) - 1e-12))
def table(tag, kind, drop=()):
    d = pd.read_csv(RUN / f"test2_origin_results_{tag}.csv"); d = d[(d.kind == kind) & ~d.dataset.isin(drop)].copy()
    d["ce"] = (d.coverage - 0.9).abs()
    g = lambda m: d[d.method == m].set_index(["dataset", "origin"])[["ce", "normalized_interval_score"]]
    out = {}
    for R, (a, b) in {"R1": ("rec_rc", "aci"), "R3": ("spec_rc", "aci"), "R2": ("rec_rc", "spec_rc")}.items():
        x = (g(a) - g(b)).groupby(level=0).mean(); c, s = x.ce.to_numpy(), x.normalized_interval_score.to_numpy()
        pc = exact_p(c); meet = (c.mean() < 0 and pc <= 0.025, s.mean() <= 0)
        holds = all(meet) if R == "R1" else (not all(meet)) if R == "R3" else (c.mean() <= 0 and s.mean() <= 0)
        out[R] = dict(M=len(c), d_cov=c.mean(), p_cov=pc, d_nis=s.mean(), holds=bool(holds))
    return out
for drop in ((), ("ABS_RETAIL_TURNOVER_M",)):
    print("== series dropped:", drop or "none")
    for tag in ("arima", "regression"):
        for kind in ("sel_small", "sel_large"):
            t = table(tag, kind, drop)
            print(f"  {tag:10s} {kind:9s} " + "; ".join(f"{R} holds={v['holds']} (M={v['M']}, cov {v['d_cov']:+.4f} p {v['p_cov']:.4f}, score {v['d_nis']:+.3f})" for R, v in t.items()))
x = pd.read_csv(RUN / "per_series_differences.csv")
x = x[(x.forecaster == "regression") & (x.reading == "smaller-step tie-break") & (x.comparison == "R1 recency-ACI") & (x.subset == "all origins")].set_index("series")
print("regression R1 score difference: mean of 12 = %.4f; without ABS_RETAIL_TURNOVER_M (11) = %.4f; coverage: lower in %d, higher in %d, within 1e-9 of zero in %d series" % (
    x.d_nis.mean(), x.drop("ABS_RETAIL_TURNOVER_M").d_nis.mean(), (x.d_cov < -1e-9).sum(), (x.d_cov > 1e-9).sum(), (x.d_cov.abs() <= 1e-9).sum()))
b = pd.read_csv(RUN / "test3b_residual_description.csv")
for fc in ("regression", "arima"):
    m = b[b.forecaster == fc].groupby("dataset").agg(lb=("lb_p_resid", "median"), lba=("lb_p_abs", "median"), arch=("arch_p", "median"))
    print(f"3b {fc}: median-over-origins p below 0.05 in {(m.lb < .05).sum()} (Ljung-Box, signed), {(m.lba < .05).sum()} (Ljung-Box, absolute), {(m.arch < .05).sum()} (ARCH) of {len(m)} series")
