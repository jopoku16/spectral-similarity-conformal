"""R1 to R3 analysis for Test 2 (regression residuals) or Test 3c (ARIMA residuals). Frozen rules F7.

    python scripts/analyze_test2.py regression      # reads outputs/test2_origin_results_regression.csv
    python scripts/analyze_test2.py arima
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import engine as E

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["RUN_DIR"])  # output folder of this run, set by the caller
RULES_HASH = (ROOT / "NEW_SERIES_RULES_FROZEN.sha256").read_text().split()[0]  # new-series rules (copy of the first-run script)
TEST_RULES_HASH = (ROOT.parent / "TEST_RULES.sha256").read_text().split()[0]
SHORT = ["Nile flow", "U.S. real GDP", "Sunspots"]


def per_origin(df, method, kind, step=None):
    sub = df[(df.method == method) & (df.kind == kind)]
    if step is not None:
        sub = sub[np.isclose(sub.step, step)]
    sub = sub.assign(abs_cov_err=(sub.coverage - 0.9).abs())
    return sub.set_index(["dataset", "origin"])[["abs_cov_err", "normalized_interval_score", "cap_share", "average_width", "coverage"]]


def diff_stats(df, mx, my, kind, step_x=None, step_y=None, series=None, origin_filter=None):
    """mean over series of (X minus Y) in abs coverage error and normalized interval score, with sign-flip p."""
    X = per_origin(df, mx, kind, step_x)
    Y = per_origin(df, my, kind, step_y)
    keep = X.index.intersection(Y.index)
    if origin_filter is not None:
        keep = keep.intersection(origin_filter)
    if series is not None:
        keep = pd.MultiIndex.from_tuples([k for k in keep if k[0] in series])
    d = (X.loc[keep, ["abs_cov_err", "normalized_interval_score"]] - Y.loc[keep, ["abs_cov_err", "normalized_interval_score"]])
    bys = d.groupby(level=0).mean()
    out = dict(n_series=int(len(bys)), n_origins=int(len(keep)))
    for c, nm in (("abs_cov_err", "cov"), ("normalized_interval_score", "nis")):
        v = bys[c].to_numpy()
        out[f"d_{nm}"] = float(v.mean()) if len(v) else np.nan
        out[f"p_{nm}"] = E.sign_flip_p(v) if len(v) else np.nan
        out[f"worse_{nm}"] = int((v > 0).sum())
        out[f"better_{nm}"] = int((v < 0).sum())
    return out


def conds(s):
    r1_cov = (s["d_cov"] < 0) and (s["p_cov"] <= 0.025)
    r1_is = s["d_nis"] <= 0
    return r1_cov, r1_is, bool(r1_cov and r1_is)


def verdicts(df, kind, series=None, origin_filter_for=None):
    """R1, R2, R3 for one tie reading. origin_filter_for(method)-> index or None."""
    f = origin_filter_for or (lambda *m: None)
    out = {}
    s1 = diff_stats(df, "rec_rc", "aci", kind, series=series, origin_filter=f("rec_rc"))
    s3 = diff_stats(df, "spec_rc", "aci", kind, series=series, origin_filter=f("spec_rc"))
    s2 = diff_stats(df, "rec_rc", "spec_rc", kind, series=series, origin_filter=f("rec_rc", "spec_rc"))
    c1 = conds(s1)
    c3 = conds(s3)
    out["R1"] = dict(stats=s1, holds=bool(c1[2]), cov_condition=bool(c1[0]), is_condition=bool(c1[1]))
    out["R3"] = dict(stats=s3, holds=bool(not c3[2]), spectral_meets_both=bool(c3[2]), spectral_cov_only=bool(c3[0] and not c3[1]))
    out["R2"] = dict(stats=s2, holds=bool(s2["d_cov"] <= 0 and s2["d_nis"] <= 0), p_reported_cov=s2["p_cov"], p_reported_nis=s2["p_nis"])
    return out


def cap_filter(df, kind, methods):
    idx = None
    for m in methods:
        sub = df[(df.method == m) & (df.kind == kind)].set_index(["dataset", "origin"])
        ok = sub.index[sub.cap_share < 0.10]
        idx = ok if idx is None else idx.intersection(ok)
    return idx


def sign(x):
    return 0 if x == 0 or np.isnan(x) else (1 if x > 0 else -1)


def main():
    tag = sys.argv[1]
    df = pd.read_csv(OUT / f"test2_origin_results_{tag}.csv")
    long_series = sorted(set(df.dataset) - set(SHORT))
    res = dict(tag=tag, rules_sha256=RULES_HASH, long_series=long_series)
    lines = [f"Test 2 analysis, residuals of the {tag} forecaster; rules sha256 {RULES_HASH}", f"origins: {df.groupby('dataset').origin.nunique().to_dict()}"]
    final = {}
    for rd, kind in (("smaller-step tie-break", "sel_small"), ("larger-step tie-break", "sel_large")):
        nine = verdicts(df, kind)
        six = verdicts(df, kind, series=long_series)
        capf = lambda *m: cap_filter(df, kind, m)
        cap = verdicts(df, kind, origin_filter_for=capf)
        cap_six = verdicts(df, kind, series=long_series, origin_filter_for=capf)
        res[rd] = dict(nine=nine, six=six, cap_below_10pc=cap, cap_below_10pc_six=cap_six)
        lines.append(f"== Reading: {rd} ==")
        for name, blk in (("nine series", nine), ("six long series", six), ("cap share < 10% origins, nine series", cap), ("cap share < 10% origins, six series", cap_six)):
            lines.append(f"  [{name}]")
            for R in ("R1", "R2", "R3"):
                s = blk[R]["stats"]
                lines.append(f"    {R}: holds={blk[R]['holds']}  series={s['n_series']} origins={s['n_origins']}  d_covErr={s['d_cov']:+.4f} (p {s['p_cov']:.4f}; worse/better {s['worse_cov']}/{s['better_cov']})  d_NIS={s['d_nis']:+.4f} (p {s['p_nis']:.4f}; worse/better {s['worse_nis']}/{s['better_nis']})")
        # governing rule: sign changes between nine and six
        flips = {}
        for R in ("R1", "R2", "R3"):
            a, b = nine[R]["stats"], six[R]["stats"]
            flips[R] = bool(sign(a["d_cov"]) != sign(b["d_cov"]) or sign(a["d_nis"]) != sign(b["d_nis"]))
        label = {}
        for R in ("R1", "R2", "R3"):
            if flips[R]:
                label[R] = "NOT MADE for the nine series (sign changes on the six long series)"
            else:
                label[R] = "PASS" if nine[R]["holds"] else "FAIL"
        cap_flag = {R: bool(cap[R]["holds"] != nine[R]["holds"]) for R in ("R1", "R2", "R3")}
        res[rd]["sign_change_on_six"] = flips
        res[rd]["label"] = label
        res[rd]["cap_subset_verdict_differs"] = cap_flag
        lines.append(f"  labels: {label}; sign change on six: {flips}; cap-subset verdict differs: {cap_flag}")
        final[rd] = label
    labs = list(final.values())
    agree = {R: (labs[0][R] if labs[0][R] == labs[1][R] else "not decided by the rule; read the cases (tie readings differ)") for R in ("R1", "R2", "R3")}
    res["FINAL"] = agree
    lines.append(f"FINAL (both tie readings must agree): {agree}")
    # common steps and plain rank
    common = {}
    for st in (0.005, 0.02, 0.05):
        common[str(st)] = dict(
            R1=diff_stats(df, "rec_rc", "aci", "step", st, st), R3=diff_stats(df, "spec_rc", "aci", "step", st, st), R2=diff_stats(df, "rec_rc", "spec_rc", "step", st, st),
            plain_R1=diff_stats(df, "rec_plain", "aci", "step", st, st), plain_R3=diff_stats(df, "spec_plain", "aci", "step", st, st),
        )
    res["common_steps"] = common
    lines.append("Common steps (mean difference over nine series: coverage error, NIS, with sign-flip p):")
    for st, d in common.items():
        for k, s in d.items():
            lines.append(f"  step {st} {k}: d_covErr {s['d_cov']:+.4f} (p {s['p_cov']:.3f}) d_NIS {s['d_nis']:+.4f} (p {s['p_nis']:.3f})")
    plain = {}
    for rd, kind in (("small", "sel_small"), ("large", "sel_large")):
        plain[rd] = dict(rec_plain_vs_aci=diff_stats(df, "rec_plain", "aci", kind), spec_plain_vs_aci=diff_stats(df, "spec_plain", "aci", kind),
                         phase_rc_vs_aci=diff_stats(df, "phase_rc", "aci", kind), scaled_vs_aci=diff_stats(df, "scaled", "aci", kind), pid_vs_aci=diff_stats(df, "pid", "aci", kind))
    res["selected_step_other_comparisons"] = plain
    lines.append("Other comparisons at selected steps (smaller-step reading), vs ACI:")
    for k, s in plain["small"].items():
        lines.append(f"  {k}: d_covErr {s['d_cov']:+.4f} (p {s['p_cov']:.3f}) d_NIS {s['d_nis']:+.4f} (p {s['p_nis']:.3f})")
    # means by method at selected steps and cap share by series
    tab = df[df.kind == "sel_small"].assign(abs_cov_err=lambda x: (x.coverage - 0.9).abs()).groupby("method")[["coverage", "abs_cov_err", "normalized_width", "normalized_interval_score", "cap_share"]].mean()
    lines.append("Means over 36 origins at selected steps (smaller-step reading):\n" + tab.round(4).to_string())
    caps = df[(df.kind == "sel_small") & df.method.isin(["spec_rc", "rec_rc", "phase_rc"])].groupby(["dataset", "method"]).cap_share.mean().unstack().round(3)
    lines.append("Cap share by series (share of test steps where the corrected-rank target exceeds one):\n" + caps.to_string())
    ties = df[(df.kind == "sel_small")].groupby("method").selection_ties.mean().round(2)
    lines.append("Mean number of tied steps at the selection minimum, by method:\n" + ties.to_string())
    text = "\n".join(lines)
    print(text)
    (OUT / f"test2_analysis_{tag}.txt").write_text(text + "\n")
    (OUT / f"test2_analysis_{tag}.json").write_text(json.dumps(res, indent=1, default=lambda o: bool(o) if isinstance(o, (np.bool_,)) else float(o)))


if __name__ == "__main__":
    main()
