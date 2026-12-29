"""Replication report numbers (rules B6 to B9 of the new-series rule file). Reads the run folder (RUN_DIR); writes
per_series_differences.csv, replication_summary.json and replication_summary.txt. Decides nothing beyond the frozen labels.
    RUN_DIR=<folder> python scripts/report_new.py"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
import engine as E
import analyze_test2 as A

OUT = A.OUT
ROOT = A.ROOT
FIRST = ROOT.parent / "outputs"
FIRST_HOLDS = {"R1": False, "R2": True, "R3": True}   # rule section 11.7: R1 does not hold, R2 holds, R3 holds
RF = {"RF1": ("R3", True), "RF2": ("R2", True), "RF3": ("R1", False)}   # finding -> (rule, value that replicates)
COMPARISONS = [("R1 recency-ACI", "rec_rc", "aci"), ("R3 spectral-ACI", "spec_rc", "aci"), ("R2 recency-spectral", "rec_rc", "spec_rc"),
               ("phase-ACI (rc)", "phase_rc", "aci"), ("scaled-ACI", "scaled", "aci"), ("PID-ACI", "pid", "aci"),
               ("recency-ACI (plain rank)", "rec_plain", "aci"), ("spectral-ACI (plain rank)", "spec_plain", "aci"),
               ("recency-spectral (plain rank)", "rec_plain", "spec_plain"), ("phase-ACI (plain rank)", "phase_plain", "aci"),
               ("AgACI5-ACI", "agaci5", "aci"), ("AgACI10-ACI", "agaci10", "aci"), ("split-ACI", "split", "aci")]

def series_diff(df, mx, my, kind, step=None, origin_filter=None):
    X = A.per_origin(df, mx, kind, step); Y = A.per_origin(df, my, kind, step)
    keep = X.index.intersection(Y.index)
    if origin_filter is not None:
        keep = keep.intersection(origin_filter)
    d = X.loc[keep, ["abs_cov_err", "normalized_interval_score"]] - Y.loc[keep, ["abs_cov_err", "normalized_interval_score"]]
    return d.groupby(level=0).mean().rename(columns={"abs_cov_err": "d_cov", "normalized_interval_score": "d_nis"})

def summarise(v):
    v = np.asarray(v, float); m = len(v)
    mean = float(v.mean()) if m else float("nan")
    sd = float(v.std(ddof=1)) if m > 1 else float("nan")
    se = sd / math.sqrt(m) if m > 1 else float("nan")
    t = float(stats.t.ppf(0.975, m - 1)) if m > 1 else float("nan")
    return dict(M=m, mean=mean, sd=sd, se=se, lo95=mean - t * se, hi95=mean + t * se, p_signflip=E.sign_flip_p(v) if m else float("nan"),
                n_worse=int((v > 0).sum()), n_better=int((v < 0).sum()))

def main():
    rows, summ, lines = [], {}, []
    lines.append(f"Replication numbers, run folder {OUT}; frozen rules sha256 {A.RULES_HASH}")
    final = {}
    for tag in ("regression", "arima"):
        df = pd.read_csv(OUT / f"test2_origin_results_{tag}.csv")
        ana = json.load(open(OUT / f"test2_analysis_{tag}.json"))
        series = sorted(df.dataset.unique())
        lines.append(f"\n=== {tag} residuals: {len(series)} series with results ===")
        summ[tag] = {}
        for reading, kind in (("smaller-step tie-break", "sel_small"), ("larger-step tie-break", "sel_large")):
            cf = {m: A.cap_filter(df, kind, m) for m in (("rec_rc", "aci"), ("spec_rc", "aci"), ("rec_rc", "spec_rc"))}
            cf = {("rec_rc", "aci"): A.cap_filter(df, kind, ("rec_rc",)), ("spec_rc", "aci"): A.cap_filter(df, kind, ("spec_rc",)), ("rec_rc", "spec_rc"): A.cap_filter(df, kind, ("rec_rc", "spec_rc"))}  # as analyze_test2: the cap share is that of the kernel method only (ACI has none)
            lines.append(f"-- {reading} (selected steps) --")
            summ[tag][reading] = {}
            for name, mx, my in COMPARISONS:
                d = series_diff(df, mx, my, kind)
                for s, r in d.iterrows():
                    rows.append(dict(forecaster=tag, reading=reading, step="selected", comparison=name, subset="all origins", series=s, d_cov=r.d_cov, d_nis=r.d_nis))
                sc, sn = summarise(d.d_cov), summarise(d.d_nis)
                summ[tag][reading][name] = dict(cov=sc, nis=sn)
                lines.append(f"  {name:32s} M={sc['M']:2d}  d_covErr {sc['mean']:+.4f} (se {sc['se']:.4f}, 95% [{sc['lo95']:+.4f}, {sc['hi95']:+.4f}], p {sc['p_signflip']:.4f}, worse/better {sc['n_worse']}/{sc['n_better']})   d_NIS {sn['mean']:+.4f} (se {sn['se']:.4f}, 95% [{sn['lo95']:+.4f}, {sn['hi95']:+.4f}], p {sn['p_signflip']:.4f}, worse/better {sn['n_worse']}/{sn['n_better']})")
            for name, mx, my in COMPARISONS[:3]:
                d = series_diff(df, mx, my, kind, origin_filter=cf[(mx, my)])
                for s, r in d.iterrows():
                    rows.append(dict(forecaster=tag, reading=reading, step="selected", comparison=name, subset="cap share < 10% origins", series=s, d_cov=r.d_cov, d_nis=r.d_nis))
                sc, sn = summarise(d.d_cov), summarise(d.d_nis)
                summ[tag][reading][name + " [cap<10% subset]"] = dict(cov=sc, nis=sn)
                lines.append(f"  {name + ' [cap<10% subset]':32s} M={sc['M']:2d}  d_covErr {sc['mean']:+.4f} (se {sc['se']:.4f}, p {sc['p_signflip']:.4f})   d_NIS {sn['mean']:+.4f} (se {sn['se']:.4f}, p {sn['p_signflip']:.4f})")
        for st in (0.005, 0.02, 0.05):
            summ[tag][f"common step {st}"] = {}
            lines.append(f"-- common step {st} (rc rank unless marked) --")
            for name, mx, my in COMPARISONS[:3] + [COMPARISONS[6], COMPARISONS[7]]:
                if mx in ("phase_rc", "scaled", "pid") or my in ("scaled", "pid"): continue
                d = series_diff(df, mx, my, "step", st)
                for s, r in d.iterrows():
                    rows.append(dict(forecaster=tag, reading=f"common step {st}", step=st, comparison=name, subset="all origins", series=s, d_cov=r.d_cov, d_nis=r.d_nis))
                sc, sn = summarise(d.d_cov), summarise(d.d_nis)
                summ[tag][f"common step {st}"][name] = dict(cov=sc, nis=sn)
                lines.append(f"  {name:32s} d_covErr {sc['mean']:+.4f} (se {sc['se']:.4f}, p {sc['p_signflip']:.4f})   d_NIS {sn['mean']:+.4f} (se {sn['se']:.4f}, p {sn['p_signflip']:.4f})")
        # labels
        fin = ana["FINAL"]
        final[tag] = fin
        lines.append(f"FINAL label per rule (both tie readings must agree): {fin}")
        lines.append(f"cap-subset verdict differs from the label (small / large tie reading): {ana['smaller-step tie-break']['cap_subset_verdict_differs']} / {ana['larger-step tie-break']['cap_subset_verdict_differs']}")
        lines.append(f"plain holds values (small / large): R1 {ana['smaller-step tie-break']['nine']['R1']['holds']}/{ana['larger-step tie-break']['nine']['R1']['holds']}, R2 {ana['smaller-step tie-break']['nine']['R2']['holds']}/{ana['larger-step tie-break']['nine']['R2']['holds']}, R3 {ana['smaller-step tie-break']['nine']['R3']['holds']}/{ana['larger-step tie-break']['nine']['R3']['holds']}")
    pd.DataFrame(rows).to_csv(OUT / "per_series_differences.csv", index=False)
    # RF labels
    def rf_label(tag, rf):
        rule, want = RF[rf]
        v = final[tag][rule]
        if v not in ("PASS", "FAIL"):
            return "not decided"
        holds = (v == "PASS")
        return "REPLICATES" if holds == want else "DOES NOT REPLICATE"
    labels = {}
    for rf in RF:
        la, lr = rf_label("arima", rf), rf_label("regression", rf)
        if "not decided" in (la, lr):
            overall = "not decided by the rule; read the cases"
        elif la == lr == "REPLICATES":
            overall = "REPLICATES"
        elif la == lr:
            overall = "DOES NOT REPLICATE"
        else:
            overall = "PARTLY (ARIMA: %s; regression: %s)" % (la, lr)
        labels[rf] = dict(arima=la, regression=lr, overall=overall)
    # RF4
    acc = pd.read_csv(OUT / "test3a_series_accuracy.csv")
    wide = acc.pivot(index="dataset", columns="model", values="rmse")
    ratio = (wide["regression"] / wide["arima"]).dropna()
    M = len(ratio); n_above = int((ratio > 1.10).sum()); thr = math.ceil(5 * M / 9)
    rf4 = dict(M=M, n_above_1_10=n_above, threshold=thr, label="REPLICATES" if n_above >= thr else "DOES NOT REPLICATE", ratios={k: float(v) for k, v in ratio.items()})
    if M < 10:
        rf4["label"] = "not decided, fewer than the minimum 10 series"
    verdict = json.load(open(OUT / "test3a_verdict.json"))
    # label for the ARIMA-residual case
    ar = {rf: labels[rf]["arima"] for rf in RF}
    fails = [rf for rf in RF if ar[rf] == "DOES NOT REPLICATE"]
    if "not decided" in ar.values():
        arima_label = "not decided by the rule; read the cases"
    elif not fails: arima_label = "REPLICATES"
    elif fails == ["RF2"]: arima_label = "PARTLY. RF1 and RF3 replicate. RF2 does not; means and standard errors are shown for the new series"
    elif fails == ["RF1"]: arima_label = "DOES NOT REPLICATE the finding that spectral weights are not shown better than ACI (it holds for the nine series only)"
    elif fails == ["RF3"]: arima_label = "DOES NOT REPLICATE the recency-versus-ACI statement (the new coverage gain is shown)"
    else: arima_label = "DOES NOT REPLICATE, with every number shown (two or three of RF1 to RF3 fail)"
    # first-run values for description
    first = {}
    for tag in ("regression", "arima"):
        j = json.load(open(FIRST / f"test2_analysis_{tag}.json"))
        first[tag] = {R: dict(holds=j["smaller-step tie-break"]["nine"][R]["holds"], d_cov=j["smaller-step tie-break"]["nine"][R]["stats"]["d_cov"], d_nis=j["smaller-step tie-break"]["nine"][R]["stats"]["d_nis"]) for R in ("R1", "R2", "R3")}
    summ["labels"], summ["RF4"], summ["label_arima"], summ["first_run_nine_series_smaller_step"] = labels, rf4, arima_label, first
    summ["test3a_verdict_file"] = verdict
    lines.append("\n=== Replication labels (frozen rule B9) ===")
    for rf, l in labels.items(): lines.append(f"{rf}: ARIMA {l['arima']}; regression {l['regression']}; overall {l['overall']}")
    lines.append(f"RF4: {n_above} of M={M} series with regression RMSE over ARIMA RMSE above 1.10; threshold ceil(5M/9) = {thr}; {rf4['label']}")
    lines.append(f"Label (ARIMA residuals): {arima_label}")
    lines.append(f"First run, nine series, smaller-step reading (description): {first}")
    text = "\n".join(lines)
    print(text)
    (OUT / "replication_summary.txt").write_text(text + "\n", encoding="utf8")
    (OUT / "replication_summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))

if __name__ == "__main__":
    main()
