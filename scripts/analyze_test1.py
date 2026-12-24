"""Analysis of Tests 1A and 1B from the stored per-repetition metrics (frozen rules F6).

    python scripts/analyze_test1.py <design> [--check-ext]     # prints and saves outputs/test1_analysis_<design>.txt/.json

With --check-ext only the extension rule is evaluated (standard error of d above 0.25 percentage points, 1A designs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import norm

import engine as E
import sim_lib as L

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RULES_HASH = (ROOT / "TEST_RULES.sha256").read_text().split()[0]
Z_1A = float(norm.ppf(1 - 0.05 / 6))  # 98.33% two-sided
Z_1B = 1.96


def load(design: str):
    parts = [np.load(OUT / f"metrics_{design}_eval.npz")]
    ext = OUT / f"metrics_{design}_eval_ext.npz"
    if ext.exists():
        parts.append(np.load(ext))
    keys = [k for k in parts[0].files]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def sidx(step: float) -> int:
    return int(np.argmin(np.abs(E.STEP_GRID - step)))


def regdev(M, v, s):
    return np.nanmean(np.abs(M[f"BIN:{v}"][:, s, :] - 0.9), axis=1)


def d_stats(a, b):
    """a = ACI scores per rep, b = comparator scores per rep. Reading A (ratio of means) and B (mean of percentages)."""
    R = len(a)
    diff = b - a
    dA = 100 * diff.mean() / a.mean()
    seA = 100 * diff.std(ddof=1) / np.sqrt(R) / a.mean()
    pct = 100 * diff / a
    dB = pct.mean()
    seB = pct.std(ddof=1) / np.sqrt(R)
    return dict(R=R, dA=float(dA), seA=float(seA), dB=float(dB), seB=float(seB))


def category_1a(d, se, guard_ok, z=Z_1A):
    lo, hi = d - z * se, d + z * se
    if hi - lo > 2.0:
        return "FAIL, inconclusive (interval wider than 2 points)"
    if hi >= 0:
        return "FAIL, no gain shown"
    if not guard_ok:
        return "FAIL, mixed"
    if hi < -1.0:
        return "PASS, material gain"
    return "PASS, small gain"


def category_1b(d, se, z=Z_1B):
    lo, hi = d - z * se, d + z * se
    if lo > -1.0:
        return "prediction holds"
    if hi < -1.0:
        return "prediction fails"
    return "undecided"


def guard_stats(M, design):
    sA = sidx(SEL["selected"]["aci"])
    sS = sidx(SEL["selected"]["spec_rc"])
    x = regdev(M, "spec_rc", sS) - regdev(M, "aci", sA)
    R = len(x)
    se = x.std(ddof=1) / np.sqrt(R)
    return dict(mean=float(x.mean()), se=float(se), upper_two_sided=float(x.mean() + 1.96 * se), upper_one_sided=float(x.mean() + 1.645 * se))


def table_row(M, v, s):
    return dict(IS=float(M[f"IS:{v}"][:, s].mean()), COV=float(M[f"COV:{v}"][:, s].mean()), WID=float(M[f"WID:{v}"][:, s].mean()),
                REGDEV=float(regdev(M, v, s).mean()), CCE=float(np.nanmean(M[f"CCE:{v}"][:, s])) if not np.all(np.isnan(M[f"CCE:{v}"][:, s])) else None,
                SHLO=float(np.nanmean(M[f"SHLO:{v}"][:, s])) if not np.all(np.isnan(M[f"SHLO:{v}"][:, s])) else None,
                SHHI=float(np.nanmean(M[f"SHHI:{v}"][:, s])) if not np.all(np.isnan(M[f"SHHI:{v}"][:, s])) else None,
                IS_se=float(M[f"IS:{v}"][:, s].std(ddof=1) / np.sqrt(len(M[f"IS:{v}"][:, s]))))


def main():
    global SEL
    ap = argparse.ArgumentParser()
    ap.add_argument("design")
    ap.add_argument("--check-ext", action="store_true")
    a = ap.parse_args()
    design = a.design
    SEL = json.loads((OUT / f"selected_steps_{design}.json").read_text())
    M = load(design)
    R = len(M["reps"])
    sel = SEL["selected"]
    sA, sS = sidx(sel["aci"]), sidx(sel["spec_rc"])
    main_d = d_stats(M["IS:aci"][:, sA], M["IS:spec_rc"][:, sS])
    if a.check_ext:
        print(f"design {design}: R={R}, se of d (reading A) = {main_d['seA']:.4f} percentage points; trigger {'YES' if main_d['seA'] > 0.25 else 'no'}")
        return
    res = dict(design=design, R=R, rules_sha256=RULES_HASH, selected=sel, extended_grid=SEL["extended_grid"], main=main_d)
    lines = [f"Design {design}: R = {R} evaluation repetitions; rules sha256 {RULES_HASH}",
             f"selected steps (development, lowest mean interval score): { {k: v for k, v in sel.items()} }  extended grid: {SEL['extended_grid']}"]
    is1a = design in L.DECIDING_1A or design == "2"
    g = guard_stats(M, design)
    res["guard"] = g
    lines.append(f"d (spectral rc minus ACI, selected steps): reading A {main_d['dA']:.3f}% (se {main_d['seA']:.4f}), reading B {main_d['dB']:.3f}% (se {main_d['seB']:.4f})")
    lines.append(f"regime/bin deviation, spectral rc minus ACI: mean {g['mean']:+.5f} se {g['se']:.5f}; upper limit two-sided {g['upper_two_sided']:+.5f}, one-sided {g['upper_one_sided']:+.5f}")
    cats = {}
    if design in L.DECIDING_1A:
        for rd, (d_, se_) in (("A", (main_d["dA"], main_d["seA"])), ("B", (main_d["dB"], main_d["seB"]))):
            for gname, gv in (("two-sided", g["upper_two_sided"]), ("one-sided", g["upper_one_sided"])):
                cats[f"reading {rd}, guard {gname}"] = category_1a(d_, se_, gv <= 0.002)
        uniq = set(cats.values())
        verdict = uniq.pop() if len(uniq) == 1 else "not decided by the rule; read the cases"
        res["categories"], res["verdict_1A"] = cats, verdict
        lines.append("Test 1A decision readings: " + json.dumps(cats))
        lines.append(f"VERDICT (Test 1A, design {design}): {verdict}")
        lines.append(f"extension rule: se of d = {main_d['seA']:.4f} points -> {'trigger' if main_d['seA'] > 0.25 else 'no extension needed'}")
    elif design == "2":
        lines.append("Simulation 2 is reported only (no recurring regimes).")
    else:
        for rd, (d_, se_) in (("A", (main_d["dA"], main_d["seA"])), ("B", (main_d["dB"], main_d["seB"]))):
            cats[f"reading {rd}"] = category_1b(d_, se_)
        uniq = set(cats.values())
        if design == "6b":
            verdict = "reported only (no pass or fail)"
        else:
            verdict = uniq.pop() if len(uniq) == 1 else "not decided by the rule; read the cases"
        res["categories"], res["verdict_1B"] = cats, verdict
        lines.append("95%% interval for d: A [%.3f, %.3f], B [%.3f, %.3f]" % (main_d["dA"] - 1.96 * main_d["seA"], main_d["dA"] + 1.96 * main_d["seA"],
                                                                         main_d["dB"] - 1.96 * main_d["seB"], main_d["dB"] + 1.96 * main_d["seB"]))
        lines.append(f"VERDICT (Test 1B, design {design}): {verdict}")
    # comparators and measures at the selected steps
    tab = {}
    for v in ["spec_rc", "aci", "scaled", "rec_rc", "oracle_rc", "spec_plain", "rec_plain", "oracle_plain"]:
        if f"IS:{v}" in M:
            tab[v] = table_row(M, v, sidx(sel[v]))
    tab["pid"] = table_row(M, "pid", int(np.argmin(np.abs(E.PID_STEPS - sel["pid"]))))
    for v in ("split", "agaci5", "agaci10"):
        tab[v] = table_row(M, v, 0)
    res["table_selected"] = tab
    lines.append("Measures at selected steps (mean over repetitions):")
    for v, r in tab.items():
        st = sel.get(v, "-")
        lines.append(f"  {v:13s} step {st}: IS {r['IS']:.4f} (se {r['IS_se']:.4f})  cov {r['COV']:.4f}  width {r['WID']:.4f}  bin-dev {r['REGDEV']:.4f}  CCE {r['CCE'] if r['CCE'] is None else round(r['CCE'], 4)}  at-0.005 {r['SHLO'] if r['SHLO'] is None else round(r['SHLO'], 3)}  at-0.5 {r['SHHI'] if r['SHHI'] is None else round(r['SHHI'], 3)}")
    # comparators in percent of ACI score (paired)
    comp = {}
    for v in ["scaled", "rec_rc", "oracle_rc", "spec_plain", "rec_plain", "oracle_plain"]:
        if f"IS:{v}" in M:
            comp[v] = d_stats(M["IS:aci"][:, sA], M[f"IS:{v}"][:, sidx(sel[v])])
    comp["pid"] = d_stats(M["IS:aci"][:, sA], M["IS:pid"][:, int(np.argmin(np.abs(E.PID_STEPS - sel["pid"])))])
    comp["agaci5"] = d_stats(M["IS:aci"][:, sA], M["IS:agaci5"][:, 0])
    comp["agaci10"] = d_stats(M["IS:aci"][:, sA], M["IS:agaci10"][:, 0])
    res["paired_vs_aci_pct"] = comp
    lines.append("Paired difference from ACI at selected steps, percent of ACI's mean score (reading A):")
    for v, c in comp.items():
        lines.append(f"  {v:13s} {c['dA']:+.3f}% (se {c['seA']:.4f})")
    # reading 1 and 2
    r2 = {}
    for rk in ("spec_rc", "spec_plain"):
        rows = []
        for si, st in enumerate(E.STEP_GRID):
            dd = d_stats(M["IS:aci"][:, si], M[f"IS:{rk}"][:, si])
            rdd = regdev(M, rk, si) - regdev(M, "aci", si)
            rows.append(dict(step=float(st), dA=dd["dA"], seA=dd["seA"], regdev_diff=float(rdd.mean()), regdev_se=float(rdd.std(ddof=1) / np.sqrt(R)),
                             aci_regdev=float(regdev(M, "aci", si).mean()), spec_regdev=float(regdev(M, rk, si).mean())))
        r2[rk] = rows
        # reading 1: smallest step where ACI's regime deviation <= spectral's at 0.02
        sp02 = regdev(M, rk, sidx(0.02)).mean()
        match = [float(st) for si, st in enumerate(E.STEP_GRID) if regdev(M, "aci", si).mean() <= sp02]
        res[f"reading1_{rk}"] = dict(spectral_regdev_at_0_02=float(sp02), smallest_matching_aci_step=(match[0] if match else None))
        lines.append(f"Reading 1 ({rk}): spectral regime deviation at 0.02 = {sp02:.4f}; smallest ACI step with deviation no larger = {match[0] if match else 'none in the grid'}")
    res["reading2"] = r2
    lines.append("Reading 2 (spectral rc against ACI at each equal step): step, d%, se, regime-dev difference")
    for r in r2["spec_rc"]:
        lines.append(f"  {r['step']:.3f}  {r['dA']:+.3f}%  se {r['seA']:.4f}  regdev diff {r['regdev_diff']:+.5f}  (ACI {r['aci_regdev']:.4f}, spectral {r['spec_regdev']:.4f})")
    # sensitivities: plain rank d, joint selection, regime-deviation-selected steps
    sens = {}
    sens["plain_rank"] = d_stats(M["IS:aci"][:, sA], M["IS:spec_plain"][:, sidx(sel["spec_plain"])])
    jr = SEL["selected_joint"]["spec_rc"]
    sens["joint_bandwidth_step"] = d_stats(M["IS:aci"][:, sA], M[f"IS:spec_rc@{jr['bandwidth']}"][:, sidx(jr["step"])])
    rd = SEL["selected_regdev"]
    sens["regdev_selected_steps"] = d_stats(M["IS:aci"][:, sidx(rd["aci"])], M["IS:spec_rc"][:, sidx(rd["spec_rc"])])
    res["sensitivity"] = sens
    lines.append("Sensitivity (reading A): " + "; ".join(f"{k}: {v['dA']:+.3f}% (se {v['seA']:.4f})" for k, v in sens.items()) + f"; joint choice {jr}; regdev-selected steps aci {rd['aci']}, spectral {rd['spec_rc']}")
    # coverage by regime/bin
    bins = {}
    for v in ("aci", "spec_rc", "scaled", "oracle_rc", "pid"):
        if f"BIN:{v}" in M:
            s = sidx(sel[v]) if v != "pid" else int(np.argmin(np.abs(E.PID_STEPS - sel["pid"])))
            bins[v] = [None if np.isnan(x) else round(float(x), 4) for x in np.nanmean(M[f"BIN:{v}"][:, s, :], axis=0)]
    res["mean_coverage_by_bin"] = bins
    lines.append("Mean coverage by regime or bin (selected steps): " + json.dumps(bins))
    text = "\n".join(lines)
    print(text)
    (OUT / f"test1_analysis_{design}.txt").write_text(text + "\n")
    (OUT / f"test1_analysis_{design}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
