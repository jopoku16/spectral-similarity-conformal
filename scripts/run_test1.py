"""Tests 1A and 1B: stages repro, pilot, dev, select, eval, ext.

Frozen rules: the rule file of the first analysis (its hash is read from a small file that is not shipped).  Usage (from the repository folder):

    python scripts/run_test1.py repro  <design>            # guard, A's seeds, 250 reps, step 0.02
    python scripts/run_test1.py pilot  <design>            # timing on 4 development reps (no output kept)
    python scripts/run_test1.py dev    <design>            # 50 development reps (stream 1)
    python scripts/run_test1.py select <design>            # selected steps -> outputs/selected_steps_<design>.json (+ hash)
    python scripts/run_test1.py eval   <design> [--reps 500] [--start 0]   # evaluation reps (stream 2)
    python scripts/run_test1.py ext    <design>            # reps 500..999 (only if the extension rule triggered)

designs: 1 1b 2 3 4 5 6a 6b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import engine as E
import sim_lib as L

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SIMDIR = OUT / "sim"
RULES_HASH = (ROOT / "TEST_RULES.sha256").read_text().split()[0]


def versions() -> dict:
    import scipy, statsmodels
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                statsmodels=statsmodels.__version__, rules_sha256=RULES_HASH)


def job(args):
    design, stream, rep, save_radii = args
    rng = L.rep_rng(design, stream, rep)
    d = L.build(design, rng)
    res, radii, info = L.run_rep(d)
    if save_radii:
        folder = SIMDIR / design / f"stream{stream}"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"rep{rep:04d}.npz", **{k: v.astype(np.float32) for k, v in radii.items()},
                 y_test=(d["y"] - d["pred"])[L.CAL_END:].astype(np.float32))
    return rep, res, info


def stack(results, name_out: Path, design: str, stream: int, extra: dict):
    reps = [r[0] for r in results]
    variants = list(results[0][1].keys())
    arrs = {}
    for v in variants:
        for m in ("IS", "COV", "WID", "BIN", "CCE", "SHLO", "SHHI"):
            arrs[f"{m}:{v}"] = np.stack([r[1][v][m] for r in results])
    arrs["reps"] = np.array(reps)
    arrs["bw_spec"] = np.array([r[2]["bw_spec"] for r in results])
    arrs["bw_rec"] = np.array([r[2]["bw_rec"] for r in results])
    np.savez(name_out, **arrs)
    meta = dict(design=design, stream=stream, n=len(reps), variants=variants, **extra, **versions(),
                command=" ".join(sys.argv), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    name_out.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def run_pool(design, stream, reps, save_radii=True, procs=8):
    t0 = time.time()
    jobs = [(design, stream, r, save_radii) for r in reps]
    with mp.Pool(procs) as pool:
        results = []
        for i, out in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            results.append(out)
            if (i + 1) % 25 == 0:
                print(f"  design {design} stream {stream}: {i + 1}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    results.sort(key=lambda x: x[0])
    return results, time.time() - t0


# ---------------------------------------------------------------------------
# guard
# ---------------------------------------------------------------------------
SAVED_FILES = {
    "1": ["simulation_1_cells.csv", "simulation1_extra_cells.csv", "simulation_1_phase_cells.csv"],
    "2": ["simulation_2_cells.csv", "simulation2_extra_cells.csv", "simulation_2_phase_cells.csv"],
    "1b": ["simulation_1b_cells.csv", "simulation_1b_phase_cells.csv"],
    "3": ["simulation_3_cells.csv", "simulation_3_phase_cells.csv"],
}
# saved method name -> (variant, step index in the repro grid)
REPRO_MAP = {"split": "split", "aci": "aci", "scaled_aci": "scaled", "oracle_aci": "oracle_plain", "spectral_aci": "spec_plain",
             "agaci": "agaci5", "spectral_rc": "spec_rc", "recency": "rec_plain", "recency_rc": "rec_rc"}


def repro(design: str):
    E.set_rank_tol(0.0)  # released behaviour for the guard
    seed = L.A_SEEDS[design]
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    steps = np.array([0.02])
    for rep in range(250):
        d = L.build(design, rng)
        res, radii, info = L.run_rep(d, steps=steps, with_bw_all=False)
        test_s = np.abs(d["y"] - d["pred"])[L.CAL_END:]
        reg = np.asarray(d["regimes"])[L.CAL_END:]
        for saved, var in REPRO_MAP.items():
            r = radii[var][0]
            for g in np.unique(reg):
                k = reg == g
                rows.append((rep, saved, int(g), float((test_s[k] <= r[k]).mean()), float(2 * r[k].mean())))
        r = radii["pid"][2]  # lr 0.10
        for g in np.unique(reg):
            k = reg == g
            rows.append((rep, "pid", int(g), float((test_s[k] <= r[k]).mean()), float(2 * r[k].mean())))
        if rep % 50 == 0:
            print(f"  repro {design}: rep {rep} ({time.time() - t0:.0f} s)", flush=True)
    new = pd.DataFrame(rows, columns=["rep", "method", "regime", "coverage", "width"])
    saved = pd.concat([pd.read_csv(ROOT / "vendor_A" / "results" / f) for f in SAVED_FILES[design]], ignore_index=True)
    saved = saved.drop_duplicates(subset=["rep", "method", "regime"], keep="first")
    mg = new.merge(saved[["rep", "method", "regime", "coverage", "width"]], on=["rep", "method", "regime"], suffixes=("_new", "_old"))
    mg["dcov"] = (mg.coverage_new - mg.coverage_old).abs()
    mg["dwid"] = (mg.width_new - mg.width_old).abs() / mg.width_old.abs().clip(lower=1e-12)
    summ = mg.groupby("method").agg(cells=("dcov", "size"), max_dcov=("dcov", "max"), max_rel_dwid=("dwid", "max"))
    missing = sorted(set(new.method) - set(mg.method))
    ok = bool((mg.dcov <= 1e-6).all() and (mg.dwid <= 1e-6).all())
    lines = [f"Reproduction guard, Simulation {design}, A's seed {seed}, 250 repetitions, step 0.02, tolerance 1e-6 (rules F4)",
             f"rules sha256 {RULES_HASH}", f"cells compared: {len(mg)} of {len(new)} new cells; methods not in the saved files: {missing}",
             summ.to_string(), f"GUARD {'PASSED' if ok else 'FAILED'}"]
    text = "\n".join(lines)
    print(text)
    (OUT / f"guard_test1A_sim{design}.txt").write_text(text + "\n")
    E.set_rank_tol(1e-9)
    return ok


# ---------------------------------------------------------------------------
def select(design: str):
    f = np.load(OUT / f"metrics_{design}_dev.npz")
    BASE = ["aci", "scaled", "spec_rc", "rec_rc"] + (["oracle_rc"] if design in ("1", "1b", "2", "3") else [])
    ALLV = BASE + ["spec_plain", "rec_plain"] + (["oracle_plain"] if design in ("1", "1b", "2", "3") else [])
    isn = {v: f[f"IS:{v}"].mean(axis=0) for v in ALLV}
    best = {v: int(np.argmin(isn[v][:10])) for v in BASE}
    extended = any(abs(E.STEP_GRID[best[v]] - 0.3) < 1e-12 for v in BASE)
    ncand = 12 if extended else 10
    sel = {v: float(E.STEP_GRID[int(np.argmin(isn[v][:ncand]))]) for v in ALLV}
    pid = f["IS:pid"].mean(axis=0)
    sel["pid"] = float(E.PID_STEPS[int(np.argmin(pid))])
    # joint bandwidth and step (sensitivity): variants spec_rc@bw, minimum over bw and step
    cfg = L.make_cfg(design)
    joint = {}
    for rk in ("spec_rc", "spec_plain"):
        cands = [(float(f[f"IS:{rk}@{bw}"].mean(axis=0)[:ncand].min()), bw, int(np.argmin(f[f"IS:{rk}@{bw}"].mean(axis=0)[:ncand]))) for bw in cfg.spectral_bandwidth_grid]
        m = min(cands)
        joint[rk] = dict(bandwidth=m[1], step=float(E.STEP_GRID[m[2]]))
    # steps selected for lowest regime deviation (sensitivity, uses the labels)
    def regdev(v):
        b = np.abs(f[f"BIN:{v}"] - 0.9)
        return np.nanmean(b, axis=2).mean(axis=0)
    rd = {v: float(E.STEP_GRID[int(np.argmin(regdev(v)[:ncand]))]) for v in ALLV}
    out = dict(design=design, extended_grid=extended, selected=sel, selected_joint=joint, selected_regdev=rd,
               dev_mean_interval_score={v: [float(x) for x in isn[v]] for v in ALLV}, rules_sha256=RULES_HASH)
    path = OUT / f"selected_steps_{design}.json"
    path.write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    with open(OUT / "selected_steps_hashes.txt", "a") as fh:
        fh.write(f"{h}  selected_steps_{design}.json  {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print(json.dumps({k: out[k] for k in ("design", "extended_grid", "selected", "selected_joint", "selected_regdev")}, indent=1))
    print("sha256", h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("design")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    SIMDIR.mkdir(exist_ok=True)
    E.set_rank_tol(1e-9)
    if a.stage == "repro":
        sys.exit(0 if repro(a.design) else 1)
    if a.stage == "pilot":
        res, secs = run_pool(a.design, 1, range(900, 900 + 2 * a.procs), save_radii=False, procs=a.procs)
        print(f"PILOT design {a.design}: {2 * a.procs} reps in {secs:.1f} s with {a.procs} processes ({secs / (2 * a.procs) * a.procs:.1f} s per rep per core)")
        (OUT / f"pilot_{a.design}.txt").write_text(f"{2 * a.procs} reps (seeds of stream 1, reps 900 to {900 + 2 * a.procs - 1}, not used later) in {secs:.1f} s, {a.procs} processes\n")
    elif a.stage == "dev":
        res, secs = run_pool(a.design, 1, range(50), save_radii=True, procs=a.procs)
        stack(res, OUT / f"metrics_{a.design}_dev.npz", a.design, 1, dict(seconds=secs))
        print(f"dev done in {secs:.0f} s")
    elif a.stage == "select":
        select(a.design)
    elif a.stage in ("eval", "ext"):
        if not (OUT / f"selected_steps_{a.design}.json").exists():
            sys.exit("selection file missing: run the select stage before any evaluation seed is used (rules F2)")
        start, n = (0, a.reps) if a.stage == "eval" else (500, 500)
        res, secs = run_pool(a.design, 2, range(start, start + n), save_radii=True, procs=a.procs)
        name = f"metrics_{a.design}_eval.npz" if a.stage == "eval" else f"metrics_{a.design}_eval_ext.npz"
        stack(res, OUT / name, a.design, 2, dict(seconds=secs, start=start))
        print(f"{a.stage} done in {secs:.0f} s")
    else:
        sys.exit("unknown stage")


if __name__ == "__main__":
    mp.freeze_support()
    main()
