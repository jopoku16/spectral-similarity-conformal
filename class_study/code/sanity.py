"""Sanity checks of section 8 of the rule file (1 to 6), development data only. Run: python code/sanity.py  (writes sanity_output.txt).
No evaluation block is loaded: every bundle comes from the development View (asserted in study.dev_units)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.special import softmax

import study as K
import engine as E

STUDY = K.STUDY
lines = []
t_start = time.time()


def say(s=""):
    print(s, flush=True)
    lines.append(s)


units = list(K.dev_units())
bundles = [b for (_, _, _, bl) in units for b in bl]
say(f"development units (series x forecaster): {len(units)}; bundles (x 2 dev origins): {len(bundles)}; every bundle reaches series index < view.known <= first evaluation test point (asserted in code)")

# ---------------------------------------------------------------- check 1
say("\nCHECK 1: infinite parameter returns ACI-equal's radii on all 12 steps; tolerance 1e-9 absolute")
worst = {}
for b in bundles:
    ref = E.aci_paths(b.init_s, b.test_s, K.STEP_GRID)[0]
    for label, method, prm in (("recency bw=inf", "aci_recency", np.inf), ("recency bw=1e12", "aci_recency", 1e12),
                               ("spectral bw=inf", "spectral", np.inf), ("spectral bw=1e12", "spectral", 1e12),
                               ("olcp c=inf", "olcp", np.inf), ("olcp c=1e12", "olcp", 1e12),
                               ("rescp tau=inf", "rescp", np.inf), ("rescp tau=1e12", "rescp", 1e12)):
        r = K.run_grid(b, method, [prm], K.STEP_GRID)[0][0]
        worst[label] = max(worst.get(label, 0.0), float(np.abs(r - ref).max()))
c1 = all(v <= 1e-9 for v in worst.values())
for k, v in worst.items():
    say(f"  {k:18s} max |radius - ACI-equal radius| over {len(bundles)} bundles = {v:.3e}")
say("CHECK 1: " + ("PASS" if c1 else "FAIL"))

# ---------------------------------------------------------------- check 2
say("\nCHECK 2: weights >= 0, finite, sum to 1, at every test step, every grid value, every bundle (OLCP-style, ResCP-style, and the recency and spectral Gaussian kernels through the generic route)")
state = dict(count=0, min_w=np.inf, max_dev=0.0, bad=0)


def check(j, p, raw, w):
    state["count"] += 1
    state["min_w"] = min(state["min_w"], float(w.min()))
    state["max_dev"] = max(state["max_dev"], abs(float(w.sum()) - 1.0))
    if not (np.isfinite(w).all() and (w >= 0).all() and (raw >= 0).all() and (raw <= 1.0 + 1e-12).all()):
        state["bad"] += 1


for b in bundles:
    for method in ("olcp", "rescp"):
        K.run_grid(b, method, list(K.PARAM_GRID[method]), [0.005], check=check)
say(f"  OLCP-style and ResCP-style weight vectors checked: {state['count']}; smallest weight {state['min_w']:.3e}; max |sum - 1| = {state['max_dev']:.3e}; invalid: {state['bad']}")
gstate = dict(count=0, ok=True)
for b in bundles[::6]:
    for feats_name, Fall in (("recency", np.vstack([b.cal_t, b.test_t])), ("spectral", b.f_spec)):
        for bw in K.BW_GRID:
            def chk(j, p, raw, w):
                gstate["count"] += 1
                gstate["ok"] &= bool((w >= 0).all() and abs(w.sum() - 1) < 1e-12)
            K.multi_paths(b.init_s, b.test_s, lambda end, F=Fall: np.linalg.norm(F[:end] - F[end][None, :], axis=1),
                          lambda base, bw_: np.exp(-(base ** 2) / (2.0 * bw_ ** 2)), [float(bw)], [0.005], check=chk)
say(f"  recency and spectral Gaussian weights (every 6th bundle, 8 bandwidths): {gstate['count']} vectors, all valid: {gstate['ok']}")
c2 = state["bad"] == 0 and state["max_dev"] < 1e-12 and gstate["ok"]
say("CHECK 2: " + ("PASS" if c2 else "FAIL"))

# extra: generic weighted route equals engine.kernel_paths for the Gaussian kernels (recency and spectral)
mx = 0.0
for b in bundles[::4]:
    for name, Fall in (("aci_recency", np.vstack([b.cal_t, b.test_t])), ("spectral", b.f_spec)):
        for bw in (0.04, 0.25, 0.5):
            kp = K.run_grid(b, name, [bw], K.STEP_GRID)[0][0]
            r = K.multi_paths(b.init_s, b.test_s, lambda end, F=Fall: np.linalg.norm(F[:end] - F[end][None, :], axis=1),
                              lambda base, bw_: np.exp(-(base ** 2) / (2.0 * bw_ ** 2)), [bw], K.STEP_GRID)[0][0]
            mx = max(mx, float(np.abs(r - kp).max()))
cx = mx <= 1e-9
say(f"\nEXTRA: generic weighted route vs engine.kernel_paths (Gaussian recency and spectral, every 4th bundle x 3 bandwidths x 12 steps): max |diff| = {mx:.3e}  " + ("PASS" if cx else "FAIL"))

# ---------------------------------------------------------------- check 3
say("\nCHECK 3: ACI-equal radii vs the stored radii of the earlier runs on the development origins (steps BASE_STEPS, 10 values).")
say("  The stored arrays are float32, so the comparison is exact equality after casting ours to float32 (on the common prefix when the dev block is cut); largest differences also shown.")
n_exact, n_tot, per_series = 0, 0, {}
for entry, view, fc, bl in units:
    for b in bl:
        if entry["source"] == "first":
            base = K.PROJ / "outputs" / "rerun_with_pertime" / "pertime"
            fname = f"{entry['name'].replace(' ', '_').replace('.', '')}_origin{b.origin}.npz"
        else:
            base = K.PROJ / "new_series" / "run" / "pertime"
            fname = f"{entry['name']}_origin{b.origin}.npz"
        f = base / ("test2_regression" if fc == "regression" else "test2_arima") / fname
        if not f.exists():
            continue
        with np.load(f) as z:
            stored = z["aci"]                     # only this key is read (steps x time, float32)
        mine = E.aci_paths(b.init_s, b.test_s, E.BASE_STEPS)[0]
        m = mine.shape[1]
        ok_shape = stored.shape[0] == mine.shape[0] and stored.shape[1] >= m
        exact = ok_shape and np.array_equal(mine.astype(np.float32), stored[:, :m])
        rel = float(np.max(np.abs(mine - stored[:, :m].astype(np.float64)) / np.maximum(np.abs(mine), 1e-12))) if ok_shape else float("nan")
        n_tot += 1
        n_exact += int(exact)
        per_series.setdefault(b.name, []).append(exact)
        say(f"  {b.name:24s} {fc:10s} origin {b.origin}  stored shape {stored.shape}  mine {mine.shape}  exact(float32)={exact}  max rel diff {rel:.2e}")
n_series_ok = sum(all(v) for v in per_series.values())
c3 = n_tot > 0 and n_exact == n_tot and n_series_ok >= 2
say(f"  bundles exactly reproduced: {n_exact}/{n_tot}; series with every stored bundle reproduced: {n_series_ok}/{len(per_series)}")
say("CHECK 3: " + ("PASS" if c3 else "FAIL"))

# extra 2: spectral and recency methods (rule bandwidth) reproduce the stored 'spec_rc' and 'rec_rc' radii of the earlier runs
n_x2, n_x2_ok = 0, 0
for entry, view, fc, bl in units:
    for b in bl:
        if entry["source"] == "first":
            base = K.PROJ / "outputs" / "rerun_with_pertime" / "pertime"
            fname = f"{entry['name'].replace(' ', '_').replace('.', '')}_origin{b.origin}.npz"
        else:
            base = K.PROJ / "new_series" / "run" / "pertime"
            fname = f"{entry['name']}_origin{b.origin}.npz"
        f = base / ("test2_regression" if fc == "regression" else "test2_arima") / fname
        if not f.exists():
            continue
        with np.load(f) as z:
            stored = {k: z[k] for k in ("spec_rc", "rec_rc")}
        for method, key in (("spectral", "spec_rc"), ("aci_recency", "rec_rc")):
            prm = K.PARAM_GRID[method][K.rule_index(b, method)]
            mine = K.run_grid(b, method, [prm], E.BASE_STEPS)[0][0]
            m = mine.shape[1]
            ok = stored[key].shape[0] == mine.shape[0] and np.array_equal(mine.astype(np.float32), stored[key][:, :m])
            n_x2 += 1
            n_x2_ok += int(ok)
cx2 = n_x2 > 0 and n_x2_ok == n_x2
say(f"\nEXTRA 2: spectral and recency radii at the rule bandwidth vs the stored 'spec_rc' and 'rec_rc' radii of the earlier runs (float32 exact, dev origins): {n_x2_ok}/{n_x2}  " + ("PASS" if cx2 else "FAIL"))

# ---------------------------------------------------------------- check 4
say("\nCHECK 4: development coverage (mean over the two development origins) within 0.05 of 0.90 for at least 75 % of the 18 main series, per forecaster x method x regime (default, tuned; joint shown)")
fr = json.loads(K.OUT_FROZEN.read_text())
st = pd.DataFrame(fr["settings"])
st["ok"] = (st.dev_mean_coverage - 0.9).abs() <= 0.05
c4 = True
for (fc, method, regime), g in st[st.set == "main"].groupby(["forecaster", "method", "regime"]):
    k = int(g.ok.sum())
    need = int(np.ceil(0.75 * len(g)))
    ok = k >= need
    if regime in ("default", "tuned"):
        c4 &= ok
    say(f"  {fc:10s} {method:12s} {regime:8s}: {k}/{len(g)} within 0.05 (need {need}) {'ok' if ok else 'FAIL' if regime != 'joint' else '(joint: informational)'}   min cov {g.dev_mean_coverage.min():.3f}, max {g.dev_mean_coverage.max():.3f}")
say("CHECK 4: " + ("PASS" if c4 else "FAIL"))
fails = st[(st.set == "main") & (~st.ok) & (st.regime != "joint")]
if len(fails):
    say("  series outside the band (main set, default or tuned):")
    for (fc, method, regime), g in fails.groupby(["forecaster", "method", "regime"]):
        say(f"    {fc} {method} {regime}: " + "; ".join(f"{r.series} {r.dev_mean_coverage:.3f}" for r in g.itertuples()))

# ---------------------------------------------------------------- check 5
say("\nCHECK 5: causality. Values (regression forecaster) or scores and features (all bundles sampled) after index t0 are replaced; radii at indices <= t0 must not change.")
rng = np.random.default_rng(1)
worst5 = 0.0
n5 = 0
for entry, view, fc, bl in units:
    if fc != "regression" or entry["name"] not in ("WB_COPPER_M", "EIA_NATGAS_STORAGE_W", "U.S. utilities", "ZEN_USBIRTHS_DAY"):
        continue
    b0 = bl[-1]
    t0 = b0.ts + (b0.te - b0.ts) // 2
    base_view_values = view.values.copy()
    v2 = view.values.copy()
    v2[t0 + 1: view.known] = rng.normal(loc=np.nanmean(base_view_values), scale=3 * np.nanstd(base_view_values), size=view.known - t0 - 1)
    view.values = v2
    try:
        b1 = K.Bundle(entry, fc, b0.origin, view)
    finally:
        view.values = base_view_values
    j0 = t0 - b0.ts                       # radii at test positions 0..j0 depend on information before index t0 + 1 ... (value t0 itself is unchanged)
    for method in K.METHODS:
        prm = [K.PARAM_GRID[method][K.rule_index(b0, method)]]
        r0 = K.run_grid(b0, method, prm, K.STEP_GRID)[0]
        r1 = K.run_grid(b1, method, prm, K.STEP_GRID)[0]
        worst5 = max(worst5, float(np.abs(r0[..., : j0 + 1] - r1[..., : j0 + 1]).max()))
        n5 += 1
        # parameter rule must not depend on later values either
        assert K.rule_index(b0, method) == K.rule_index(b1, method)
c5 = worst5 <= 1e-12 and n5 > 0
say(f"  value-level perturbation: {n5} (series, method) comparisons; max |radius change| at indices <= t0 = {worst5:.3e}")
# score/feature-level perturbation on all bundle types
worst5b = 0.0
for b0 in bundles[::5]:
    j0 = len(b0.test_s) // 2
    import copy
    b1 = copy.copy(b0)
    b1.test_s = b0.test_s.copy()
    b1.test_s[j0 + 1:] = rng.exponential(scale=5 * float(np.median(b0.init_s)) + 1.0, size=len(b0.test_s) - j0 - 1)
    b1.test_t = b0.test_t.copy()
    b1.f_spec = b0.f_spec.copy()
    b1.f_spec[b0.n0 + j0 + 1:] = rng.normal(size=(len(b0.test_s) - j0 - 1, b0.f_spec.shape[1]))
    b1.f_olcp = b0.f_olcp.copy()
    b1.f_olcp[b0.n0 + j0 + 1:] = rng.normal(size=(len(b0.test_s) - j0 - 1, b0.f_olcp.shape[1]))
    b1._states = {}
    b1.z = b0.z.copy()
    b1.z[b0.ts + j0 + 1:] = rng.normal(size=len(b0.z) - (b0.ts + j0 + 1))
    b1._med = None
    for method in K.METHODS:
        prm = [K.PARAM_GRID[method][K.rule_index(b0, method)]]
        r0 = K.run_grid(b0, method, prm, K.STEP_GRID)[0]
        r1 = K.run_grid(b1, method, prm, K.STEP_GRID)[0]
        worst5b = max(worst5b, float(np.abs(r0[..., : j0 + 1] - r1[..., : j0 + 1]).max()))
c5 &= worst5b <= 1e-12
say(f"  score/feature-level perturbation on {len(bundles[::5])} bundles x 5 methods: max |radius change| at indices <= t0 = {worst5b:.3e}")
say("CHECK 5: " + ("PASS" if c5 else "FAIL"))

# ---------------------------------------------------------------- check 6
say("\nCHECK 6: agreement with the authors' MIT-licensed ResCP code on WB_COPPER_M (development origin 1), by TRANSCRIPTION of their formulas into this test.")
RES = K.STUDY / "external" / "rescp"
head = (RES / ".git" / "refs" / "heads" / "main").read_text().strip()
say(f"  repository: {RES} ; origin RobertoNeglia/reservoir-conformal-prediction (from .git/logs/HEAD) ; commit {head} ; licence file: " + (RES / "LICENSE").read_text().splitlines()[0])
try:
    out = subprocess.run([sys.executable, "-I", "-c", "import torch, pytorch_lightning, tsl"], capture_output=True, text=True, timeout=60)
    say("  import test in isolated mode (python -I) of the modules their sampler needs: " + (out.stderr.strip().splitlines()[-1] if out.returncode else "ok"))
except Exception as exc:  # noqa: BLE001
    say(f"  isolated import test could not run: {exc}")
say("  Normal-mode check of the packages their sampler file imports (no import of their code): " + "; ".join(
    f"{m}: {'present' if subprocess.run([sys.executable, '-c', 'import ' + m], capture_output=True).returncode == 0 else 'MISSING'}"
    for m in ("torch", "pytorch_lightning", "tsl")))
say("  pytorch_lightning and tsl are not installed and were not installed; their sampler module cannot be imported. THIS IS A TRANSCRIPTION CHECK, NOT AN IMPORT.")
say("  Transcribed (source line numbers in reservoir_conformal_prediction/src):")
say("    torch_reservoir_computing/reservoir.py lines 132-136 and 154-155 (state update): state_before_tanh = W_internal @ previous_state + W_input @ current_input; state = tanh(state_before_tanh) (leak None, noise 0)")
say("    reservoir_conformal_residual_sampler.py lines 711-712 (state normalisation): X = X / norm(X, axis=1)")
say("    reservoir_conformal_residual_sampler.py lines 100-101 and 136 (class ConformalResidualSampler, cosine, no decay) and lines 828-830 (numpy class): unnorm = cal_states @ test_state.T; weights = softmax(unnorm / T)")
entry6 = next(e for e in K.series_table() if e["name"] == "WB_COPPER_M")
view6 = K.View(entry6, "dev", (1,))
b6 = K.Bundle(entry6, "arima", 1, view6)
w_in, W = K.reservoir_matrices(K.RES_SEED)


def their_states(z, w_in, W):
    """transcription of reservoir.py 132-136 / 154-155 (their row t includes input t)."""
    prev = np.zeros(K.N_RES)
    out = np.empty((len(z), K.N_RES))
    for t in range(len(z)):
        prev = np.tanh(W @ prev + w_in * z[t])
        out[t] = prev
    return out


theirs = their_states(b6.z, w_in, W)
ours = K.reservoir_states(b6.z)
d_states = float(np.abs(ours[1:] - theirs[:-1]).max())
say(f"  (a) reservoir update with identical w_in and W: max |our state[t] - their state[t-1]| = {d_states:.3e} (ours is indexed one step earlier by design: state at t is built from inputs up to t-1; theirs includes the input at t)")
S_ours = b6.states()
S_theirs = theirs[b6.tr - 1: b6.te - 1]                    # their rows holding inputs up to t-1, for indices tr..te-1
S_theirs = S_theirs / np.linalg.norm(S_theirs, axis=1, keepdims=True)   # their line 712
d_norm = float(np.abs(S_ours - S_theirs).max())
say(f"  (b) normalised states, identical: max |diff| = {d_norm:.3e}")
base_fn, raw_fn = K.rescp_fns(b6)
worstw, nvec = 0.0, 0
for tau in K.TAU_GRID:
    for j in range(len(b6.test_s)):
        end = b6.n0 + j
        raw = raw_fn(base_fn(end), tau)
        w_ours = raw / raw.sum()
        w_theirs = softmax((S_theirs[:end] @ S_theirs[end]).flatten() / tau, axis=0)    # their lines 828-830, T = tau
        worstw = max(worstw, float(np.abs(w_ours - w_theirs).max()))
        nvec += 1
c6 = d_states <= 1e-8 and d_norm <= 1e-8 and worstw <= 1e-8
say(f"  (c) weights, identical normalised states: {nvec} weight vectors (5 tau x {len(b6.test_s)} test steps); max |our weight - their softmax weight| = {worstw:.3e}  (required <= 1e-8)")
say("  Differences in definition found by reading their source (reported, not tuned away): their sampler draws residuals by multinomial sampling from the weights and takes quantiles of the sample, ours takes the weighted finite-sample rank; "
    "their reservoir defaults are sparse with Bernoulli +-1 input weights and leak/density options, ours is dense uniform(-1,1) with no leak (rule file, section 5); their calibration set is fixed with optional linear or exponential decay (ours: growing pool, no decay); "
    "their states include the current input. None of these is a disagreement about the weight function; each is a difference in procedure that section 8 of the rule file already says this check does not cover.")
say("  Their torch code runs in float32; the transcription runs in float64.")
say("CHECK 6: " + ("PASS (transcription, not import)" if c6 else "FAIL"))

say(f"\nSUMMARY: check1 {'PASS' if c1 else 'FAIL'}, check2 {'PASS' if c2 else 'FAIL'}, check3 {'PASS' if c3 else 'FAIL'}, check4 {'PASS' if c4 else 'FAIL'}, "
    f"check5 {'PASS' if c5 else 'FAIL'}, check6 {'PASS (transcription)' if c6 else 'FAIL'}, extra {'PASS' if cx else 'FAIL'}, extra2 {'PASS' if cx2 else 'FAIL'}   ({time.time() - t_start:.0f} s)")
(STUDY / "sanity_output.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
sys.exit(0 if (c1 and c2 and c3 and c4 and c5 and c6 and cx and cx2) else 1)
