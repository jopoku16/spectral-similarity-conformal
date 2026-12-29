"""Guard gate (rule B4 of the new-series rule file). Compares the guard run (first run's nine series through the copied scripts,
folder guard_run) with the first run's saved outputs. Writes guard_run/GUARD_PASS.json on success.
    python scripts/guard_compare.py
Tolerance: absolute 1e-12 on every numeric column (timing column 'seconds' excepted), equal text columns, equal row sets;
ARIMA forecasts equal to 1e-12; the F4 guard text must say GUARD PASSED."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT.parent / "outputs"
G = ROOT / "guard_run"
TOL = 1e-12
lines, ok = [], True

def cmp_csv(name, keys):
    global ok
    a = pd.read_csv(FIRST / name); b = pd.read_csv(G / name)
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    if not same_shape:
        lines.append(f"{name}: SHAPE OR COLUMNS DIFFER {a.shape} vs {b.shape}"); ok = False; return
    a = a.sort_values(keys).reset_index(drop=True); b = b.sort_values(keys).reset_index(drop=True)
    worst, textdiff = 0.0, []
    for c in a.columns:
        if c == "seconds": continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            nan_same = np.array_equal(np.isnan(x), np.isnan(y))
            if not nan_same: textdiff.append(c + "(nan pattern)"); continue
            m = ~np.isnan(x)
            d = float(np.max(np.abs(x[m] - y[m]))) if m.any() else 0.0
            worst = max(worst, d)
        else:
            if not a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)): textdiff.append(c)
    good = worst <= TOL and not textdiff
    ok &= good
    lines.append(f"{name}: rows {len(a)}, max abs numeric difference {worst:.3e}, text/nan differences {textdiff or 'none'}  {'ok' if good else 'FAIL'}")

cmp_csv("test2_origin_results_regression.csv", ["dataset", "origin", "method", "kind", "step"])
cmp_csv("test2_origin_results_arima.csv", ["dataset", "origin", "method", "kind", "step"])
cmp_csv("test3a_origin_accuracy.csv", ["dataset", "origin", "model"])
cmp_csv("test3a_series_accuracy.csv", ["dataset", "model"])
cmp_csv("test3b_residual_description.csv", ["dataset", "origin", "forecaster"])
cmp_csv("test3a_model_selection_and_failures.csv", ["dataset", "origin"])
# ARIMA forecasts
worst, n = 0.0, 0
for p in sorted((FIRST / "arima_preds").glob("arima_*.npy")):
    q = G / "arima_preds" / p.name
    if not q.exists(): lines.append(f"missing {q.name}"); ok = False; continue
    a, b = np.load(p), np.load(q)
    if a.shape != b.shape: lines.append(f"shape differs {p.name}"); ok = False; continue
    worst = max(worst, float(np.max(np.abs(a - b)))); n += 1
n_guard = len(list((G / "arima_preds").glob("arima_*.npy")))
good = worst <= TOL and n == n_guard and n > 0
ok &= good
lines.append(f"arima_preds: {n} files compared ({n_guard} in guard run), max abs difference {worst:.3e}  {'ok' if good else 'FAIL'}")
# verdict file
va = json.load(open(FIRST / "test3a_verdict.json")); vb = json.load(open(G / "test3a_verdict.json"))
good = (va["series_above_1_10"] == vb["series_above_1_10"] and va["main_forecaster"] == vb["main_forecaster"]
        and all(abs(va["ratios"][k] - vb["ratios"][k]) <= TOL * max(1, abs(va["ratios"][k])) for k in va["ratios"]) and va["arima_origins_failed"] == vb["arima_origins_failed"])
ok &= good
lines.append(f"test3a_verdict.json: ratios, count above 1.10 ({vb['series_above_1_10']}), main forecaster ({vb['main_forecaster']}), failed origins equal: {'ok' if good else 'FAIL'}")
f4 = (G / "guard_test2.txt").read_text()
good = "GUARD PASSED" in f4
ok &= good
lines.append(f"F4 guard of Test 2 against A's saved rolling-origin files (rank tolerance 0, tolerance 1e-6): {'GUARD PASSED' if good else 'FAILED'}")
lines.append(f"GUARD {'PASSED' if ok else 'FAILED'}")
text = "\n".join(lines)
print(text)
(G / "guard_comparison.txt").write_text(text + "\n")
if ok:
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "scripts").glob("*.py"))}
    (G / "GUARD_PASS.json").write_text(json.dumps(dict(passed=True, tolerance=TOL, script_hashes=hashes), indent=1))
sys.exit(0 if ok else 1)
