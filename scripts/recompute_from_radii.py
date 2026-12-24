"""Separate recomputation of the deciding numbers of Tests 1A and 1B from the saved per-test-time radii (rules section 6).

Reads outputs/sim/<design>/stream2/rep*.npz (float32 radii, signed test errors), outputs/selected_steps_<design>.json.
Writes outputs/recompute_from_radii.txt with d (reading A) and its standard error for each design, using only these files.
    python scripts/recompute_from_radii.py
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
STEPS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
lines = []
for design in ["1", "1b", "2", "3", "4", "5", "6a", "6b"]:
    sel = json.loads((OUT / f"selected_steps_{design}.json").read_text())["selected"]
    ia, isp = STEPS.index(sel["aci"]), STEPS.index(sel["spec_rc"])
    files = sorted((OUT / "sim" / design / "stream2").glob("rep*.npz"))
    a, b = [], []
    for f in files:
        z = np.load(f)
        e = np.abs(z["y_test"].astype(np.float64))
        for key, idx, store in (("aci", ia, a), ("spec_rc", isp, b)):
            r = z[key][idx].astype(np.float64)
            store.append(np.mean(2 * r + 20.0 * np.maximum(e - r, 0.0)))
    a, b = np.array(a), np.array(b)
    d = 100 * (b - a).mean() / a.mean()
    se = 100 * (b - a).std(ddof=1) / np.sqrt(len(a)) / a.mean()
    lines.append(f"design {design}: reps {len(a)}  d = {d:.3f}%  se = {se:.4f}  (selected steps aci {sel['aci']}, spectral rc {sel['spec_rc']})")
text = "\n".join(lines)
print(text)
(OUT / "recompute_from_radii.txt").write_text(text + "\n")
