"""Differential test of the Conformal PID implementation against the public reference code.

The reference file ``core/methods.py`` of github.com/aangelopoulos/conformal-time-series
(MIT licence) is not copied into this release.  Download it, then run

    python check_pid_against_reference.py path/to/methods.py

The test feeds the same score sequence to the reference ``quantile_integrator_log``
(quantile tracker plus tangent integrator, no scorecaster) and to
``conformal_pid`` configured to mimic it (zero start, integrator lag of one
step, no clipping), and reports the largest difference between the two radius
paths.  It also writes ``results/pid_reference_check.txt``.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np

from benchmark_rolling_origin_v2 import ALPHA, PID_LR, conformal_pid
from simulation_study import RESULTS


def load_reference(path: str):
    spec = importlib.util.spec_from_file_location("pid_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(path: str) -> None:
    np.seterr(all="ignore")
    warnings.simplefilter("ignore")
    reference = load_reference(path)
    lines = []
    worst = 0.0
    for seed, n, shift in [(1, 600, 0.0), (2, 900, 1.0), (3, 400, -0.5)]:
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        scale = 1.0 + 0.5 * np.sin(2 * np.pi * t / 50) + shift * (t > n // 2)
        scores = np.abs(rng.normal(size=n)) * np.abs(scale)
        csat, ki = 0.5, float(scores.max())
        out = reference.quantile_integrator_log(scores, ALPHA, PID_LR, csat, ki, 1, 100)
        q_ref = np.asarray(out["q"])
        _, radii, _ = conformal_pid(
            np.array([]), scores, 1, False, PID_LR, q0=0.0, k_i=ki, c_sat=csat, lag=1, clip=False
        )
        finite = np.isfinite(q_ref) & np.isfinite(radii)
        same_inf = np.array_equal(np.isinf(q_ref), np.isinf(radii))
        diff = float(np.max(np.abs(q_ref[finite] - radii[finite])))
        worst = max(worst, diff)
        lines.append(f"seed {seed}, n {n}: max |reference - mine| = {diff:.3e}; infinite values agree: {same_inf}")
    lines.append(f"overall max difference {worst:.3e}")
    text = "\n".join(lines)
    print(text)
    (RESULTS / "pid_reference_check.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
