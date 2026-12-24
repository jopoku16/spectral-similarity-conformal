"""Unit checks of engine.py against A's released functions (frozen rules F4, 'unit check').

Run: python scripts/unit_checks.py
Writes outputs/unit_checks.txt.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import engine as E
from simulation_study import SimulationConfig, aci_intervals
from benchmark_rolling_origin import agaci_ewa_bounds
from benchmark_rolling_origin_v2 import fixed_spectral_aci, scaled_aci, ALPHA
from revision_simulation_new import oracle_aci

lines = []
rng = np.random.default_rng(12345)
worst = {}
TOLMODE = 0.0  # released behaviour for comparisons with released functions
E.set_rank_tol(TOLMODE)


def upd(k, v):
    worst[k] = max(worst.get(k, 0.0), float(v))


steps = np.array([0.005, 0.02, 0.1, 0.3, 0.5])
for trial in range(8):
    n0, T = (60 if trial % 2 else 240), 150
    sc = np.abs(rng.normal(size=n0 + T)) * (1 + (np.arange(n0 + T) % 40 > 20))
    F = rng.normal(size=(n0 + T, 3)) * 0.2
    reg = (np.arange(n0 + T) // 30) % 4
    err = rng.normal(size=T)
    cfg = SimulationConfig(aci_gamma=0.0)
    for si, g in enumerate(steps):
        cfg = SimulationConfig(aci_gamma=float(g))
        rel, _ = aci_intervals(sc[:n0], sc[n0:], cfg, alpha_bounds=(0.005, 0.5))
        new, _ = E.aci_paths(sc[:n0], sc[n0:], steps)
        upd("aci", np.abs(rel - new[si]).max())
        _, rs, _ = scaled_aci(sc[:n0], sc[n0:], float(g))
        news, _ = E.scaled_paths(sc[:n0], sc[n0:], steps)
        upd("scaled", np.abs(rs - news[si]).max())
        ro = oracle_aci(sc[:n0], reg[:n0], sc[n0:], reg[n0:], float(g))
        newo, _ = E.oracle_paths(sc[:n0], reg[:n0], sc[n0:], reg[n0:], steps, rank="plain")
        upd("oracle_plain", np.abs(ro - newo[si]).max())
        for bw in (0.05, 0.3):
            kp = E.kernel_paths(sc[:n0], F[:n0], sc[n0:], F[n0:], bw, steps)
            rp = fixed_spectral_aci(sc[:n0], F[:n0], sc[n0:], F[n0:], bw, float(g), corrected=False)
            rc = fixed_spectral_aci(sc[:n0], F[:n0], sc[n0:], F[n0:], bw, float(g), corrected=True)
            upd("kernel_plain", np.abs(rp - kp["plain"]["radii"][si]).max())
            upd("kernel_rc", np.abs(rc - kp["rc"]["radii"][si]).max())
    # equal-weight corrected rank = ACI exactly (main analysis uses the tie-safe rank)
    E.set_rank_tol(1e-9)
    kp = E.kernel_paths(sc[:n0], F[:n0], sc[n0:], F[n0:], np.inf, steps)
    newa, _ = E.aci_paths(sc[:n0], sc[n0:], steps)
    upd("rc_inf_bandwidth_vs_aci", np.abs(kp["rc"]["radii"] - newa).max())
    newo, _ = E.oracle_paths(sc[:n0], reg[:n0], sc[n0:], reg[n0:], steps, rank="rc")
    # corrected oracle with one regime must equal ACI
    new1, _ = E.oracle_paths(sc[:n0], np.zeros(n0, int), sc[n0:], np.zeros(T, int), steps, rank="rc")
    upd("oracle_rc_single_regime_vs_aci", np.abs(new1 - newa).max())
    E.set_rank_tol(0.0)
    lo, up = agaci_ewa_bounds(sc[:n0], sc[n0:], err, ALPHA)
    nl, nu = E.agaci_paths(sc[:n0], sc[n0:], err, E.AGACI5)
    upd("agaci", max(np.abs(lo - nl).max(), np.abs(up - nu).max()))

E.set_rank_tol(1e-9)
# float-tie stress: corrected rank at integer boundaries
for n in range(5, 400):
    for a in (0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 0.1 + 1e-17):
        init = np.sort(rng.normal(size=n))
        kp = E.kernel_paths(init, np.zeros((n, 1)), np.array([0.0]), np.zeros((1, 1)), np.inf, np.array([0.0]), alpha0=a)
        aci = init[min(int(np.ceil((n + 1) * (1 - a))), n) - 1]
        upd("tie_stress_rc_vs_aci", abs(kp["rc"]["radii"][0, 0] - aci))

for k, v in worst.items():
    lines.append(f"{k}: max abs difference {v:.3e}")
ok = all(v <= 1e-12 for v in worst.values())
lines.append("ALL WITHIN 1e-12" if ok else "SOME CHECK EXCEEDS 1e-12")
text = "\n".join(lines)
print(text)
Path(__file__).resolve().parents[1].joinpath("outputs", "unit_checks.txt").write_text(text + "\n", encoding="utf-8")
