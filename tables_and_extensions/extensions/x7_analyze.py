"""Extension X7: d by bandwidth, inside the grid (stored files) and beyond its edge (extensions/x7_runs).

    python extensions/x7_analyze.py        (from the repository folder; after x7_run_bandwidths.py has run for all designs)
"""
import sys; sys.dont_write_bytecode = True
import hashlib, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; O = R / 'outputs'; X = HERE / 'x7_runs'
RULES = (HERE / 'EXTENSION_RULES_FIX4.sha256').read_text().split()[0]
assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4.md').read_bytes()).hexdigest() == RULES, 'rule file changed'
STEPS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
DES = ['1', '1b', '3', '2', '4', '5', '6a', '6b']
GRID = {d: (0.04, 0.06, 0.08, 0.12, 0.18, 0.25) if d == '2' else (0.12, 0.18, 0.25, 0.35) for d in DES}
NEW = {d: (0.35, 0.50, 0.70, 1.00, 1.40, 2.00) if d == '2' else (0.50, 0.70, 1.00, 1.40, 2.00) for d in DES}
ZQ = {d: 2.3940 if d in ('1', '1b', '3', '2') else 1.96 for d in DES}
J = lambda p: json.load(open(p, encoding='utf-8'))


def stored(d, tag):
    z = dict(np.load(O / f'metrics_{d}_{tag}.npz'))
    if d == '2' and tag == 'eval':
        e = np.load(O / 'metrics_2_eval_ext.npz'); z = {k: np.concatenate([z[k], e[k]]) for k in z}
    return z


out, L = {}, []
for d in DES:
    A = J(O / f'test1_analysis_{d}.json'); S = J(O / f'selected_steps_{d}.json')
    assert not S['extended_grid']
    sd, se_ = stored(d, 'dev'), stored(d, 'eval'); nd, ne = dict(np.load(X / f'x7_{d}_dev.npz')), dict(np.load(X / f'x7_{d}_eval.npz'))
    # guards on the new runs: same series, same ACI, and infinite bandwidth equals ACI
    g1 = float(max(np.abs(nd['IS:aci'] - sd['IS:aci']).max(), np.abs(ne['IS:aci'] - se_['IS:aci']).max())); assert g1 == 0.0, g1
    g2 = float(max(np.abs(nd['IS:spec_rc@inf'] - nd['IS:aci']).max(), np.abs(ne['IS:spec_rc@inf'] - ne['IS:aci']).max())); assert g2 == 0.0, g2
    ia = STEPS.index(A['selected']['aci']); base = se_['IS:aci'][:, ia]; rows = []
    for bw, dev, ev, where in [(b, sd, se_, 'grid') for b in GRID[d]] + [(b, nd, ne, 'beyond') for b in NEW[d]]:
        k = f'IS:spec_rc@{bw}'; dm = dev[k].mean(axis=0)[:10]; i = int(np.argmin(dm)); x = ev[k][:, i] - base
        e, s = 100 * x.mean() / base.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x)) / base.mean()
        rows.append(dict(bandwidth=bw, where=where, step=STEPS[i], dev_score=float(dm[i]), d=float(e), se=float(s), lo=float(e - ZQ[d] * s), hi=float(e + ZQ[d] * s), coverage=float(ev[f'COV:spec_rc@{bw}'][:, i].mean()), width=float(ev[f'WID:spec_rc@{bw}'][:, i].mean())))
    gj = min((r for r in rows if r['where'] == 'grid'), key=lambda r: (r['dev_score'], r['bandwidth'])); sj = S['selected_joint']['spec_rc']; m = A['sensitivity']['joint_bandwidth_step']
    assert (gj['bandwidth'], gj['step']) == (sj['bandwidth'], sj['step']) and abs(gj['d'] - m['dA']) < 1e-10 and abs(gj['se'] - m['seA']) < 1e-10, (d, gj, sj, m)
    ej = min(rows, key=lambda r: (r['dev_score'], r['bandwidth']))
    out[d] = dict(aci_step=STEPS[ia], level_z=ZQ[d], rows=rows, joint_in_grid=gj, joint_extended=ej, guard_aci_max_abs_diff=g1, guard_infinite_bandwidth_max_abs_diff=g2, repetitions=int(len(base)),
                  smallest_lower_limit=min(r['lo'] for r in rows), any_interval_at_or_below_minus_one=[r['bandwidth'] for r in rows if r['lo'] <= -1])
    L.append(f'Simulation {d} ({len(base)} repetitions; ACI step {STEPS[ia]}; interval z = {ZQ[d]}); guards: ACI identical to the stored run, infinite bandwidth identical to ACI')
    for r in rows:
        L.append(f'   bandwidth {r["bandwidth"]:<4} ({r["where"]:6s}): step {r["step"]:<5}  d {r["d"]:+.3f}% (se {r["se"]:.3f})  [{r["lo"]:+.3f}, {r["hi"]:+.3f}]   development score {r["dev_score"]:.4f}')
    L.append(f'   joint choice in the grid: bandwidth {gj["bandwidth"]}, step {gj["step"]}, d {gj["d"]:+.3f}%; extended joint choice: bandwidth {ej["bandwidth"]}, step {ej["step"]}, d {ej["d"]:+.3f}% (se {ej["se"]:.3f}) [{ej["lo"]:+.3f}, {ej["hi"]:+.3f}]')
    L.append(f'   smallest lower limit over all bandwidths {out[d]["smallest_lower_limit"]:+.3f}%; bandwidths with an interval at or below -1%: {out[d]["any_interval_at_or_below_minus_one"] or "none"}')
allrows = [(d, r) for d in DES for r in out[d]['rows']]
L.append(f'All designs: {len(allrows)} bandwidth rows; smallest lower limit {min(r["lo"] for d, r in allrows):+.3f}%; smallest estimate {min(r["d"] for d, r in allrows):+.3f}%')
(HERE / 'x7_bandwidth_profile.json').write_text(json.dumps(dict(extension_rules_sha256=RULES, designs=out), indent=1)); (HERE / 'x7_bandwidth_profile.txt').write_text('\n'.join([f'x7_bandwidth_profile; rules sha256 {RULES}'] + L) + '\n'); print('\n'.join(L))
