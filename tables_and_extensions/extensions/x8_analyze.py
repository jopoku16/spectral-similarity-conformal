"""Extension X8: d of spectral ACI with the plain rank by bandwidth, inside the grid (stored files) and beyond it (x8_runs).

Rules: the extension rule file of X8.

    python extensions/x8_analyze.py --grid-only     part (a) only, from stored files; writes x8_part_a_grid.txt
    python extensions/x8_analyze.py                 parts (a), (b), (c); writes x8_plain_rank_bandwidth.json and .txt
"""
import sys; sys.dont_write_bytecode = True
import hashlib, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; O = R / 'outputs'; X = HERE / 'x8_runs'
RULES = (HERE / 'EXTENSION_RULES_FIX4_X8.sha256').read_text().split()[0]
assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4_X8.md').read_bytes()).hexdigest() == RULES, 'rule file changed'
GRID_ONLY = '--grid-only' in sys.argv
STEPS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
DES = ['1', '1b', '3', '2', '4', '5', '6a', '6b']
PREVIEW = [x.split('=')[1].split(',') for x in sys.argv if x.startswith('--designs=')]   # a preview of some designs while the other runs finish; writes *_preview.txt only
ALL = list(DES)
if PREVIEW: DES = PREVIEW[0]
GRID = {d: (0.04, 0.06, 0.08, 0.12, 0.18, 0.25) if d == '2' else (0.12, 0.18, 0.25, 0.35) for d in ALL}
NEW = {d: (0.35, 0.50, 0.70, 1.00, 1.40, 2.00) if d == '2' else (0.50, 0.70, 1.00, 1.40, 2.00) for d in ALL}
GUARD = {d: 0.25 if d == '2' else 0.35 for d in ALL}
ZQ = {d: 2.3940 if d in ('1', '1b', '3', '2') else 1.96 for d in ALL}
J = lambda p: json.load(open(p, encoding='utf-8'))


def stored(d, tag):
    z = dict(np.load(O / f'metrics_{d}_{tag}.npz'))
    if d == '2' and tag == 'eval':
        e = np.load(O / 'metrics_2_eval_ext.npz'); z = {k: np.concatenate([z[k], e[k]]) for k in z}
    return z


out, L = {}, []
for d in DES:
    A = J(O / f'test1_analysis_{d}.json'); S = J(O / f'selected_steps_{d}.json'); assert not S['extended_grid']
    sd, se_ = stored(d, 'dev'), stored(d, 'eval'); ia = STEPS.index(A['selected']['aci']); base = se_['IS:aci'][:, ia]; rows = []; src = [(b, sd, se_, 'grid') for b in GRID[d]]
    if not GRID_ONLY:
        nd, ne = dict(np.load(X / f'x8_{d}_dev.npz')), dict(np.load(X / f'x8_{d}_eval.npz'))
        g1 = float(max(np.abs(nd['IS:aci'] - sd['IS:aci']).max(), np.abs(ne['IS:aci'] - se_['IS:aci']).max())); assert g1 == 0.0, g1
        k = f'IS:spec_plain@{GUARD[d]}'; g2 = float(max(np.abs(nd[k] - sd[k]).max(), np.abs(ne[k] - se_[k]).max())); assert g2 == 0.0, g2
        src += [(b, nd, ne, 'beyond') for b in NEW[d]]
    for bw, dev, ev, where in src:
        k = f'IS:spec_plain@{bw}'; dm = dev[k].mean(axis=0)[:10]; i = int(np.argmin(dm)); x = ev[k][:, i] - base
        e, s = 100 * x.mean() / base.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x)) / base.mean()
        rows.append(dict(bandwidth=bw, where=where, step=STEPS[i], dev_score=float(dm[i]), d=float(e), se=float(s), lo=float(e - ZQ[d] * s), hi=float(e + ZQ[d] * s)))
    gj = min((r for r in rows if r['where'] == 'grid'), key=lambda r: (r['dev_score'], r['bandwidth'])); sj = S['selected_joint']['spec_plain']
    assert (gj['bandwidth'], gj['step']) == (sj['bandwidth'], sj['step']), (d, gj, sj)
    ej = min(rows, key=lambda r: (r['dev_score'], r['bandwidth']))
    out[d] = dict(aci_step=STEPS[ia], level_z=ZQ[d], rows=rows, joint_in_grid=gj, joint_extended=ej, repetitions=int(len(base)), smallest_lower_limit=min(r['lo'] for r in rows), smallest_estimate=min(r['d'] for r in rows),
                  intervals_at_or_below_minus_one=[r['bandwidth'] for r in rows if r['lo'] <= -1], estimates_at_or_below_minus_one=[r['bandwidth'] for r in rows if r['d'] <= -1])
    L.append(f'Simulation {d} ({len(base)} repetitions; ACI step {STEPS[ia]}, finite-sample rank; spectral ACI with the plain rank; interval z = {ZQ[d]})')
    for r in rows:
        L.append(f'   bandwidth {r["bandwidth"]:<4} ({r["where"]:6s}): step {r["step"]:<5}  d {r["d"]:+.3f}% (se {r["se"]:.3f})  [{r["lo"]:+.3f}, {r["hi"]:+.3f}]   development score {r["dev_score"]:.4f}')
    L.append(f'   plain-rank joint choice in the grid: bandwidth {gj["bandwidth"]}, step {gj["step"]}, d {gj["d"]:+.3f}% (se {gj["se"]:.3f}) [{gj["lo"]:+.3f}, {gj["hi"]:+.3f}]' + ('' if GRID_ONLY else f'; over all bandwidths: bandwidth {ej["bandwidth"]}, step {ej["step"]}, d {ej["d"]:+.3f}% (se {ej["se"]:.3f}) [{ej["lo"]:+.3f}, {ej["hi"]:+.3f}]'))
    L.append(f'   smallest lower limit {out[d]["smallest_lower_limit"]:+.3f}%; intervals at or below -1%: {out[d]["intervals_at_or_below_minus_one"] or "none"}; estimates at or below -1%: {out[d]["estimates_at_or_below_minus_one"] or "none"}')
allrows = [(d, r) for d in DES for r in out[d]['rows']]
L.append(f'All designs: {len(allrows)} rows; smallest lower limit {min(r["lo"] for d, r in allrows):+.3f}%; smallest estimate {min(r["d"] for d, r in allrows):+.3f}%; rows with an interval at or below -1%: {[(d, r["bandwidth"]) for d, r in allrows if r["lo"] <= -1] or "none"}')
name = 'x8_part_a_grid' if GRID_ONLY else 'x8_plain_rank_bandwidth'
if PREVIEW: name += '_preview'
(HERE / f'{name}.txt').write_text('\n'.join([f'{name}; rules sha256 {RULES}'] + L) + '\n')
if not GRID_ONLY: (HERE / f'{name}.json').write_text(json.dumps(dict(extension_rules_sha256=RULES, designs=out), indent=1))
if GRID_ONLY and PREVIEW: (HERE / 'x8_plain_rank_bandwidth_preview.json').write_text(json.dumps(dict(extension_rules_sha256=RULES, designs=out), indent=1))   # grid rows only, for a preview of X9
print('\n'.join(L))
