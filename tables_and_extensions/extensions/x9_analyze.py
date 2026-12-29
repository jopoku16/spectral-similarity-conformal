"""Extension X9: the plain rank alone (plain-rank ACI against ACI), and spectral ACI with the plain rank against
plain-rank ACI, like for like, at every bandwidth of X8.

Rules: the extension rule file of X9.     python extensions/x9_analyze.py   (after x8_analyze.py and the X9 runs)
"""
import sys; sys.dont_write_bytecode = True
import hashlib, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; O = R / 'outputs'
RULES = (HERE / 'EXTENSION_RULES_FIX4_X9.sha256').read_text().split()[0]
assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4_X9.md').read_bytes()).hexdigest() == RULES, 'rule file changed'
STEPS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
DES = ['1', '1b', '3', '2', '4', '5', '6a', '6b']
PREVIEW = [x.split('=')[1].split(',') for x in sys.argv if x.startswith('--designs=')]   # a preview of some designs while the other runs finish; writes *_preview.txt only
ALL = list(DES)
if PREVIEW: DES = PREVIEW[0]
ZQ = {d: 2.3940 if d in ('1', '1b', '3', '2') else 1.96 for d in ALL}
J = lambda p: json.load(open(p, encoding='utf-8'))
X8 = J(HERE / ('x8_plain_rank_bandwidth_preview.json' if PREVIEW else 'x8_plain_rank_bandwidth.json'))['designs']


def stored(d, tag):
    z = dict(np.load(O / f'metrics_{d}_{tag}.npz'))
    if d == '2' and tag == 'eval':
        e = np.load(O / 'metrics_2_eval_ext.npz'); z = {k: np.concatenate([z[k], e[k]]) for k in z}
    return z


def pct(x, base, zq):
    e, s = 100 * x.mean() / base.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x)) / base.mean(); return dict(d=float(e), se=float(s), lo=float(e - zq * s), hi=float(e + zq * s))


out, L = {}, []
for d in DES:
    A = J(O / f'test1_analysis_{d}.json'); sd, se_ = stored(d, 'dev'), stored(d, 'eval')
    nd, ne = dict(np.load(HERE / 'x9_runs' / f'x9_{d}_dev.npz')), dict(np.load(HERE / 'x9_runs' / f'x9_{d}_eval.npz'))
    have8 = (HERE / 'x8_runs' / f'x8_{d}_eval.npz').exists(); assert have8 or PREVIEW
    xe = dict(np.load(HERE / 'x8_runs' / f'x8_{d}_eval.npz')) if have8 else {}
    g = float(max(np.abs(nd['IS:aci'] - sd['IS:aci']).max(), np.abs(ne['IS:aci'] - se_['IS:aci']).max())); assert g == 0.0, g
    ia = STEPS.index(A['selected']['aci']); aci = se_['IS:aci'][:, ia]
    ip = int(np.argmin(nd['IS:aci_plain'].mean(axis=0)[:10])); pa = ne['IS:aci_plain'][:, ip]
    rank = pct(pa - aci, aci, ZQ[d]); rank.update(step=STEPS[ip], coverage=float(ne['COV:aci_plain'][:, ip].mean()), width=float(ne['WID:aci_plain'][:, ip].mean()), aci_coverage=float(se_['COV:aci'][:, ia].mean()), aci_width=float(se_['WID:aci'][:, ia].mean()))
    rows = []
    for r in X8[d]['rows']:
        ev = se_ if r['where'] == 'grid' else xe; x = ev[f'IS:spec_plain@{r["bandwidth"]}'][:, STEPS.index(r['step'])]
        chk = pct(x - aci, aci, ZQ[d]); assert abs(chk['d'] - r['d']) < 1e-10, (d, r['bandwidth'])          # the X8 value, recomputed
        q = pct(x - pa, pa, ZQ[d]); q.update(bandwidth=r['bandwidth'], where=r['where'], step=r['step'], d_x8=r['d']); rows.append(q)
    isv = STEPS.index(A['selected']['spec_plain']); v = pct(se_['IS:spec_plain'][:, isv] - pa, pa, ZQ[d]); v.update(step=STEPS[isv])
    chk = pct(se_['IS:spec_plain'][:, isv] - aci, aci, ZQ[d]); assert abs(chk['d'] - A['sensitivity']['plain_rank']['dA']) < 1e-10
    jg = next(q for q in rows if q['bandwidth'] == X8[d]['joint_in_grid']['bandwidth']); je = next(q for q in rows if q['bandwidth'] == X8[d]['joint_extended']['bandwidth'])
    out[d] = dict(aci_step=STEPS[ia], level_z=ZQ[d], rank_alone=rank, validation_bandwidth_row=v, rows=rows, joint_in_grid=jg, joint_extended=je, repetitions=int(len(aci)),
                  smallest_lower_limit=min([q['lo'] for q in rows] + [v['lo']]), smallest_estimate=min([q['d'] for q in rows] + [v['d']]), intervals_at_or_below_minus_one=[q['bandwidth'] for q in rows if q['lo'] <= -1] + (['validation'] if v['lo'] <= -1 else []))
    L.append(f'Simulation {d} ({len(aci)} repetitions; interval z = {ZQ[d]})')
    L.append(f'   (i) the rank alone: plain-rank ACI at step {STEPS[ip]} minus ACI at step {STEPS[ia]}: d_rank {rank["d"]:+.3f}% (se {rank["se"]:.3f}) [{rank["lo"]:+.3f}, {rank["hi"]:+.3f}]; coverage {rank["coverage"]:.4f} against {rank["aci_coverage"]:.4f}; width {rank["width"]:.4f} against {rank["aci_width"]:.4f}')
    L.append(f'   (ii) spectral ACI with the plain rank minus plain-rank ACI: validation bandwidth (step {v["step"]}): d_pp {v["d"]:+.3f}% (se {v["se"]:.3f}) [{v["lo"]:+.3f}, {v["hi"]:+.3f}]')
    for q in rows:
        L.append(f'       bandwidth {q["bandwidth"]:<4} ({q["where"]:6s}), step {q["step"]:<5}: d_pp {q["d"]:+.3f}% (se {q["se"]:.3f}) [{q["lo"]:+.3f}, {q["hi"]:+.3f}]    (against ACI with the finite-sample rank, X8: {q["d_x8"]:+.3f}%)')
    L.append(f'       plain-rank joint choice in the grid (bandwidth {jg["bandwidth"]}): d_pp {jg["d"]:+.3f}% [{jg["lo"]:+.3f}, {jg["hi"]:+.3f}]; over all bandwidths (bandwidth {je["bandwidth"]}): d_pp {je["d"]:+.3f}% [{je["lo"]:+.3f}, {je["hi"]:+.3f}]')
    L.append(f'       smallest lower limit {out[d]["smallest_lower_limit"]:+.3f}%; intervals at or below -1%: {out[d]["intervals_at_or_below_minus_one"] or "none"}')
allq = [(d, q) for d in DES for q in out[d]['rows'] + [out[d]['validation_bandwidth_row']]]
L.append(f'All designs: {len(allq)} like-for-like rows; smallest lower limit {min(q["lo"] for d, q in allq):+.3f}%; smallest estimate {min(q["d"] for d, q in allq):+.3f}%; rows with an interval at or below -1%: {[(d, q.get("bandwidth", "validation")) for d, q in allq if q["lo"] <= -1] or "none"}')
if PREVIEW: (HERE / 'x9_plain_rank_like_for_like_preview.txt').write_text('\n'.join(L) + '\n')
else:
    (HERE / 'x9_plain_rank_like_for_like.json').write_text(json.dumps(dict(extension_rules_sha256=RULES, designs=out), indent=1)); (HERE / 'x9_plain_rank_like_for_like.txt').write_text('\n'.join([f'x9_plain_rank_like_for_like; rules sha256 {RULES}'] + L) + '\n')
print('\n'.join(L))
