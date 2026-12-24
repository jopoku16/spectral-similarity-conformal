"""Extensions X1 to X6 of EXTENSION_RULES_FIX4.md, from stored per-repetition and per-origin files only.

    python extensions/run_x1_x6.py        (from the repository folder)

Each block first reproduces stored values (guards) and stops if they differ. Outputs: extensions/x<k>_*.json and .txt.
"""
import sys; sys.dont_write_bytecode = True
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
HERE = Path(__file__).resolve().parent; R = HERE.parents[1]; O = R / 'outputs'
RULES = (HERE / 'EXTENSION_RULES_FIX4.sha256').read_text().split()[0]
assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4.md').read_bytes()).hexdigest() == RULES, 'rule file changed'
STEPS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]; PID = [0.025, 0.05, 0.1, 0.2, 0.4]
DES = ['1', '1b', '3', '2', '4', '5', '6a', '6b']; I02 = STEPS.index(0.02)
J = lambda p: json.load(open(p, encoding='utf-8'))
A = {d: J(O / f'test1_analysis_{d}.json') for d in DES}
SEL = {d: J(O / f'selected_steps_{d}.json') for d in DES}


def load(d, tag='eval'):
    z = dict(np.load(O / f'metrics_{d}_{tag}.npz'))
    if d == '2' and tag == 'eval':
        e = np.load(O / 'metrics_2_eval_ext.npz'); z = {k: np.concatenate([z[k], e[k]]) for k in z}
    return z
Z = {d: load(d) for d in DES}
RD = lambda z, v: np.nanmean(np.abs(z[f'BIN:{v}'] - 0.9), axis=2)          # [repetitions, steps]


def ms(x, zq=1.96):
    x = np.asarray(x, float); m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x)); return dict(mean=float(m), se=float(se), lo=float(m - zq * se), hi=float(m + zq * se), n=int(len(x)))


def close(a, b, tol=1e-10): assert abs(a - b) <= tol, (a, b)


def sidx(d, v):
    s = A[d]['selected'].get(v)
    if v == 'pid': return PID.index(s)
    return 0 if s is None else STEPS.index(s)


def dump(name, obj, lines):
    obj = dict(extension_rules_sha256=RULES, **obj)
    (HERE / f'{name}.json').write_text(json.dumps(obj, indent=1)); (HERE / f'{name}.txt').write_text('\n'.join([f'{name}; rules sha256 {RULES}'] + lines) + '\n'); print('\n'.join(lines))

# ---------------- X1
out, L = {}, []
for d in ('1', '1b', '3', '2'):
    z = Z[d]; ra = RD(z, 'aci'); out[d] = {}
    for rk in ('spec_rc', 'spec_plain'):
        rs = RD(z, rk)[:, I02]; rows = []
        for i, s in enumerate(STEPS):
            q = ms(ra[:, i] - rs); dm = z[f'IS:{rk}'][:, I02] - z['IS:aci'][:, i]; b = z['IS:aci'][:, i].mean()
            q.update(step=s, aci_regdev=float(ra[:, i].mean()), d_match=float(100 * dm.mean() / b), d_match_se=float(100 * dm.std(ddof=1) / np.sqrt(len(dm)) / b)); rows.append(q)
        a_ = next((r for r in rows if r['mean'] <= 0), None); b_ = next((r for r in rows if r['hi'] <= 0), None)
        st = A[d]['reading1_' + rk]; close(st['spectral_regdev_at_0_02'], rs.mean()); assert st['smallest_matching_aci_step'] == (a_['step'] if a_ else None), (d, rk)
        best = min(rows, key=lambda r: r['aci_regdev'])
        out[d][rk] = dict(spectral_regdev_at_0_02=float(rs.mean()), spectral_regdev_se=ms(rs)['se'], reading1_step=a_['step'] if a_ else None, clear_step=b_['step'] if b_ else None, lowest_aci_step=best['step'], rows=rows)
        L.append(f'Simulation {d}, {rk}: spectral regime deviation at 0.02 = {rs.mean():.4f}; Reading 1 step (mean no larger) = {a_["step"] if a_ else "none"}; smallest step with 95% upper limit at most 0 = {b_["step"] if b_ else "none"}')
        for r in rows:
            L.append(f'   ACI step {r["step"]:<5}: ACI regdev {r["aci_regdev"]:.4f}; ACI minus spectral(0.02) {r["mean"]:+.5f} (se {r["se"]:.5f}) [{r["lo"]:+.5f}, {r["hi"]:+.5f}]; d_match {r["d_match"]:+.3f}% (se {r["d_match_se"]:.3f}) [{r["d_match"]-1.96*r["d_match_se"]:+.3f}, {r["d_match"]+1.96*r["d_match_se"]:+.3f}]')
dump('x1_reading1_uncertainty', dict(designs=out), L)

# ---------------- X2
out, L = {}, []
for d in ('1', '1b', '3'):
    zd = load(d, 'dev'); z = Z[d]; pick = {v: int(np.argmin(RD(zd, v).mean(axis=0))) for v in ('aci', 'spec_rc', 'spec_plain')}
    stored = SEL[d]['selected_regdev']; out[d] = dict(steps={v: STEPS[i] for v, i in pick.items()}, stored_ten_step_selection={v: stored[v] for v in pick})
    for rk in ('spec_rc', 'spec_plain'):
        x = RD(z, rk)[:, pick[rk]] - RD(z, 'aci')[:, pick['aci']]; q = ms(x); q98 = ms(x, 2.3940)
        out[d][rk] = dict(diff=q, lo9833=q98['lo'], hi9833=q98['hi'], spectral_mean=float(RD(z, rk)[:, pick[rk]].mean()), aci_mean=float(RD(z, 'aci')[:, pick['aci']].mean()))
        L.append(f'Simulation {d}, {rk}: steps chosen on development repetitions for lowest regime deviation: ACI {STEPS[pick["aci"]]}, spectral {STEPS[pick[rk]]} (stored ten-step selection: ACI {stored["aci"]}, spectral {stored[rk]}); evaluation: spectral {out[d][rk]["spectral_mean"]:.4f}, ACI {out[d][rk]["aci_mean"]:.4f}, difference {q["mean"]:+.5f} (se {q["se"]:.5f}), 95% [{q["lo"]:+.5f}, {q["hi"]:+.5f}], 98.33% [{q98["lo"]:+.5f}, {q98["hi"]:+.5f}]')
dump('x2_best_step_regdev', dict(designs=out), L)

# ---------------- X3
out, L = {}, []
PAIRS = [('spec_rc', 'aci'), ('pid', 'spec_rc'), ('scaled', 'spec_rc'), ('rec_rc', 'spec_rc'), ('pid', 'spec_plain'), ('scaled', 'spec_plain'), ('rec_rc', 'spec_plain'), ('spec_plain', 'aci')]
for d in DES:
    z = Z[d]; ts = A[d]['table_selected']; per = {}
    for v in ts:
        x = RD(z, v)[:, sidx(d, v)]; q = ms(x); close(q['mean'], ts[v]['REGDEV']); per[v] = q
    pairs = {}
    for a_, b_ in PAIRS:
        pairs[f'{a_} minus {b_}'] = ms(RD(z, a_)[:, sidx(d, a_)] - RD(z, b_)[:, sidx(d, b_)])
    g = A[d]['guard']; close(pairs['spec_rc minus aci']['mean'], g['mean']); close(pairs['spec_rc minus aci']['se'], g['se'])
    common = {v: [dict(step=s, **ms(RD(z, v)[:, i])) for i, s in enumerate(STEPS)] for v in ('aci', 'spec_rc', 'spec_plain')}
    for i, r in enumerate(A[d]['reading2']['spec_rc']): close(common['aci'][i]['mean'], r['aci_regdev']); close(common['spec_rc'][i]['mean'], r['spec_regdev'])
    out[d] = dict(selected=per, pairs=pairs, common=common)
    L.append(f'Simulation {d}, selected steps, deviation (se): ' + '; '.join(f'{v} {q["mean"]:.4f} ({q["se"]:.4f})' for v, q in per.items()))
    L += [f'   {k}: {q["mean"]:+.5f} (se {q["se"]:.5f}) [{q["lo"]:+.5f}, {q["hi"]:+.5f}]' for k, q in pairs.items()]
    L.append('   largest standard error of a mean at a common step: ' + ', '.join(f'{v} {max(r["se"] for r in common[v]):.5f}' for v in common))
dump('x3_regdev_se', dict(designs=out), L)

# ---------------- X4
out, L = {}, []
for d in ('1b', '3', '4', '6a', '6b'):
    z = Z[d]; ts = A[d]['table_selected']; per = {}
    for v in ts:
        q = ms(z[f'CCE:{v}'][:, sidx(d, v)]); close(q['mean'], ts[v]['CCE']); per[v] = q
    pairs = {f'{v} minus aci': ms(z[f'CCE:{v}'][:, sidx(d, v)] - z['CCE:aci'][:, sidx(d, 'aci')]) for v in ('spec_rc', 'spec_plain', 'pid', 'scaled', 'rec_rc')}
    out[d] = dict(selected=per, pairs=pairs)
    L.append(f'Simulation {d}, conditional coverage error at selected steps (se): ' + '; '.join(f'{v} {q["mean"]:.4f} ({q["se"]:.4f})' for v, q in per.items()))
    L += [f'   {k}: {q["mean"]:+.5f} (se {q["se"]:.5f}) [{q["lo"]:+.5f}, {q["hi"]:+.5f}]' for k, q in pairs.items()]
dump('x4_cce', dict(designs=out), L)

# ---------------- X5
out, L = {}, []
SHORT = ['Nile flow', 'U.S. real GDP', 'Sunspots']
for fc in ('arima', 'regression'):
    df = pd.read_csv(O / f'test2_origin_results_{fc}.csv'); df = df[df.kind == 'sel_small'].assign(ace=lambda t: (t.coverage - 0.9).abs())
    T9 = J(O / f'test2_analysis_{fc}.json')['smaller-step tie-break']; out[fc] = {}
    W = {m: df[df.method == m].set_index(['dataset', 'origin']) for m in ('aci', 'spec_rc', 'rec_rc')}
    for key, x, y in (('R3', 'spec_rc', 'aci'), ('R1', 'rec_rc', 'aci'), ('R2', 'rec_rc', 'spec_rc')):
        for sub in ('nine', 'six', 'cap_below_10pc'):
            keep = W[x].index.intersection(W[y].index)
            if sub == 'six': keep = keep[~keep.get_level_values(0).isin(SHORT)]
            if sub == 'cap_below_10pc':
                for m in (x, y):
                    if m != 'aci': keep = keep.intersection(W[m].index[W[m].cap_share < 0.10])
            dd = (W[x].loc[keep, ['ace', 'normalized_interval_score']] - W[y].loc[keep, ['ace', 'normalized_interval_score']]).groupby(level=0).mean()
            st = T9[sub][key]['stats']; c, n = ms(dd.ace.to_numpy()), ms(dd.normalized_interval_score.to_numpy())
            close(c['mean'], st['d_cov']); close(n['mean'], st['d_nis']); assert c['n'] == st['n_series'] and len(keep) == st['n_origins']
            out[fc][f'{key} {sub}'] = dict(cov=c, nis=n, n_series=c['n'], n_origins=int(len(keep)))
            L.append(f'{fc}, {key}, {sub} ({c["n"]} series, {len(keep)} origins): coverage error {c["mean"]:+.4f} (se {c["se"]:.4f}); score {n["mean"]:+.3f} (se {n["se"]:.3f})')
dump('x5_nine_series_se', dict(forecasters=out), L)

# ---------------- X6
rows = []
for d in DES:
    for lab, m in (('main', A[d]['main']), ('plain', A[d]['sensitivity']['plain_rank']), ('joint', A[d]['sensitivity']['joint_bandwidth_step']), ('labels', A[d]['sensitivity']['regdev_selected_steps'])):
        rows.append(dict(design=d, analysis=lab, d=m['dA'], se=m['seA'], t=(m['dA'] + 1) / m['seA']))
out, L = {}, []
for name, sub in (('24 rows of Table 3', [r for r in rows if r['analysis'] != 'labels']), ('32 rows with the label-based check', rows)):
    k = len(sub); zq = float(norm.ppf(1 - 0.05 / (2 * k))); lows = [dict(r, lower=r['d'] - zq * r['se']) for r in sub]
    worst = min(lows, key=lambda r: r['lower']); fail = [f"{r['design']} {r['analysis']}" for r in lows if r['lower'] <= -1]
    out[name] = dict(k=k, z=zq, smallest_lower_limit=worst['lower'], smallest_row=f"{worst['design']} {worst['analysis']}", smallest_t=min(r['t'] for r in sub), rows_at_or_below_minus_one=fail, rows=lows)
    L.append(f'{name}: Bonferroni z = {zq:.4f}; smallest lower limit {worst["lower"]:+.3f}% (Simulation {worst["design"]}, {worst["analysis"]}); smallest (d+1)/se = {min(r["t"] for r in sub):.2f}; rows at or below -1%: {fail or "none"}')
dump('x6_simultaneous_bound', out, L)
