"""Build every new table (tables/*.tex) and Figure 1 from saved output files only. No number is typed here
except settings that are constants of the design. Run: python make_tables.py  (from the repository folder)."""
import sys; sys.dont_write_bytecode = True
import json, ast
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent; R = D.parent; O = R/'outputs'; N = R/'new_series'/'run'; P2 = R/'rerun_independent'/'part2'/'outputs'
T = D/'tables'; T.mkdir(exist_ok=True); SRC = {}
J = lambda p: json.load(open(p, encoding='utf-8'))
def f(x, k, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)): return '--'
    s = f'{x:+.{k}f}' if sign else f'{x:.{k}f}'
    if float(s) == 0: s = s.replace('+', '').replace('-', '')
    return s.replace('-', '$-$')
def st(x): return f'{x:g}'
def pv(x): return '$<$0.001' if x < 0.0005 else f(x, 3)
def out(name, cols, head, rows, src):
    b = ['\\begin{tabular}{%s}' % cols, '\\toprule', head + ' \\\\', '\\midrule']
    for r in rows: b.append(r if isinstance(r, str) else ' & '.join(r) + ' \\\\')
    b += ['\\bottomrule', '\\end{tabular}']
    (T/f'{name}.tex').write_text('\n'.join(b) + '\n', encoding='utf-8'); SRC[name] = src
MID = '\\midrule'
DES = ['1', '1b', '3', '2', '4', '5', '6a', '6b']; A = {d: J(O/f'test1_analysis_{d}.json') for d in DES}
XT = D/'extensions'; X1, X2, X3, X4, X5 = (J(XT/f'{n}.json') for n in ('x1_reading1_uncertainty', 'x2_best_step_regdev', 'x3_regdev_se', 'x4_cce', 'x5_nine_series_se'))
X7 = J(XT/'x7_bandwidth_profile.json')['designs'] if (XT/'x7_bandwidth_profile.json').exists() else None   # None only before extension X7 has been run
def same(a, b): assert abs(a - b) < 1e-10, (a, b)
Zdec = 2.3940; z = {d: (Zdec if d in ('1', '1b', '3', '2') else 1.96) for d in DES}
sel = {d: J(O/f'selected_steps_{d}.json') for d in DES}
def joint(d):
    import re
    t = (O/f'test1_analysis_{d}.txt').read_text(encoding='utf-8'); m = re.search(r"joint choice (\{.*?\})", t); return ast.literal_eval(m.group(1))
def rdsel(d):
    import re
    t = (O/f'test1_analysis_{d}.txt').read_text(encoding='utf-8'); m = re.search(r"regdev-selected steps aci ([\d.]+), spectral ([\d.]+)", t); return m.group(1), m.group(2)
# ---- main Table 3
rows = []
for i, d in enumerate(DES):
    a = A[d]; ts = a['table_selected']; s = a['selected']; q = z[d]
    def line(lab, step, IS, m, dev, first=False):
        e, se = m['dA'], m['seA']
        return [d if first else '', lab, f"{st(s['aci'])}, {step}", f(ts['aci']['IS'], 3) if first else '', IS, f"{f(e,2,1)} ({f(se,2)})", f"[{f(e-q*se,2,1)}, {f(e+q*se,2,1)}]", dev]
    if i: rows.append('\\addlinespace')
    rows.append(line('Main rule', st(s['spec_rc']), f(ts['spec_rc']['IS'], 3), a['main'], f(a['guard']['mean'], 4, 1), True))
    rows.append(line('Plain rank', st(s['spec_plain']), f(ts['spec_plain']['IS'], 3), a['sensitivity']['plain_rank'], f(ts['spec_plain']['REGDEV']-ts['aci']['REGDEV'], 4, 1)))
    jt = joint(d); rows.append(line('Joint', f"{st(jt['step'])}", '--', a['sensitivity']['joint_bandwidth_step'], '--'))
out('t_tuned', 'llrrrrrr', 'Sim. & Analysis & Steps & ACI score & Spectral score & $d$ (s.e.), \\% & Interval & Deviation diff.', rows, ['outputs/test1_analysis_<design>.json', 'outputs/test1_analysis_<design>.txt (joint choice)'])
# ---- supplement: fourth row, label based
rows = []
for d in DES:
    m = A[d]['sensitivity']['regdev_selected_steps']; q = z[d]; a1, s1 = rdsel(d); jt = joint(d)
    rows.append([d, f'{a1}, {s1}', f"{f(m['dA'],2,1)} ({f(m['seA'],2)})", f"[{f(m['dA']-q*m['seA'],2,1)}, {f(m['dA']+q*m['seA'],2,1)}]", st(jt['bandwidth']), st(jt['step'])])
out('s_labels', 'lrrrrr', 'Sim. & Steps (ACI, spectral) & $d$ (s.e.), \\% & Interval & Joint bandwidth & Joint step', rows, ['outputs/test1_analysis_<design>.json and .txt'])
# ---- supplement: comparators
M = [('spec_rc', 'Spectral ACI'), ('rec_rc', 'Recency ACI'), ('scaled', 'Scaled ACI'), ('pid', 'Conformal PID'), ('agaci5', 'AgACI, five experts'), ('agaci10', 'AgACI, ten experts'), ('oracle_rc', 'Oracle regime ACI'), ('spec_plain', 'Spectral ACI, plain rank'), ('rec_plain', 'Recency ACI, plain rank')]
rows = []
for k, lab in M:
    r = [lab]
    for d in DES:
        m = A[d]['main'] if k == 'spec_rc' else A[d]['paired_vs_aci_pct'].get(k)
        r.append('--' if m is None else f"{f(m['dA'],2,1)} ({f(m['seA'],2)})")
    rows.append(r)
out('s_comp', 'l' + 'r'*8, 'Method & ' + ' & '.join(DES), rows, ['outputs/test1_analysis_<design>.json, paired_vs_aci_pct'])
rows = []
for k, lab in [('aci', 'ACI')] + M + [('split', 'Split')]:
    r = [lab]
    for d in DES:
        m = A[d]['table_selected'].get(k)
        if m is not None: same(m['REGDEV'], X3['designs'][d]['selected'][k]['mean'])
        r.append('--' if m is None else f"{f(m['REGDEV'],4)} ({f(X3['designs'][d]['selected'][k]['se'],4)})")
    rows.append(r)
out('s_dev', 'l' + 'r'*8, 'Method & ' + ' & '.join(DES), rows, ['outputs/test1_analysis_<design>.json, table_selected REGDEV', 'tables_and_extensions/extensions/x3_regdev_se.json (standard errors)'])
rows = []
for k, lab in [('aci', 'ACI')] + M + [('split', 'Split')]:
    r = [lab]
    for d in DES:
        m = A[d]['table_selected'].get(k); r.append('--' if m is None else f"{f(m['COV'],3)}, {f(m['WID'],3)}")
    rows.append(r)
out('s_covwid', 'l' + 'r'*8, 'Method & ' + ' & '.join(DES), rows, ['outputs/test1_analysis_<design>.json, table_selected COV WID'])
# ---- equal steps
def eq(name, ds, key='spec_rc'):
    rows = []; 
    for i in range(12):
        r = [st(A[ds[0]]['reading2'][key][i]['step'])]
        for d in ds:
            x = A[d]['reading2'][key][i]; r += [f"{f(x['dA'],2,1)} ({f(x['seA'],2)})", f(x['aci_regdev'], 4), f(x['spec_regdev'], 4)]
        rows.append(r)
    h = ' & '.join(['\\multicolumn{3}{c}{Simulation %s}' % d for d in ds]); 
    out(name, 'r' + 'rrr'*len(ds), ' & ' + h + ' \\\\\nStep' + ' & $d$ (s.e.), \\% & ACI dev. & Spec. dev.'*len(ds), rows, ['outputs/test1_analysis_<design>.json, reading2'])
eq('s_eq_a', ['1', '1b', '3']); eq('s_eq_b', ['2', '4', '5']); eq('s_eq_c', ['6a', '6b']); eq('s_eq_plain', ['1', '1b', '3'], 'spec_plain')
# ---- second seed
rows = []
for d in ['1', '1b', '3']:
    for lab, a in (('First', A[d]), ('Second', J(P2/f'test1_analysis_{d}.json'))):
        m = a['main']; s = a['selected']
        rows.append([d if lab == 'First' else '', lab, f"{st(s['aci'])}, {st(s['spec_rc'])}", f(a['table_selected']['aci']['IS'], 3), f(a['table_selected']['spec_rc']['IS'], 3), f"{f(m['dA'],2,1)} ({f(m['seA'],2)})", f"[{f(m['dA']-Zdec*m['seA'],2,1)}, {f(m['dA']+Zdec*m['seA'],2,1)}]", f"{f(a['sensitivity']['plain_rank']['dA'],2,1)}", f"{f(a['sensitivity']['joint_bandwidth_step']['dA'],2,1)}", f(a['guard']['mean'], 4, 1)])
out('s_seed', 'llrrrrrrrr', 'Sim. & Seed & Steps & ACI score & Spectral score & $d$ (s.e.), \\% & Interval & $d$, plain & $d$, joint & Deviation diff.', rows, ['outputs/test1_analysis_<design>.json', 'rerun_independent/part2/outputs/test1_analysis_<design>.json'])
# ---- accuracy
NM = {'El Nino': 'El Ni\\~no', 'Mauna Loa CO2': 'Mauna Loa CO$_2$'}
ORDER = ['U.S. utilities', 'U.S. gasoline', 'Seattle temperature', 'German electricity', 'Mauna Loa CO2', 'Sunspots', 'El Nino', 'U.S. real GDP', 'Nile flow']
NEW = {'WB_COPPER_M': 'Copper price', 'EIA_CRUDE_STOCKS_W': 'U.S. crude oil stocks', 'ZEN_SAUGEEN_DAY': 'Saugeen River flow', 'ONS_D7BT': 'U.K. consumer prices', 'ABS_UNEMP_RATE_M': 'Australian unemployment', 'EIA_ETHANOL_PROD_W': 'U.S. ethanol production', 'WB_GOLD_M': 'Gold price', 'EIA_NATGAS_STORAGE_W': 'U.S. natural gas storage', 'EIA_REFINERY_UTIL_W': 'U.S. refinery utilization', 'ZEN_USBIRTHS_DAY': 'U.S. births', 'EIA_GASOLINE_STOCKS_W': 'U.S. gasoline stocks', 'ABS_RETAIL_TURNOVER_M': 'Australian retail turnover'}
MOD = ['regression', 'regression_nofourier', 'naive', 'seasonal_naive', 'ar_p', 'arima']
def g4(x):  # four significant digits, plain
    if x >= 1000: return f'{x:,.0f}'
    k = max(0, 3 - int(np.floor(np.log10(x)))); return f'{x:.{k}f}'
def acc(name, path, order, nm, ms, ratio=True):
    t = pd.read_csv(path).pivot(index='dataset', columns='model', values=ms); rows = []
    for s in order:
        rows.append([nm.get(s, s)] + [g4(t.loc[s, m]) for m in MOD] + ([f(t.loc[s, 'regression']/t.loc[s, 'arima'], 2)] if ratio else []))
    out(name, 'l' + 'r'*(7 if ratio else 6), 'Series & Regression & No Fourier & Naive & Seasonal naive & AR($p$) & ARIMA' + (' & Ratio' if ratio else ''), rows, [str(path.relative_to(R)).replace('\\', '/')])
acc('t_acc', O/'test3a_series_accuracy.csv', ORDER, NM, 'rmse'); acc('s_acc_mae', O/'test3a_series_accuracy.csv', ORDER, NM, 'mae')
acc('s_acc_new', N/'test3a_series_accuracy.csv', list(NEW), NEW, 'rmse'); acc('s_acc_new_mae', N/'test3a_series_accuracy.csv', list(NEW), NEW, 'mae')
# ---- residuals
def res(name, path, order, nm):
    r = pd.read_csv(path); rows = []
    for s in order:
        row = [nm.get(s, s)]
        for fc in ('regression', 'arima'):
            x = r[(r.dataset == s) & (r.forecaster == fc)]
            row += [f(x.acf1_resid.mean(), 2, 1), str((x.lb_p_resid < .05).sum()), str((x.lb_p_abs < .05).sum()), str((x.arch_p < .05).sum()), f(x.abs_ratio_test_over_cal.mean(), 2)]
        rows.append(row)
    tot = ['Origins with rejection']
    for fc in ('regression', 'arima'):
        x = r[r.forecaster == fc]; tot += ['', str((x.lb_p_resid < .05).sum()), str((x.lb_p_abs < .05).sum()), str((x.arch_p < .05).sum()), '']
    rows += [MID, tot]
    h = ' & \\multicolumn{5}{c}{Regression residuals} & \\multicolumn{5}{c}{ARIMA residuals} \\\\\nSeries' + ' & $r_1$ & LB & LB abs. & ARCH & Scale ratio'*2
    out(name, 'lrrrrr@{\\hspace{14pt}}rrrrr', h, rows, [str(path.relative_to(R)).replace('\\', '/')])
res('t_resid', O/'test3b_residual_description.csv', ORDER, NM); res('s_resid_new', N/'test3b_residual_description.csv', list(NEW), NEW)
# ---- interval comparison, nine series
C = [('R3', 'Spectral minus ACI'), ('R1', 'Recency minus ACI'), ('R2', 'Recency minus spectral')]
rows = []
for fc, lab in (('arima', 'ARIMA residuals (main analysis)'), ('regression', 'Regression residuals')):
    j = J(O/f'test2_analysis_{fc}.json')['smaller-step tie-break']
    if rows: rows.append(MID)
    rows.append('\\multicolumn{7}{l}{\\textit{%s}} \\\\' % lab)
    for k, l in C:
        for i, (sub, sl) in enumerate((('nine', 'Nine series'), ('six', 'Six long series'), ('cap_below_10pc', 'Low-cap origins'))):
            x = j[sub][k]['stats']; e = X5['forecasters'][fc][f'{k} {sub}']; same(e['cov']['mean'], x['d_cov']); same(e['nis']['mean'], x['d_nis'])
            rows.append([l if i == 0 else '', f"{sl} ({x['n_series']}, {x['n_origins']})", f"{f(x['d_cov'], 4, 1)} ({f(e['cov']['se'], 4)})", pv(x['p_cov']), f"{f(x['d_nis'], 3, 1)} ({f(e['nis']['se'], 3)})", pv(x['p_nis']), f"{x['worse_nis']} / {x['better_nis']}"])
out('t_int9', 'llrrrrr', 'Comparison & Set (series, origins) & Cov. error (s.e.) & $p$ & Score (s.e.) & $p$ & Score higher / lower', rows, ['outputs/test2_analysis_arima.json', 'outputs/test2_analysis_regression.json', 'tables_and_extensions/extensions/x5_nine_series_se.json (standard errors)'])
# ---- twelve further series
S = J(N/'replication_summary.json'); K = [('R3 spectral-ACI', 'Spectral minus ACI'), ('R1 recency-ACI', 'Recency minus ACI'), ('R2 recency-spectral', 'Recency minus spectral')]
rows = []
for fc, lab in (('arima', 'ARIMA residuals (main analysis)'), ('regression', 'Regression residuals')):
    if rows: rows.append(MID)
    rows.append('\\multicolumn{7}{l}{\\textit{%s}} \\\\' % lab); j = S[fc]['smaller-step tie-break']; a = J(N/f'test2_analysis_{fc}.json')['smaller-step tie-break']['cap_below_10pc']
    for k, l in K:
        x = j[k]; c, n = x['cov'], x['nis']
        rows.append([l, f"All origins ({c['M']}, 48)", f"{f(c['mean'],4,1)} ({f(c['se'],4)})", pv(c['p_signflip']), f"{f(n['mean'],3,1)} ({f(n['se'],3)})", pv(n['p_signflip']), f"{n['n_worse']} / {n['n_better']}"])
        x = j[k + ' [cap<10% subset]']; c, n = x['cov'], x['nis']; s2 = a[k[:2]]['stats']
        rows.append(['', f"Low-cap origins ({c['M']}, {s2['n_origins']})", f"{f(c['mean'],4,1)} ({f(c['se'],4)})", pv(c['p_signflip']), f"{f(n['mean'],3,1)} ({f(n['se'],3)})", pv(n['p_signflip']), f"{s2['worse_nis']} / {s2['better_nis']}"])
out('t_int12', 'llrrrrr', 'Comparison & Set (series, origins) & Cov. error (s.e.) & $p$ & Score (s.e.) & $p$ & Score higher / lower', rows, ['new_series/run/replication_summary.json', 'new_series/run/test2_analysis_<forecaster>.json'])
# ---- ranks on real series, selected steps
rows = []
o9 = {fc: J(O/f'test2_analysis_{fc}.json')['selected_step_other_comparisons']['small'] for fc in ('arima', 'regression')}
for fc in ('arima', 'regression'):
    for lab, k9, k12 in (('Spectral ACI, plain rank', 'spec_plain_vs_aci', 'spectral-ACI (plain rank)'), ('Recency ACI, plain rank', 'rec_plain_vs_aci', 'recency-ACI (plain rank)'), ('Phase ACI, finite-sample rank', 'phase_rc_vs_aci', 'phase-ACI (rc)'), ('Scaled ACI', 'scaled_vs_aci', 'scaled-ACI'), ('Conformal PID', 'pid_vs_aci', 'PID-ACI'), ('AgACI, five experts', None, 'AgACI5-ACI'), ('AgACI, ten experts', None, 'AgACI10-ACI'), ('Split', None, 'split-ACI')):
        x = o9[fc].get(k9) if k9 else None; y = S[fc]['smaller-step tie-break'][k12]
        r = [lab] + ([f(x['d_cov'], 4, 1), pv(x['p_cov']), f(x['d_nis'], 3, 1), pv(x['p_nis'])] if x else ['--']*4) + [f(y['cov']['mean'], 4, 1), pv(y['cov']['p_signflip']), f(y['nis']['mean'], 3, 1), pv(y['nis']['p_signflip'])]
        if lab.startswith('Spectral'):
            if fc != 'arima': rows.append(MID)
            rows.append('\\multicolumn{9}{l}{\\textit{%s residuals}} \\\\' % ('ARIMA' if fc == 'arima' else 'Regression'))
        rows.append(r)
out('s_other', 'lrrrrrrrr', ' & \\multicolumn{4}{c}{Nine series} & \\multicolumn{4}{c}{Twelve further series} \\\\\nMethod minus ACI' + ' & Cov. error & $p$ & Score & $p$'*2, rows, ['outputs/test2_analysis_<forecaster>.json, selected_step_other_comparisons', 'new_series/run/replication_summary.json'])
# ---- common steps
rows = []
for fc in ('arima', 'regression'):
    c9 = J(O/f'test2_analysis_{fc}.json')['common_steps']
    if rows: rows.append(MID)
    rows.append('\\multicolumn{10}{l}{\\textit{%s residuals}} \\\\' % ('ARIMA' if fc == 'arima' else 'Regression'))
    for s in ('0.005', '0.02', '0.05'):
        for i, (k9, k12, lab) in enumerate((('R3', 'R3 spectral-ACI', 'Spectral minus ACI'), ('R1', 'R1 recency-ACI', 'Recency minus ACI'), ('R2', 'R2 recency-spectral', 'Recency minus spectral'), ('plain_R3', 'spectral-ACI (plain rank)', 'Spectral minus ACI, plain rank'), ('plain_R1', 'recency-ACI (plain rank)', 'Recency minus ACI, plain rank'))):
            x = c9[s][k9]; y = S[fc][f'common step {s}'][k12]
            rows.append([s if i == 0 else '', lab, f(x['d_cov'], 4, 1), pv(x['p_cov']), f(x['d_nis'], 3, 1), pv(x['p_nis']), f(y['cov']['mean'], 4, 1), pv(y['cov']['p_signflip']), f(y['nis']['mean'], 3, 1), pv(y['nis']['p_signflip'])])
out('s_common', 'llrrrrrrrr', ' & & \\multicolumn{4}{c}{Nine series} & \\multicolumn{4}{c}{Twelve further series} \\\\\nStep & Comparison' + ' & Cov. error & $p$ & Score & $p$'*2, rows, ['outputs/test2_analysis_<forecaster>.json, common_steps', 'new_series/run/replication_summary.json'])
# ---- method means at selected steps (recomputed from the text block of the analysis files)
def means(p):
    L = (p).read_text(encoding='utf-8').split('Means over 36 origins')[1].split('Cap share by series')[0].splitlines()[3:]
    return {l.split()[0]: [float(v) for v in l.split()[1:]] for l in L if len(l.split()) > 4}
LAB = [('split', 'Split'), ('aci', 'ACI'), ('spec_rc', 'Spectral ACI'), ('rec_rc', 'Recency ACI'), ('phase_rc', 'Phase ACI'), ('spec_plain', 'Spectral ACI, plain rank'), ('rec_plain', 'Recency ACI, plain rank'), ('phase_plain', 'Phase ACI, plain rank'), ('scaled', 'Scaled ACI'), ('pid', 'Conformal PID'), ('agaci5', 'AgACI, five experts'), ('agaci10', 'AgACI, ten experts')]
for name, base in (('s_means9', O), ('s_means12', N)):
    m = {fc: means(base/f'test2_analysis_{fc}.txt') for fc in ('arima', 'regression')}
    rows = [[l] + sum([[f(m[fc][k][0], 3), f(m[fc][k][1], 4), f(m[fc][k][2], 2), f(m[fc][k][3], 2), f(m[fc][k][4], 3)] for fc in ('arima', 'regression')], []) for k, l in LAB]
    out(name, 'l' + 'r'*10, ' & \\multicolumn{5}{c}{ARIMA residuals} & \\multicolumn{5}{c}{Regression residuals} \\\\\nMethod' + ' & Coverage & Cov. error & Width & Score & Cap'*2, rows, [str((base/'test2_analysis_<forecaster>.txt').relative_to(R)).replace('\\', '/')])
def caps(p):
    L = p.read_text(encoding='utf-8').split('Cap share by series')[1].split('Mean number')[0].splitlines()[3:]
    return {' '.join(l.split()[:-3]): [float(v) for v in l.split()[-3:]] for l in L if len(l.split()) > 3}
rows = []
for base, order, nm in ((O, ORDER, NM), (N, list(NEW), NEW)):
    c = {fc: caps(base/f'test2_analysis_{fc}.txt') for fc in ('arima', 'regression')}
    if rows: rows.append(MID)
    for s in order: rows.append([nm.get(s, s)] + sum([[f(c[fc][s][2], 3), f(c[fc][s][1], 3), f(c[fc][s][0], 3)] for fc in ('arima', 'regression')], []))
out('s_caps', 'l' + 'r'*6, ' & \\multicolumn{3}{c}{ARIMA residuals} & \\multicolumn{3}{c}{Regression residuals} \\\\\nSeries' + ' & Spectral & Recency & Phase'*2, rows, ['outputs/test2_analysis_<forecaster>.txt, cap share', 'new_series/run/test2_analysis_<forecaster>.txt, cap share'])
# ---- per series differences, further series
p = pd.read_csv(N/'per_series_differences.csv'); p = p[(p.reading == 'smaller-step tie-break') & (p.step == 'selected') & (p.subset == 'all origins')]
rows = []
for s in NEW:
    r = [NEW[s]]
    for fc in ('arima', 'regression'):
        for k, _ in K[:2]:
            x = p[(p.forecaster == fc) & (p.comparison == k) & (p.series == s)].iloc[0]; r += [f(x.d_cov, 4, 1), f(x.d_nis, 2, 1)]
    rows.append(r)
out('s_perseries', 'l' + 'r'*8, ' & \\multicolumn{4}{c}{ARIMA residuals} & \\multicolumn{4}{c}{Regression residuals} \\\\\n & \\multicolumn{2}{c}{Spectral} & \\multicolumn{2}{c}{Recency} & \\multicolumn{2}{c}{Spectral} & \\multicolumn{2}{c}{Recency} \\\\\nSeries' + ' & Cov. error & Score'*4, rows, ['new_series/run/per_series_differences.csv'])
# ---- leave one out (post hoc)
import re
txt = (R/'new_series'/'extras'/'post_hoc_checks_output.txt').read_text(encoding='utf-8').split("== series dropped: ('ABS_RETAIL_TURNOVER_M',)")[1]
rows = []
for fc in ('arima', 'regression'):
    l = [x for x in txt.splitlines() if x.split()[:2] == [fc, 'sel_small']][0]
    for k, lab in (('R3', 'Spectral minus ACI'), ('R1', 'Recency minus ACI'), ('R2', 'Recency minus spectral')):
        m = re.search(k + r' holds=(\w+) \(M=11, cov ([+-][\d.]+) p ([\d.]+), score ([+-][\d.]+)\)', l)
        rows.append(['ARIMA' if fc == 'arima' else 'Regression', lab, f(float(m.group(2)), 4, 1), f(float(m.group(3)), 3), f(float(m.group(4)), 3, 1)])
out('s_loo', 'llrrr', 'Residuals & Comparison & Cov. error & $p$ & Score', rows, ['new_series/extras/post_hoc_checks_output.txt'])
# ---- German forecasters and one-rule splits
g = pd.read_csv(O/'test3d_german_other_forecasters.csv'); rows = []
FL = {'original_one_weekly_harmonic': 'Earlier forecaster, one weekly harmonic', 'full_day_of_week_dummies': 'Day-of-week terms', 'arima': 'ARIMA'}
ML = {'Split': 'Split', 'Projected ACI': 'ACI', 'Projected Spectral ACI': 'Spectral ACI, plain', 'Projected Spectral ACI (rank corrected)': 'Spectral ACI, finite-sample', 'Phase ACI': 'Phase ACI, plain', 'Phase ACI (rank corrected)': 'Phase ACI, finite-sample', 'Recency ACI': 'Recency ACI, plain', 'Recency ACI (rank corrected)': 'Recency ACI, finite-sample'}
def grow(x):
    r = [ML[x.method], '--' if pd.isna(x.step) else st(x.step), f(x.coverage, 3), f(x.width, 1), f(x.interval_score, 1)]
    return r + (['--']*3 if pd.isna(x.width_ratio) else [f(x.width_ratio, 3), f"{f(x.width_minus_aci,1,1)} [{f(x.width_lo,1,1)}, {f(x.width_hi,1,1)}]", f(x.cov_minus_aci, 3, 1)])
for fc in FL:
    for mode in ('fixed', 'selected'):
        if rows: rows.append(MID)
        rows.append('\\multicolumn{8}{l}{\\textit{%s; %s}} \\\\' % (FL[fc], 'step 0.02' if mode == 'fixed' else 'selected steps'))
        rows += [grow(x) for x in g[(g.forecaster == fc) & (g.step_mode == mode)].itertuples()]
out('s_german', 'lrrrrrrr', 'Method and rank & Step & Coverage & Width & Score & Width ratio & Width minus ACI & Cov. minus ACI', rows, ['outputs/test3d_german_other_forecasters.csv'])
e = pd.read_csv(O/'test3e_single_splits_one_rule.csv'); e = e[e.step_mode == 'fixed']; rows = []
for s in ORDER[:4]:
    k = 3 if s == 'U.S. gasoline' else 2
    if rows: rows.append(MID)
    rows.append('\\multicolumn{7}{l}{\\textit{%s}} \\\\' % s)
    for x in e[e.dataset == s].itertuples():
        rows.append([ML[x.method], f(x.coverage, 3), f(x.width, k), f(x.interval_score, k)] + (['--']*3 if pd.isna(x.width_ratio) else [f(x.width_ratio, 3), f"{f(x.width_minus_aci,k,1)} [{f(x.width_lo,k,1)}, {f(x.width_hi,k,1)}]", f"{f(x.cov_minus_aci,3,1)} [{f(x.cov_lo,3,1)}, {f(x.cov_hi,3,1)}]"]))
out('s_onerule', 'lrrrrrr', 'Method and rank & Coverage & Width & Score & Width ratio & Width minus ACI & Cov. minus ACI', rows, ['outputs/test3e_single_splits_one_rule.csv'])
# ---- ARIMA orders
rows = []
for path, order, nm in ((O/'test3a_model_selection_and_failures.csv', ORDER, NM), (N/'test3a_model_selection_and_failures.csv', list(NEW), NEW)):
    t = pd.read_csv(path); 
    if rows: rows.append(MID)
    for s in order:
        x = t[t.dataset == s].sort_values('origin'); r = [nm.get(s, s)]
        for y in x.itertuples():
            q = str(y.order).replace(' ', ''); se = '' if pd.isna(y.seasonal) else str(y.seasonal).replace(' ', '')
            r.append(q + (se if se not in ('(0,0,0)', 'None', '') else ''))
        rows.append(r + [', '.join(str(v) for v in x.ar_p), str(int(x.n_fits_failed.sum())), str(int(x.n_fits_ok.sum() + x.n_fits_failed.sum()))])
out('s_orders', 'lllllrrr', 'Series & Origin 1 & Origin 2 & Origin 3 & Origin 4 & AR order $p$ & Failed & Fits', rows, ['outputs/test3a_model_selection_and_failures.csv', 'new_series/run/test3a_model_selection_and_failures.csv'])
# ---- Figure 1
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'pdf.fonttype': 42})
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True)
for k, d in enumerate(['1', '1b', '3']):
    r = A[d]['reading2']['spec_rc']; x = [v['step'] for v in r]; s = A[d]['selected']
    a = ax[0, k]; a.errorbar(x, [v['dA'] for v in r], yerr=[1.96*v['seA'] for v in r], color='#0072B2', marker='o', ms=3, lw=1)
    a.axhline(0, color='0.4', lw=.7); a.set_title(f'Simulation {d}', fontsize=9); a.set_xscale('log')
    cm = X3['designs'][d]['common']; [same(cm['aci'][i]['mean'], v['aci_regdev']) or same(cm['spec_rc'][i]['mean'], v['spec_regdev']) for i, v in enumerate(r)]
    b = ax[1, k]; b.errorbar(x, [v['aci_regdev'] for v in r], yerr=[1.96*q['se'] for q in cm['aci']], color='#D55E00', marker='s', ms=3, lw=1, ls='--', label='ACI'); b.errorbar(x, [v['spec_regdev'] for v in r], yerr=[1.96*q['se'] for q in cm['spec_rc']], color='#0072B2', marker='o', ms=3, lw=1, label='Spectral ACI')
    b.set_ylim(0); b.set_xlabel('Common step')
    for q in (a, b):
        q.axvline(s['aci'], color='#D55E00', ls='--', lw=.8); q.axvline(s['spec_rc'], color='#0072B2', ls=':', lw=1.2); q.spines[['top', 'right']].set_visible(False)
        q.set_xticks([.005, .02, .05, .2, .5]); q.set_xticklabels(['0.005', '0.02', '0.05', '0.2', '0.5'], fontsize=7); q.minorticks_off()
ax[0, 0].set_ylabel('Score difference $d$ (%)'); ax[1, 0].set_ylabel('Regime deviation'); ax[1, 0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(D/'figures'/'fig_common_step.pdf'); fig.savefig(D/'figures'/'fig_common_step.png', dpi=130)
SRC['figures/fig_common_step.pdf'] = ['outputs/test1_analysis_<1,1b,3>.json, reading2 spec_rc and selected', 'tables_and_extensions/extensions/x3_regdev_se.json (error bars of the lower row)']

# ==== Figure 1 (the values of Table 3) ====
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[5.5, 5.5, 3.2]))
MK = [('Main rule', lambda a: a['main'], dict(marker='o', mfc='#0072B2', mec='#0072B2')), ('Plain rank for spectral ACI', lambda a: a['sensitivity']['plain_rank'], dict(marker='o', mfc='white', mec='#0072B2')), ('Joint choice of bandwidth and step', lambda a: a['sensitivity']['joint_bandwidth_step'], dict(marker='^', mfc='#D55E00', mec='#D55E00'))]
for a_, ds, ttl, xl in ((ax[0], ['1', '1b', '3'], '(a) Deciding designs', (-1.5, 4)), (ax[1], ['4', '5', '6a', '6b'], '(b) Added designs', (-1.5, 4)), (ax[2], ['2'], '(c) Simulation 2', (-1.5, 10.5))):
    for i, d in enumerate(ds):
        for j, (lab, get, kw) in enumerate(MK):
            m = get(A[d]); y = i + (j - 1) * 0.24
            a_.errorbar(m['dA'], y, xerr=z[d] * m['seA'], color=kw['mec'], lw=1, capsize=2, ms=4.5, ls='none', label=lab if (i == 0 and a_ is ax[0]) else None, **kw)
    a_.axvline(0, color='0.35', lw=.8); a_.axvline(-1, color='#B22222', lw=1, ls='--')
    a_.set_yticks(range(len(ds))); a_.set_yticklabels([f'Sim. {d}' for d in ds]); a_.set_ylim(len(ds) - .45, -.55); a_.set_xlim(*xl); a_.set_title(ttl, fontsize=9)
    a_.set_xlabel('$d$ (% of ACI score)'); a_.spines[['top', 'right']].set_visible(False); a_.tick_params(labelsize=8)
from matplotlib.lines import Line2D
hd, lb = ax[0].get_legend_handles_labels()
hd += [Line2D([0], [0], color='#B22222', lw=1, ls='--'), Line2D([0], [0], color='0.35', lw=.8)]; lb += ['Gain of 1%, fixed before the runs as material', 'No difference']
fig.legend(hd, lb, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handletextpad=0.5); fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.savefig(D/'figures'/'fig_tuned_d.pdf'); fig.savefig(D/'figures'/'fig_tuned_d.png', dpi=150)
SRC['figures/fig_tuned_d.pdf'] = ['outputs/test1_analysis_<design>.json, main and sensitivity (the values of Table 3)']

# ==== planned readings printed from the stored files, with the extensions' uncertainty ====
ST = lambda s: 'none' if s is None else st(s)
rows = []
for rk, rl in (('spec_rc', 'Finite-sample'), ('spec_plain', 'Plain')):
    for d in ('1', '1b', '3', '2'):
        a = A[d]['reading1_' + rk]; e = X1['designs'][d][rk]; same(a['spectral_regdev_at_0_02'], e['spectral_regdev_at_0_02']); assert a['smallest_matching_aci_step'] == e['reading1_step']
        q = next((r for r in e['rows'] if r['step'] == e['reading1_step']), None) or next(r for r in e['rows'] if r['step'] == e['lowest_aci_step'])
        rows.append([rl if d == '1' else '', d, f(a['spectral_regdev_at_0_02'], 4), ST(a['smallest_matching_aci_step']), ('' if e['reading1_step'] else 'at ' + st(q['step']) + ': ') + f(q['aci_regdev'], 4), f"{f(q['mean'],4,1)} ({f(q['se'],4)})", f"[{f(q['lo'],4,1)}, {f(q['hi'],4,1)}]", ST(e['clear_step']), '--' if e['reading1_step'] is None else f"{f(q['d_match'],2,1)} ({f(q['d_match_se'],2)})", '--' if e['reading1_step'] is None else f"[{f(q['d_match']-1.96*q['d_match_se'],2,1)}, {f(q['d_match']+1.96*q['d_match_se'],2,1)}]"])
    if rk == 'spec_rc': rows.append(MID)
out('s_reading1', 'llrrrrrrrr', ' & & \\multicolumn{3}{c}{Planned Reading 1} & \\multicolumn{5}{c}{Extension} \\\\\nRank & Sim. & Spectral dev. at 0.02 & Matching ACI step & ACI dev. there & ACI minus spectral (s.e.) & 95\\% interval & Clear step & $d$ at the pair (s.e.), \\% & 95\\% interval', rows, ['outputs/test1_analysis_<design>.json, reading1_spec_rc and reading1_spec_plain', 'tables_and_extensions/extensions/x1_reading1_uncertainty.json'])
CD = ['1b', '3', '4', '6a', '6b']; rows = []
for k, lab in [('aci', 'ACI')] + M + [('split', 'Split')]:
    r = [lab]
    for d in CD:
        m = A[d]['table_selected'].get(k)
        if m is not None: same(m['CCE'], X4['designs'][d]['selected'][k]['mean'])
        r.append('--' if m is None else f"{f(m['CCE'],4)} ({f(X4['designs'][d]['selected'][k]['se'],4)})")
    rows.append(r)
rows.append(MID)
for k, lab in (('spec_rc', 'Spectral ACI minus ACI'), ('spec_plain', 'Spectral ACI, plain rank, minus ACI'), ('rec_rc', 'Recency ACI minus ACI'), ('scaled', 'Scaled ACI minus ACI'), ('pid', 'Conformal PID minus ACI')):
    rows.append([lab] + [f"{f(q['mean'],4,1)} [{f(q['lo'],4,1)}, {f(q['hi'],4,1)}]" for q in (X4['designs'][d]['pairs'][f'{k} minus aci'] for d in CD)])
out('s_cce', 'l' + 'r'*5, 'Method & ' + ' & '.join(CD), rows, ['outputs/test1_analysis_<design>.json, table_selected CCE', 'tables_and_extensions/extensions/x4_cce.json (standard errors, paired differences and intervals)'])
rows = []
for k, lab in (('aci', 'ACI'), ('spec_rc', 'Spectral ACI'), ('scaled', 'Scaled ACI'), ('pid', 'Conformal PID'), ('oracle_rc', 'Oracle regime ACI')):
    r = [lab]
    for d in ('1', '1b', '3'): r += [f(v, 3) for v in A[d]['mean_coverage_by_bin'][k]]
    r += [f(v, 3) for v in A['2']['mean_coverage_by_bin'][k][:3]]; rows.append(r)
out('s_covreg', 'l' + 'rrrr@{\\hspace{10pt}}'*3 + 'rrr', ' & \\multicolumn{4}{c}{Simulation 1} & \\multicolumn{4}{c}{Simulation 1b} & \\multicolumn{4}{c}{Simulation 3} & \\multicolumn{3}{c}{Simulation 2} \\\\\nMethod' + ' & 1 & 2 & 3 & 4'*3 + ' & 1 & 2 & 3', rows, ['outputs/test1_analysis_<design>.json, mean_coverage_by_bin'])
SM = [('aci', 'ACI'), ('spec_rc', 'Spectral ACI'), ('rec_rc', 'Recency ACI'), ('scaled', 'Scaled ACI'), ('oracle_rc', 'Oracle regime ACI'), ('spec_plain', 'Spectral ACI, plain rank'), ('rec_plain', 'Recency ACI, plain rank')]
rows = []
for k, lab in SM:
    r = [lab]
    for d in DES:
        m = A[d]['table_selected'].get(k); r.append('--' if m is None else f"{f(100*m['SHLO'],2)}, {f(100*m['SHHI'],2)}")
    rows.append(r)
out('s_shares', 'l' + 'r'*8, 'Method & ' + ' & '.join(DES), rows, ['outputs/test1_analysis_<design>.json, table_selected SHLO SHHI'])
rows = []
for k, lab in SM + [('pid', 'Conformal PID (tracker step)')]:
    rows.append([lab] + ['--' if k not in A[d]['selected'] else st(A[d]['selected'][k]) for d in DES])
out('s_selsteps', 'l' + 'r'*8, 'Method & ' + ' & '.join(DES), rows, ['outputs/test1_analysis_<design>.json, selected'])
# ==== extension tables ====
rows = []
for rk, rl in (('spec_rc', 'Finite-sample'), ('spec_plain', 'Plain')):
    for d in ('1', '1b', '3'):
        e = X2['designs'][d]; q = e[rk]; rows.append([rl if d == '1' else '', d, f"{st(e['steps']['aci'])}, {st(e['steps'][rk])}", f(q['aci_mean'], 4), f(q['spectral_mean'], 4), f"{f(q['diff']['mean'],4,1)} ({f(q['diff']['se'],4)})", f"[{f(q['diff']['lo'],4,1)}, {f(q['diff']['hi'],4,1)}]", f"[{f(q['lo9833'],4,1)}, {f(q['hi9833'],4,1)}]"])
out('s_x2', 'llrrrrrr', 'Rank & Sim. & Steps (ACI, spectral) & ACI dev. & Spectral dev. & Difference (s.e.) & 95\\% interval & 98.33\\% interval', rows, ['tables_and_extensions/extensions/x2_best_step_regdev.json'])
rows = []
for nm, lab in (('spec_rc minus aci', 'Spectral ACI minus ACI'), ('pid minus spec_rc', 'Conformal PID minus spectral ACI'), ('scaled minus spec_rc', 'Scaled ACI minus spectral ACI'), ('rec_rc minus spec_rc', 'Recency ACI minus spectral ACI'), ('spec_plain minus aci', 'Spectral ACI, plain rank, minus ACI'), ('pid minus spec_plain', 'Conformal PID minus spectral ACI, plain rank'), ('scaled minus spec_plain', 'Scaled ACI minus spectral ACI, plain rank'), ('rec_rc minus spec_plain', 'Recency ACI minus spectral ACI, plain rank')):
    rows.append([lab] + [f"{f(q['mean'],4,1)} ({f(q['se'],4)}){'' if q['lo'] < 0 < q['hi'] else '*'}" for q in (X3['designs'][d]['pairs'][nm] for d in DES)])
out('s_x3pairs', 'l' + 'r'*8, 'Difference & ' + ' & '.join(DES), rows, ['tables_and_extensions/extensions/x3_regdev_se.json'])
if X7 is None: X7 = {d: dict(rows=[], joint_in_grid=dict(bandwidth=-1), joint_extended=dict(bandwidth=-1)) for d in DES}; print('WARNING: extension X7 not run yet, its two tables are empty')
BW = sorted({r['bandwidth'] for d in DES for r in X7[d]['rows']}) or [0.0]; rows = []; rows2 = []
for b in BW:
    r1, r2 = [f(b, 2)], [f(b, 2)]
    for d in DES:
        q = next((x for x in X7[d]['rows'] if abs(x['bandwidth'] - b) < 1e-12), None)
        jg, je = X7[d]['joint_in_grid']['bandwidth'], X7[d]['joint_extended']['bandwidth']
        tag = '' if q is None else ('$^{\\mathrm{g}}$' if abs(jg - b) < 1e-12 else '') + ('$^{\\mathrm{e}}$' if abs(je - b) < 1e-12 else '')
        r1.append('' if q is None else f"{f(q['d'],2,1)} ({f(q['se'],2)}){tag}"); r2.append('' if q is None else f"{st(q['step'])}; {f(q['lo'],2,1)}")
    rows.append(r1); rows2.append(r2)
out('s_x7d', 'r' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), rows, ['outputs/metrics_<design>_dev.npz and _eval.npz (grid bandwidths)', 'tables_and_extensions/extensions/x7_runs (bandwidths beyond the grid; per-repetition files, not shipped)', 'tables_and_extensions/extensions/x7_bandwidth_profile.json'])
out('s_x7lo', 'r' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), rows2, ['tables_and_extensions/extensions/x7_bandwidth_profile.json'])
# ==== extensions X8 (plain rank by bandwidth) and X9 (like for like with the plain rank) ====
X8 = J(XT/'x8_plain_rank_bandwidth.json')['designs'] if (XT/'x8_plain_rank_bandwidth.json').exists() else None
X9 = J(XT/'x9_plain_rank_like_for_like.json')['designs'] if (XT/'x9_plain_rank_like_for_like.json').exists() else None
if X8 is None or X9 is None:
    print('WARNING: extensions X8 and X9 not run yet, their tables are empty')
    for nm in ('s_x8d', 's_x8lo', 's_x9d', 's_x9lo'): out(nm, 'r' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), [[''] * 9], ['pending'])
else:
    BW8 = sorted({r['bandwidth'] for d in DES for r in X8[d]['rows']}); r8, r8lo, r9, r9lo = [], [], [], []
    r9.append(['Rank alone'] + [f"{f(X9[d]['rank_alone']['d'],2,1)} ({f(X9[d]['rank_alone']['se'],2)})" for d in DES]); r9lo.append(['Rank alone'] + [f"{st(X9[d]['rank_alone']['step'])}; [{f(X9[d]['rank_alone']['lo'],2,1)}, {f(X9[d]['rank_alone']['hi'],2,1)}]" for d in DES])
    r9.append(MID); r9lo.append(MID)
    r9.append(['Validation'] + [f"{f(X9[d]['validation_bandwidth_row']['d'],2,1)} ({f(X9[d]['validation_bandwidth_row']['se'],2)}){'$^{*}$' if X9[d]['validation_bandwidth_row']['lo'] <= -1 else ''}" for d in DES]); r9lo.append(['Validation'] + [f"{st(X9[d]['validation_bandwidth_row']['step'])}; {f(X9[d]['validation_bandwidth_row']['lo'],2,1)}" for d in DES])
    for b in BW8:
        a1, a2, b1, b2 = [f(b, 2)], [f(b, 2)], [f(b, 2)], [f(b, 2)]
        for d in DES:
            q = next((x for x in X8[d]['rows'] if abs(x['bandwidth'] - b) < 1e-12), None); w = next((x for x in X9[d]['rows'] if abs(x['bandwidth'] - b) < 1e-12), None)
            tag = '' if q is None else ('$^{\\mathrm{g}}$' if abs(X8[d]['joint_in_grid']['bandwidth'] - b) < 1e-12 else '') + ('$^{\\mathrm{e}}$' if abs(X8[d]['joint_extended']['bandwidth'] - b) < 1e-12 else '')
            a1.append('' if q is None else f"{f(q['d'],2,1)} ({f(q['se'],2)}){'$^{*}$' if q['lo'] <= -1 else ''}{tag}"); a2.append('' if q is None else f"{st(q['step'])}; {f(q['lo'],2,1)}")
            b1.append('' if w is None else f"{f(w['d'],2,1)} ({f(w['se'],2)}){'$^{*}$' if w['lo'] <= -1 else ''}{tag}"); b2.append('' if w is None else f"{st(w['step'])}; {f(w['lo'],2,1)}")
        r8.append(a1); r8lo.append(a2); r9.append(b1); r9lo.append(b2)
    s8 = ['outputs/metrics_<design>_dev.npz and _eval.npz (grid bandwidths, variants spec_plain@<bandwidth>)', 'tables_and_extensions/extensions/x8_runs (bandwidths beyond the grid; per-repetition files, not shipped)', 'tables_and_extensions/extensions/x8_plain_rank_bandwidth.json']
    out('s_x8d', 'r' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), r8, s8); out('s_x8lo', 'r' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), r8lo, s8[-1:])
    s9 = ['tables_and_extensions/extensions/x9_runs (plain-rank ACI; per-repetition files, not shipped)', 'tables_and_extensions/extensions/x9_plain_rank_like_for_like.json']
    out('s_x9d', 'l' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), r9, s9); out('s_x9lo', 'l' + 'r'*8, 'Bandwidth & ' + ' & '.join(DES), r9lo, s9[-1:])
# ==== Table with the series names of the main text (cells unchanged) ====
lagv3 = (D/'lag_table'/'feature_lag.tex').read_text(encoding='utf-8'); lagnew = lagv3
for a_, b_ in NM.items():
    assert lagnew.count(a_ + ' &') == 1; lagnew = lagnew.replace(a_ + ' &', b_ + ' &')
import re as _re
assert _re.findall(r'[\d.]+', lagv3.replace('CO2', '')) == _re.findall(r'[\d.]+', lagnew.replace('CO$_2$', ''))
(T/'s_lag.tex').write_text(lagnew, encoding='utf-8'); SRC['s_lag'] = ['tables_and_extensions/lag_table/feature_lag.tex (two series names respelled, cells unchanged)', 'vendor_A/results/feature_lag_diagnostic.csv']
json.dump(SRC, open(D/'tables'/'SOURCES.json', 'w'), indent=1)
