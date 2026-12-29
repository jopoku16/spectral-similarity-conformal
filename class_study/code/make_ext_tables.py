"""Write LaTeX table bodies for the evaluated extension study from the stored csv files.
Numbers are copied from the csv files and only rounded (2 decimals for percentages).
Reads: eval_P1, eval_P2_survivors, eval_P2_correlations, eval_P3, eval_seed_sensitivity,
eval_verdicts (csv), frozen_settings.json (series n only). Changes no stored result."""
import os, json
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'tables')
os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(ROOT, f))
MN = {'aci_equal': 'ACI-equal', 'aci_recency': 'ACI-recency', 'spectral': 'Spectral',
      'olcp': 'OLCP-style', 'rescp': 'ResCP-style'}
FC = {'arima': 'ARIMA residuals', 'regression': 'Regression residuals'}
RG = {'default': 'Default step', 'tuned': 'Tuned step', 'joint': 'Joint tuning'}
GR = {'main': 'Main set (18 series)', 'unseen': 'Unseen subset (10 series)', 'all21': 'All 21 series'}
SOURCES = {}

def esc(s): return str(s).replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')
def f2(x):
    s = f'{x:.2f}'
    return s.replace('-', '$-$')
def fp(p):
    if pd.isna(p): return '--'
    return '$<0.001$' if p < 0.001 else f'{p:.3f}'
def ci(lo, hi): return f'[{f2(lo)}, {f2(hi)}]'
def lab(s): return esc(s).title().replace('Not Stated (Checks Disagree)', 'Not stated') if False else esc(s)

def write(name, body, src, nl=None):
    open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf-8', newline=nl).write(body)
    SOURCES[name + '.tex'] = src

def tab(spec, header, rows, panel=None):
    """rows: list of str (already joined cells) or ('rule',) or ('panel', text, ncols)"""
    n = len(header)
    L = [r'\begin{tabular}{%s}' % spec, r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    for r in rows:
        if r == 'rule': L.append(r'\midrule')
        elif isinstance(r, tuple): L.append(r'\multicolumn{%d}{l}{\emph{%s}} \\' % (n, r[1]))
        else: L.append(r + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'

P1, P3 = rd('eval_P1.csv'), rd('eval_P3.csv')
V = rd('eval_verdicts.csv')

# ---------- T_main ----------
def cell(df, m, reg):
    r = df[(df.method == m) & (df.regime == reg)].iloc[0]
    return f2(r.mean_D), ci(r.t_lo, r.t_hi)
d = P1[(P1.group == 'main') & (P1.forecaster == 'arima') & (P1.comparator == 'aci_equal')]
rows = []
for m in ['spectral', 'olcp', 'rescp', 'aci_recency']:
    a, b = cell(d, m, 'default'); c, e = cell(d, m, 'tuned')
    v = V[(V.group == 'main') & (V.forecaster == 'arima') & (V.method == m) & (V.comparator == 'aci_equal')].iloc[0].verdict
    rows.append(' & '.join([MN[m], a, b, c, e, esc(v.capitalize() if False else v)]))
write('T_main', tab(r'l r c r c >{\raggedright\arraybackslash}p{2.0cm}',
      ['Method', r'Mean $D$', r'98.75\% interval', r'Mean $D$', r'98.75\% interval', 'Verdict'], rows)
      .replace(r'\toprule', r'\toprule' + '\n' + r' & \multicolumn{2}{c}{Default step} & \multicolumn{2}{c}{Tuned step} & \\' + '\n' + r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}'),
      ['eval_P1.csv (group main, arima, comparator aci_equal)', 'eval_verdicts.csv'])

# ---------- P1 generic ----------
def p1_table(name, groups, fcs, regs, comps, methods, src, extra_col=None):
    hdr = ['Method', 'Step', r'Mean $D$', r'98.75\% $t$ interval', r'Sign-flip $p$', r'Bootstrap interval', 'Label']
    rows = []
    for g in groups:
        for fcn in fcs:
            for comp in comps:
                panel = ', '.join(x for x in [GR[g] if len(groups) > 1 or g != 'main' else '', FC[fcn],
                                  ('vs ' + MN[comp]) if len(comps) > 1 or comp != 'aci_equal' else ''] if x)
                if rows: rows.append('rule')
                rows.append(('panel', panel))
                sub = P1[(P1.group == g) & (P1.forecaster == fcn) & (P1.comparator == comp)]
                for m in methods:
                    if m == comp: continue
                    for rg in regs:
                        r = sub[(sub.method == m) & (sub.regime == rg)]
                        if r.empty: continue
                        r = r.iloc[0]
                        rows.append(' & '.join([MN[m], RG[rg], f2(r.mean_D), ci(r.t_lo, r.t_hi), fp(r.signflip_p),
                                                ci(r.boot_lo, r.boot_hi), esc(r.label)]))
    body = tab(r'll r c r c >{\raggedright\arraybackslash}p{2.6cm}', hdr, rows)
    write(name, '{\\footnotesize\n' + body.replace(r'\begin{tabular}', r'\resizebox{\textwidth}{!}{\begin{tabular}', 1).replace(r'\end{tabular}', r'\end{tabular}}') + '}\n', src)
M4 = ['aci_recency', 'spectral', 'olcp', 'rescp']
p1_table('S_P1_regression', ['main'], ['regression'], ['default', 'tuned'], ['aci_equal'], M4, ['eval_P1.csv'])
p1_table('S_P1_vs_recency', ['main'], ['arima', 'regression'], ['default', 'tuned'], ['aci_recency'], M4, ['eval_P1.csv'])
p1_table('S_P1_joint', ['main'], ['arima', 'regression'], ['joint'], ['aci_equal'], M4, ['eval_P1.csv'])
p1_table('S_P1_unseen', ['unseen'], ['arima', 'regression'], ['default', 'tuned'], ['aci_equal'], M4, ['eval_P1.csv'])
p1_table('S_P1_all21', ['all21'], ['arima', 'regression'], ['default', 'tuned'], ['aci_equal'], M4, ['eval_P1.csv'])

# ---------- verdicts ----------
rows = []
for g in ['main', 'unseen', 'all21']:
    for fcn in ['arima', 'regression']:
        if rows: rows.append('rule')
        rows.append(('panel', f'{GR[g]}, {FC[fcn]}'))
        for comp in ['aci_equal', 'aci_recency']:
            for m in M4:
                r = V[(V.group == g) & (V.forecaster == fcn) & (V.method == m) & (V.comparator == comp)]
                if r.empty: continue
                r = r.iloc[0]
                rows.append(' & '.join([MN[m], MN[comp], esc(r.label_default), esc(r.label_tuned), esc(r.label_joint), esc(r.verdict)]))
body = tab(r'll l l l l', ['Method', 'Comparator', 'Default', 'Tuned', 'Joint tuning (S1)', 'Verdict'], rows)
write('S_verdicts', '{\\footnotesize\n' + body.replace(r'\begin{tabular}', r'\resizebox{\textwidth}{!}{\begin{tabular}', 1).replace(r'\end{tabular}', r'\end{tabular}}') + '}\n', ['eval_verdicts.csv'])

# ---------- P2 survivors ----------
S = rd('eval_P2_survivors.csv')
rows = []
for fcn in ['arima', 'regression']:
    for m in M4:
        sub = S[(S.forecaster == fcn) & (S.method == m)]
        sv = sub[sub.survivor == True].sort_values('G_equal', ascending=False)
        if rows: rows.append('rule')
        rows.append(('panel', f'{FC[fcn]}, {MN[m]}: {len(sv)} of {len(sub)} series with $G\\geq 1$'))
        for _, r in sv.iterrows():
            rows.append(' & '.join([esc(r.series), f2(r.G_equal), esc(r.freq), str(int(r.n)), f'{r.seasonal_strength:.2f}']))
        if sv.empty: rows.append(r'\multicolumn{5}{l}{(none)}')
body = tab('l r l r r', ['Series', r'$G$ (\%)', 'Frequency', r'$n$', 'Seasonal strength'], rows)
write('S_P2_survivors', '{\\footnotesize\n' + body + '}\n', ['eval_P2_survivors.csv'])
C = rd('eval_P2_correlations.csv')
rows = []
for fcn in ['arima', 'regression']:
    for m in M4:
        sub = C[(C.forecaster == fcn) & (C.method == m)]
        g = lambda f: f'{sub[sub.feature == f].spearman_rho.iloc[0]:.2f}'.replace('-', '$-$')
        rows.append(' & '.join([FC[fcn], MN[m], str(int(sub.n_survivors.iloc[0])), g('n'), g('obs_per_year'), g('seasonal_strength')]))
write('S_P2_correlations', tab('ll r r r r', ['Forecaster', 'Method', 'Survivors', r'$\rho(n)$', r'$\rho$(obs./yr)', r'$\rho$(seasonal)'], rows), ['eval_P2_correlations.csv'])

# ---------- P3 ----------
rows = []
for fcn in ['arima', 'regression']:
    for rg in ['default', 'tuned']:
        if rows: rows.append('rule')
        rows.append(('panel', f'{FC[fcn]}, {RG[rg].lower()}, main set'))
        sub = P3[(P3.group == 'main') & (P3.forecaster == fcn) & (P3.regime == rg)]
        for m in ['aci_equal'] + M4:
            r = sub[sub.method == m].iloc[0]
            if m == 'aci_equal':
                rows.append(' & '.join([MN[m], f2(100 * r.mean_coverage), f2(100 * r.mean_abs_cov_error), '--', '--', '--', f2(100 * r.cap_share)]))
            else:
                rows.append(' & '.join([MN[m], f2(100 * r.mean_coverage), f2(100 * r.mean_abs_cov_error), f2(100 * r.mace_diff_vs_equal),
                                        ci(100 * r.mace_diff_t_lo, 100 * r.mace_diff_t_hi), fp(r.mace_diff_signflip_p), f2(100 * r.cap_share)]))
body = tab('l r r r c r r', ['Method', 'Coverage (\\%)', 'MACE', r'MACE $-$ ACI-equal', r'98.75\% interval', r'Sign-flip $p$', 'Cap share (\\%)'], rows)
write('S_P3', '{\\footnotesize\n' + body.replace(r'\begin{tabular}', r'\resizebox{\textwidth}{!}{\begin{tabular}', 1).replace(r'\end{tabular}', r'\end{tabular}}') + '}\n', ['eval_P3.csv'])

# ---------- seed sensitivity ----------
Z = rd('eval_seed_sensitivity.csv')
rows = []
for fcn in ['arima', 'regression']:
    for rg in ['default', 'tuned']:
        if rows: rows.append('rule')
        sub = Z[(Z.forecaster == fcn) & (Z.regime == rg)]
        for _, r in sub.iterrows():
            nm = 'Seed 20261226 (main)' if r.variant == 'main' else f'Extra seed {r.variant[-1]}'
            rows.append(' & '.join([FC[fcn], RG[rg], nm, f2(r.mean_D), f2(r.min_D), f2(r.max_D)]))
write('S_seed', tab('lll r r r', ['Forecaster', 'Step', 'Reservoir seed', r'Mean $D$', r'Min $D$', r'Max $D$'], rows), ['eval_seed_sensitivity.csv'])

# ---------- sanity checks (text from sanity_output.txt) ----------
P = r'\raggedright\arraybackslash'
san = [
 ('1', 'Pass', r'Parameter $=\infty$ (and $10^{12}$) returns the ACI-equal radii on all 12 steps in all 84 bundles for recency, spectral, OLCP-style and ResCP-style; maximum difference 0 (tolerance $10^{-9}$).'),
 ('2', 'Pass', r'133{,}500 OLCP-style and ResCP-style weight vectors finite, non-negative, peak $\le 1$, sums to one within $10^{-12}$.'),
 ('3', 'Pass', r'ACI-equal radii equal the stored radii of the earlier runs exactly after float32 casting in 84 of 84 development bundles (21 of 21 series, both forecasters).'),
 ('4', 'Fail', r'Fails in 2 of 30 cells (the other 28 pass): regression residuals, ACI-equal, default step, 10 of 18 series within 0.05 of 0.90 (need 14); ARIMA residuals, OLCP-style, default step, 13 of 18 (need 14). Not a code fault; no rule, method or code was changed; recorded as a diagnostic that failed in these two cells.'),
 ('5', 'Pass', r'Replacing values, scores, features or states after index $t_0$ leaves the radii up to $t_0$ unchanged (maximum change 0).'),
 ('6', 'Pass (transcription)', r'A transcription check against the published source, not an import: the authors\textquotesingle{} sampler could not be imported, their code was not run. With our matrices and states, our weights equal their softmax weights to $2.2\times10^{-16}$ over 400 weight vectors (required $10^{-8}$) on WB\_COPPER\_M, origin 1.'),
]
rows = [' & '.join(s) for s in san]
write('S_sanity', tab(r'l l >{%s}p{10.5cm}' % P, ['Check', 'Result', 'Statement'], rows), ['sanity_output.txt'])

# ---------- series list ----------
fs = json.load(open(os.path.join(ROOT, 'frozen_settings.json')))['series']
src = {'U.S. utilities': 'FRED IPG2211A2N', 'U.S. gasoline': 'FRED GASREGW', 'Seattle temperature': 'vega-datasets',
       'German electricity': 'OPSD', 'Mauna Loa CO2': 'statsmodels', 'Nile flow': 'statsmodels'}
order = [(k, v) for k, v in fs.items()]
first = ['U.S. utilities', 'U.S. gasoline', 'Seattle temperature', 'German electricity', 'Mauna Loa CO2', 'Sunspots', 'El Nino', 'U.S. real GDP', 'Nile flow']
rows = []
for k in first:
    v = fs[k]
    rows.append(' & '.join([esc(k), src.get(k, 'first-run series (paper A)'), esc(v['freq']), str(v['n']), 'Short (sensitivity only)' if v['set'] == 'short' else 'Main']))
rows.append('rule')
for k, v in order:
    if k in first: continue
    rows.append(' & '.join([esc(k), 'new series (draw of the rule file, section 2)', esc(v['freq']), str(v['n']), 'Unseen' if False else 'Main']))
write('S_series', '{\\footnotesize\n' + tab('l l l r l', ['Series', 'Source', 'Frequency', r'$n$', 'Set'], rows) + '}\n', ['frozen_settings.json (series n, freq, set)', 'the rule file, section 2'])

json.dump(SOURCES, open(os.path.join(OUT, 'SOURCES.json'), 'w'), indent=1)
print('wrote', len(SOURCES), 'tables')
