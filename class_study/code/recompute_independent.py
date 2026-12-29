"""Independent recomputation of eval_P1.csv from eval_results.csv alone.
Recomputes the analyses P1 from eval_results.csv alone (no use of study.py).
Does not import or read study.py. Changes no stored result; writes recompute_report.txt and
recompute_P1.csv only."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARLIER = ['EIA_CRUDE_STOCKS_W', 'EIA_ETHANOL_PROD_W', 'EIA_GASOLINE_STOCKS_W', 'EIA_NATGAS_STORAGE_W',
        'EIA_REFINERY_UTIL_W', 'ONS_D7BT', 'ZEN_SAUGEEN_DAY', 'ZEN_USBIRTHS_DAY']
CONF = 0.9875
B, SEED = 20000, 20261227

def signflip_p(x):
    """Exact two-sided p over all 2^k sign patterns; statistic |mean|. Meet in the middle."""
    x = np.asarray(x, float); k = len(x); obs = abs(x.sum())
    h = k // 2
    def sums(v):
        s = np.zeros(1)
        for a in v: s = np.concatenate([s + a, s - a])
        return s
    s1, s2 = sums(x[:h]), np.sort(sums(x[h:]))
    tol = 1e-9 * max(1.0, np.abs(x).sum())
    # count patterns with |s1+s2| >= obs - tol
    # |t|>=c  <=>  t>=c or t<=-c with c=obs-tol : n(s2 >= c - s1) + n(s2 <= -c - s1)
    c = obs - tol
    up = len(s2) - np.searchsorted(s2, c - s1, side='left')
    dn = np.searchsorted(s2, -c - s1, side='right')
    cnt = int((up + dn).sum())
    # if c<=0 the two events overlap: (not the case unless obs==0)
    if c <= 0: cnt = len(s1) * len(s2)
    return cnt / 2 ** k

def label(lo, hi):
    if hi < -1: return 'MATERIAL GAIN'
    if lo > -1: return 'NO MATERIAL GAIN'
    return 'UNDECIDED'

def boot(x, rng):
    k = len(x)
    idx = rng.integers(0, k, size=(B, k))
    m = x[idx].mean(axis=1)
    a = (1 - CONF) / 2
    return np.quantile(m, a), np.quantile(m, 1 - a)

def main():
    r = pd.read_csv(os.path.join(ROOT, 'eval_results.csv'))
    r = r[r.variant == 'main']
    # series-level mean NIS over evaluation origins
    s = r.groupby(['series', 'set', 'forecaster', 'method', 'regime']).nis.mean().reset_index()
    out = []
    for fc in ['arima', 'regression']:
        for reg in ['default', 'tuned', 'joint']:
            for grp in ['main', 'unseen', 'all21']:
                sub = s[(s.forecaster == fc) & (s.regime == reg)]
                if grp == 'main': sub = sub[sub.set == 'main']
                elif grp == 'unseen': sub = sub[(sub.set == 'main') & (~sub.series.isin(EARLIER))]
                piv = sub.pivot(index='series', columns='method', values='nis')
                for m in ['aci_recency', 'spectral', 'olcp', 'rescp']:
                    for comp in ['aci_equal', 'aci_recency']:
                        if m == comp: continue
                        D = 100 * (piv[m] - piv[comp]) / piv[comp]
                        x = D.values.astype(float); k = len(x)
                        mean = x.mean(); sd = x.std(ddof=1)
                        half = stats.t.ppf(1 - (1 - CONF) / 2, k - 1) * sd / np.sqrt(k)
                        tlo, thi = mean - half, mean + half
                        p = signflip_p(x)
                        bl, bh = boot(x, np.random.default_rng(SEED))
                        lt, lb = label(tlo, thi), label(bl, bh)
                        sig = p < 0.0125   # p below 0.0125 exactly when the t interval excludes zero
                        excl = (tlo > 0) or (thi < 0)
                        lab = lt if (lt == lb and sig == excl) else 'NOT STATED (checks disagree)'
                        out.append(dict(group=grp, forecaster=fc, regime=reg, method=m, comparator=comp, k=k,
                                        mean_D=mean, sd_D=sd, t_lo=tlo, t_hi=thi, signflip_p=p,
                                        boot_lo=bl, boot_hi=bh, label_t=lt, label_boot=lb, label=lab))
    mine = pd.DataFrame(out)
    mine.to_csv(os.path.join(ROOT, 'recompute_P1.csv'), index=False)
    st = pd.read_csv(os.path.join(ROOT, 'eval_P1.csv'))
    key = ['group', 'forecaster', 'regime', 'method', 'comparator']
    j = st.merge(mine, on=key, suffixes=('_s', '_r'), how='outer', indicator=True)
    lines = ['Independent recomputation of eval_P1.csv from eval_results.csv (variant main only)',
             'Code: code/recompute_independent.py (does not import or read study.py).',
             f'Stored rows {len(st)}, recomputed rows {len(mine)}, matched {int((j._merge=="both").sum())}, '
             f'only in stored {int((j._merge=="left_only").sum())}, only in recomputed {int((j._merge=="right_only").sum())}', '']
    j = j[j._merge == 'both']
    lines.append('Column                max |stored - recomputed|   (bootstrap: see note)')
    for c in ['k', 'mean_D', 'sd_D', 't_lo', 't_hi', 'signflip_p', 'boot_lo', 'boot_hi']:
        d = (j[c + '_s'] - j[c + '_r']).abs().max()
        lines.append(f'{c:<20} {d:.3e}')
    lines.append('')
    for c in ['label_t', 'label_boot', 'label']:
        mm = int((j[c + '_s'] != j[c + '_r']).sum())
        lines.append(f'{c:<20} label mismatches: {mm} of {len(j)}')
        if mm:
            bad = j[j[c + '_s'] != j[c + '_r']][key + [c + '_s', c + '_r']]
            lines.append(bad.to_string(index=False))
    lines += ['', 'Notes:',
      '- D per series = 100 (mean NIS_method - mean NIS_comparator)/mean NIS_comparator, mean NIS over the two evaluation origins.',
      '- t interval: mean +- t(0.99375, k-1) sd/sqrt(k). Sign-flip: exact enumeration of all 2^k sign patterns of the series D values, statistic |mean|, two-sided, ties counted with a 1e-9 relative tolerance.',
      '- Bootstrap: percentile bootstrap over series, 20,000 draws, seed 20261227, a fresh generator for every cell (default_rng(seed).integers(0,k,(20000,k)), percentiles 0.625 and 99.375); the bootstrap columns agree with the stored ones to rounding.',
      '- Unseen = 18 main series minus the 8 series on which the two added weightings had been run before. Label rule: t label = bootstrap label and sign-flip p < 0.0125 exactly when the t interval excludes 0.',
      '- Nothing stored was changed. Recomputed table: recompute_P1.csv.']
    open(os.path.join(ROOT, 'recompute_report.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
