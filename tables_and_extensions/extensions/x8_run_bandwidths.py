"""Extension X8(b): spectral ACI with the PLAIN rank at bandwidths beyond the grid, on the same series as the frozen runs.

Rules: EXTENSION_RULES_FIX4_X8.md (hash in EXTENSION_RULES_FIX4_X8.sha256, written before this script).
Imports the project's engine and simulation library without editing them. Writes only into extensions/x8_runs/.

    python extensions/x8_run_bandwidths.py <design> [--procs 8]

For each repetition of the development stream (1, repetitions 0..49) and the evaluation stream (2, repetitions
0..499, or 0..999 for Simulation 2): ACI and spectral ACI at each new bandwidth, all 12 steps; per-repetition mean
interval score, coverage and width are saved. One grid bandwidth (0.35, or 0.25 for Simulation 2) is run again as a guard:
its scores must equal the stored plain-rank scores exactly.
"""
import sys; sys.dont_write_bytecode = True
import argparse, hashlib, json, multiprocessing as mp, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import engine as E
import sim_lib as L

NEW = {d: (0.35, 0.50, 0.70, 1.00, 1.40, 2.00) for d in ('1', '1b', '3', '4', '5', '6a', '6b')}   # 0.35 is the guard bandwidth
NEW['2'] = (0.25, 0.35, 0.50, 0.70, 1.00, 1.40, 2.00)                                              # 0.25 is the guard bandwidth
OUT = HERE / 'x8_runs'


def job(args):
    design, stream, rep = args
    E.set_rank_tol(1e-9)
    d = L.build(design, L.rep_rng(design, stream, rep))
    sc = np.abs(d['y'] - d['pred'])
    cal_s, test_s = sc[L.TRAIN_END:L.CAL_END], sc[L.CAL_END:]
    cal_f, test_f = d['feats'][L.TRAIN_END:L.CAL_END], d['feats'][L.CAL_END:]
    steps = E.STEP_GRID
    res = {}
    r, _ = E.aci_paths(cal_s, test_s, steps)
    res['aci'] = r
    for bw in NEW[design]:
        res[f'spec_plain@{bw}'] = E.kernel_paths(cal_s, cal_f, test_s, test_f, bw, steps, ranks=('plain',))['plain']['radii']
    out = {}
    for k, r in res.items():
        out[k] = dict(IS=E.interval_score_sym(test_s[None, :], r).mean(axis=1), COV=(test_s[None, :] <= r).mean(axis=1), WID=2.0 * r.mean(axis=1))
    return rep, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('design'); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    rules = (HERE / 'EXTENSION_RULES_FIX4_X8.sha256').read_text().split()[0]
    assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4_X8.md').read_bytes()).hexdigest() == rules, 'rule file changed'
    for stream, n, tag in ((1, 50, 'dev'), (2, 1000 if a.design == '2' else 500, 'eval')):
        t0 = time.time()
        with mp.Pool(a.procs) as pool:
            results = sorted(pool.imap_unordered(job, [(a.design, stream, r) for r in range(n)], chunksize=2), key=lambda x: x[0])
        arrs = {'reps': np.array([r[0] for r in results])}
        for v in results[0][1]:
            for m in ('IS', 'COV', 'WID'):
                arrs[f'{m}:{v}'] = np.stack([r[1][v][m] for r in results])
        np.savez(OUT / f'x8_{a.design}_{tag}.npz', **arrs)
        (OUT / f'x8_{a.design}_{tag}.json').write_text(json.dumps(dict(design=a.design, stream=stream, n=n, variants=list(results[0][1]), seconds=time.time() - t0,
            extension_rules_sha256=rules, command=' '.join(sys.argv), numpy=np.__version__, finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
        print(f'design {a.design} {tag}: {n} repetitions in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    mp.freeze_support(); main()
