"""Extension X9: ACI with the plain rank (equal weights, weighted quantile at level 1 - a), on the same series as the frozen runs.

Rules: EXTENSION_RULES_FIX4_X9.md (hash in EXTENSION_RULES_FIX4_X9.sha256, written before this script).
Imports the project's engine and simulation library without editing them. Writes only into extensions/x9_runs/.

    python extensions/x9_run_plain_aci.py <design> [--procs 2]

Plain-rank ACI is the engine's kernel method with infinite bandwidth and the plain rank. ACI (finite-sample rank) is
recomputed as a guard. Per-repetition mean interval score, coverage and width are saved for all 12 steps.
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
OUT = HERE / 'x9_runs'


def job(args):
    design, stream, rep = args
    E.set_rank_tol(1e-9)
    d = L.build(design, L.rep_rng(design, stream, rep))
    sc = np.abs(d['y'] - d['pred'])
    cal_s, test_s = sc[L.TRAIN_END:L.CAL_END], sc[L.CAL_END:]
    cal_f, test_f = d['feats'][L.TRAIN_END:L.CAL_END], d['feats'][L.CAL_END:]
    res = {'aci': E.aci_paths(cal_s, test_s, E.STEP_GRID)[0], 'aci_plain': E.kernel_paths(cal_s, cal_f, test_s, test_f, np.inf, E.STEP_GRID, ranks=('plain',))['plain']['radii']}
    return rep, {k: dict(IS=E.interval_score_sym(test_s[None, :], r).mean(axis=1), COV=(test_s[None, :] <= r).mean(axis=1), WID=2.0 * r.mean(axis=1)) for k, r in res.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('design'); ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    rules = (HERE / 'EXTENSION_RULES_FIX4_X9.sha256').read_text().split()[0]
    assert hashlib.sha256((HERE / 'EXTENSION_RULES_FIX4_X9.md').read_bytes()).hexdigest() == rules, 'rule file changed'
    for stream, n, tag in ((1, 50, 'dev'), (2, 1000 if a.design == '2' else 500, 'eval')):
        t0 = time.time()
        with mp.Pool(a.procs) as pool:
            results = sorted(pool.imap_unordered(job, [(a.design, stream, r) for r in range(n)], chunksize=2), key=lambda x: x[0])
        arrs = {'reps': np.array([r[0] for r in results])}
        for v in results[0][1]:
            for m in ('IS', 'COV', 'WID'):
                arrs[f'{m}:{v}'] = np.stack([r[1][v][m] for r in results])
        np.savez(OUT / f'x9_{a.design}_{tag}.npz', **arrs)
        (OUT / f'x9_{a.design}_{tag}.json').write_text(json.dumps(dict(design=a.design, stream=stream, n=n, variants=list(results[0][1]), seconds=time.time() - t0,
            extension_rules_sha256=rules, command=' '.join(sys.argv), numpy=np.__version__, finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
        print(f'design {a.design} {tag}: {n} repetitions in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    mp.freeze_support(); main()
