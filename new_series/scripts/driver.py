"""Driver. python scripts/driver.py guard   -> first run's nine series through the copied scripts into guard_run, then the gate
         python scripts/driver.py run     -> new series into run (refuses unless guard_run/GUARD_PASS.json exists and the script hashes match)
Timing of each step is printed and written to <folder>/driver_log.txt."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
mode = sys.argv[1]
S = ROOT / "scripts"
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(S.glob("*.py"))}
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
if mode == "guard":
    folder, env["SERIES_SET"] = ROOT / "guard_run", "first"
    steps = [["run_test3a.py"], ["run_test2.py", "main"], ["run_test2.py", "arima"], ["run_test2.py", "guard"], ["guard_compare.py"]]
elif mode == "run":
    gp = ROOT / "guard_run" / "GUARD_PASS.json"
    if not gp.exists():
        sys.exit("REFUSED: guard_run/GUARD_PASS.json does not exist")
    g = json.load(open(gp))
    if g["script_hashes"] != hashes:
        sys.exit("REFUSED: the scripts changed since the guard passed")
    if not (ROOT / "series_csv").exists():
        sys.exit("REFUSED: series_csv does not exist (run extract_series.py first)")
    folder, env["SERIES_SET"] = ROOT / "run", "new"
    steps = [["run_test3a.py"], ["run_test2.py", "main"], ["run_test2.py", "arima"], ["analyze_test2.py", "regression"], ["analyze_test2.py", "arima"], ["report_new.py"]]
else:
    sys.exit("mode must be guard or run")
folder.mkdir(exist_ok=True)
env["RUN_DIR"] = str(folder)
log = []
t00 = time.time()
for st in steps:
    t0 = time.time()
    with open(folder / ("log_" + "_".join(x.replace(".py", "") for x in st) + ".txt"), "w", encoding="utf8") as f:
        r = subprocess.run([sys.executable] + [str(S / st[0])] + st[1:], cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    line = f"{' '.join(st)}: exit {r.returncode}, {time.time() - t0:.0f} s"
    print(line, flush=True); log.append(line)
    if r.returncode != 0:
        log.append("STOPPED"); break
    if st[0] == "run_test3a.py" and not (folder / "test3a_verdict.json").exists():
        log.append("STOPPED: verdict file missing"); break
log.append(f"total {time.time() - t00:.0f} s; script hashes {json.dumps(hashes)}")
(folder / "driver_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log[-2:]))
