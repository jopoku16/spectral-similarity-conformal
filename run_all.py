"""Run the checks and rebuild the saved results."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(*parts: str) -> None:
    print("Running:", " ".join(parts), flush=True)
    subprocess.check_call(parts, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="also run the two 250-repetition simulations and all legacy examples",
    )
    parser.add_argument(
        "--revision",
        action="store_true",
        help="rebuild every result and table of the revised paper (several hours)",
    )
    args = parser.parse_args()

    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")
    run(sys.executable, "src/prepare_benchmark_datasets.py")
    run(sys.executable, "src/benchmark_rolling_origin.py")

    if args.full:
        scripts = [
            "simulation_study.py",
            "simulation_slow_frequency.py",
            "realdata_us_fred_electricity.py",
            "realdata_us_fred_gasoline.py",
            "realdata_us_seattle_weather.py",
            "realdata_electricity.py",
            "benchmark_multiwindow_aci.py",
            "calibration_ess_check.py",
            "sensitivity_checks.py",
        ]
        for script in scripts:
            run(sys.executable, f"src/{script}")
        run(sys.executable, "src/summarize_mcse.py")


    if args.revision:
        steps = [
            ["simulation_study.py"],
            ["simulation_slow_frequency.py"],
            ["calibration_ess_check.py"],
            ["benchmark_rolling_origin_v2.py"],
            ["benchmark_rolling_origin_v2.py", "--gamma", "0.02"],
            ["revision_single_split.py"],
            ["revision_simulation_extra.py", "1"],
            ["revision_simulation_extra.py", "2"],
            ["revision_simulation_new.py", "1"],
            ["revision_simulation_new.py", "2"],
            ["revision_simulation_new.py", "1b"],
            ["revision_simulation_new.py", "3"],
            ["revision_rolling_analysis.py"],
            ["feature_lag_diagnostic.py"],
            ["german_weekday_diagnostic.py"],
            ["revision_rank_check.py"],
            ["revision_phase_benchmark.py"],
            ["revision_phase_analysis.py"],
            ["revision_simulation_phase.py", "1"],
            ["revision_simulation_phase.py", "2"],
            ["revision_simulation_phase.py", "1b"],
            ["revision_simulation_phase.py", "3"],
            ["make_revision_tables.py"],
            ["make_figures.py"],
            ["assemble_paper.py"],
        ]
        for step in steps:
            run(sys.executable, f"src/{step[0]}", *step[1:])


if __name__ == "__main__":
    main()
