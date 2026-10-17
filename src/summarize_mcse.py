"""Rebuild Monte Carlo standard errors from the raw simulation files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def summarize(label: str, filename: str) -> pd.DataFrame:
    raw = pd.read_csv(RESULTS / filename)
    by_rep = (
        raw.groupby(["rep", "method"], as_index=False)
        .agg(coverage=("covered", "mean"), average_width=("width", "mean"))
    )
    rows = []
    for method, group in by_rep.groupby("method"):
        n_rep = len(group)
        rows.append(
            {
                "experiment": label,
                "method": method,
                "coverage": group["coverage"].mean(),
                "coverage_mcse": group["coverage"].std(ddof=1) / n_rep**0.5,
                "average_width": group["average_width"].mean(),
                "width_mcse": group["average_width"].std(ddof=1) / n_rep**0.5,
                "repetitions": n_rep,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    output = pd.concat(
        [
            summarize("Simulation 1", "simulation1_raw_results.csv"),
            summarize("Simulation 2", "simulation2_raw_results.csv"),
        ],
        ignore_index=True,
    )
    output.to_csv(RESULTS / "simulation_mcse_summary.csv", index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
