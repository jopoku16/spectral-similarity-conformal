"""Save the public statsmodels time-series data used in the benchmark.

The saved files make the benchmark independent of network access.  Each file
contains only a time label and one numeric series.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import statsmodels.api as sm


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "benchmark"
DATA.mkdir(parents=True, exist_ok=True)


def save_frame(name: str, time: pd.Series, value: pd.Series) -> None:
    frame = pd.DataFrame({"time": time.astype(str), "value": pd.to_numeric(value)})
    frame = frame.dropna().reset_index(drop=True)
    frame.to_csv(DATA / f"{name}.csv", index=False)


def main() -> None:
    co2 = sm.datasets.co2.load_pandas().data.copy()
    co2["co2"] = co2["co2"].interpolate(limit_direction="both")
    save_frame("co2_weekly", pd.Series(co2.index), co2["co2"].reset_index(drop=True))

    sunspots = sm.datasets.sunspots.load_pandas().data
    save_frame("sunspots_annual", sunspots["YEAR"], sunspots["SUNACTIVITY"])

    elnino = sm.datasets.elnino.load_pandas().data
    month_names = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
        "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ]
    elnino_rows: list[dict[str, object]] = []
    for _, row in elnino.iterrows():
        year = int(row["YEAR"])
        for month, column in enumerate(month_names, start=1):
            elnino_rows.append(
                {"time": f"{year:04d}-{month:02d}-01", "value": float(row[column])}
            )
    pd.DataFrame(elnino_rows).to_csv(DATA / "elnino_monthly.csv", index=False)

    macro = sm.datasets.macrodata.load_pandas().data
    quarter = macro.apply(
        lambda row: f"{int(row['year']):04d}-Q{int(row['quarter'])}", axis=1
    )
    save_frame("realgdp_quarterly", quarter, macro["realgdp"])

    nile = sm.datasets.nile.load_pandas().data
    save_frame("nile_annual", nile["year"], nile["volume"])

    manifest = pd.DataFrame(
        [
            ("co2_weekly", "statsmodels.datasets.co2", "weekly", 52),
            ("sunspots_annual", "statsmodels.datasets.sunspots", "annual", 11),
            ("elnino_monthly", "statsmodels.datasets.elnino", "monthly", 12),
            ("realgdp_quarterly", "statsmodels.datasets.macrodata", "quarterly", 4),
            ("nile_annual", "statsmodels.datasets.nile", "annual", 10),
        ],
        columns=["dataset", "source", "frequency", "working_period"],
    )
    manifest.to_csv(DATA / "manifest.csv", index=False)
    print(f"Saved {len(manifest)} public series in {DATA}")


if __name__ == "__main__":
    main()
