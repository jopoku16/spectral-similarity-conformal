"""Does the residual scale of German electricity depend on the day of the week?

Mean absolute residual of the benchmark forecaster by day of week, in the calibration
block and the test block of the single chronological split (60/20/20).

Output: results/german_weekday_scale.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import realdata_electricity as germany
from simulation_study import RESULTS


def main() -> None:
    df = germany.load_data()
    n = len(df)
    train_end, cal_end = int(0.60 * n), int(0.80 * n)
    df["pred"] = germany.fit_predict(df, train_end)
    df["resid"] = np.abs(df["Consumption"] - df["pred"])
    rows = []
    for name, block in (("calibration", df.iloc[train_end:cal_end]), ("test", df.iloc[cal_end:])):
        by = block.groupby("dayofweek")["resid"].mean()
        for day, value in by.items():
            rows.append({"block": name, "dayofweek": int(day), "mean_abs_residual": float(value)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "german_weekday_scale.csv", index=False)
    for name in ("calibration", "test"):
        v = out[out["block"] == name]["mean_abs_residual"]
        print(name, "min", round(v.min(), 1), "max", round(v.max(), 1), "ratio", round(v.max() / v.min(), 2))
    print(out.pivot(index="dayofweek", columns="block", values="mean_abs_residual").round(1))


if __name__ == "__main__":
    main()
