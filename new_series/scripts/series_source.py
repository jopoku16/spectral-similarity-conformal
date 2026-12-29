"""Series table of the run. Switch by the environment variable SERIES_SET:
   first (the first run's nine series, through the released series_specs; used only by the guard)
   new   (the twelve new series of Part A of the new-series rule file, read from series_csv\\<ID>.csv; the default)
SERIES_ONLY (optional, comma separated names) keeps only those series, in table order (not used in the frozen run).
The new table is in draw order. Settings by frequency (rule section 9): monthly 12, 72, 12; weekly 52, 156, 365.25/7; daily 7, 180, 7
(nominal period, spectral window, phase period)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: F401  (puts the vendored release on the path)
from benchmark_rolling_origin import SeriesSpec, load_series as _released_load_series, series_specs as _released_series_specs

ROOT = Path(__file__).resolve().parents[1]
SERIES_SET = os.environ.get("SERIES_SET", "new")

FIRST_PHASE_PERIOD = {
    "U.S. utilities": 12.0, "U.S. gasoline": 365.25 / 7.0, "Seattle temperature": 365.25, "German electricity": 7.0,
    "Mauna Loa CO2": 365.25 / 7.0, "Sunspots": 11.0, "El Nino": 12.0, "U.S. real GDP": 4.0, "Nile flow": 10.0,
}
SETTINGS = {"monthly": (12, 72, 12.0), "weekly": (52, 156, 365.25 / 7.0), "daily": (7, 180, 7.0)}
NEW_TABLE = [  # (ID, frequency), in the order of the series draw
    ("WB_COPPER_M", "monthly"), ("EIA_CRUDE_STOCKS_W", "weekly"), ("ZEN_SAUGEEN_DAY", "daily"), ("ONS_D7BT", "monthly"),
    ("ABS_UNEMP_RATE_M", "monthly"), ("EIA_ETHANOL_PROD_W", "weekly"), ("WB_GOLD_M", "monthly"), ("EIA_NATGAS_STORAGE_W", "weekly"),
    ("EIA_REFINERY_UTIL_W", "weekly"), ("ZEN_USBIRTHS_DAY", "daily"), ("EIA_GASOLINE_STOCKS_W", "weekly"), ("ABS_RETAIL_TURNOVER_M", "monthly"),
]
_NEW_PHASE = {sid: SETTINGS[f][2] for sid, f in NEW_TABLE}


def series_specs():
    if SERIES_SET == "first":
        specs = list(_released_series_specs())
    elif SERIES_SET == "new":
        specs = [SeriesSpec(sid, ROOT / "series_csv" / f"{sid}.csv", "value", SETTINGS[f][0], SETTINGS[f][1]) for sid, f in NEW_TABLE]
    else:
        raise ValueError(f"SERIES_SET must be first or new, got {SERIES_SET!r}")
    only = os.environ.get("SERIES_ONLY")
    if only:
        keep = [s.strip() for s in only.split(",")]
        specs = [s for s in specs if s.name in keep]
    return specs


def load_series(spec):
    return _released_load_series(spec)


def phase_period(spec) -> float:
    return FIRST_PHASE_PERIOD[spec.name] if SERIES_SET == "first" else _NEW_PHASE[spec.name]
