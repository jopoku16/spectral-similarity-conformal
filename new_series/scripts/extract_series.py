"""Extraction of the twelve series (rule B2 of the new-series rule file). Reads data_raw, writes series_csv/<ID>.csv (date,value).
Must be run with python -I, from any folder:   python -I extract_series.py <new_series folder>
Retained = final unbroken run of regular dates, last 5,000 at most (E3). Stops if a count, first date or last date differs from Part A.
Values are written as published (repr of the float); no transformation (E7)."""
import sys, re, csv, zipfile, datetime as dt, hashlib
import site; sys.path.append(site.getusersitepackages())  # user library folder, appended last (python -I turns the user folder off)
import xlrd, openpyxl
base = sys.argv[1].rstrip("/\\")
raw, out = base + "/data_raw", base + "/series_csv"
import os
os.makedirs(out, exist_ok=True)
CAP = 5000
MON = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
def mi(d): return d.year * 12 + d.month - 1
def regular(a, b, step):
    return (b - a).days == 1 if step == "D" else (b - a).days == 7 if step == "W" else mi(b) - mi(a) == 1
def retained(dates, vals, step):
    n = len(dates); run = 1 if n else 0
    for i in range(n - 1, 0, -1):
        if regular(dates[i - 1], dates[i], step): run += 1
        else: break
    k = min(run, CAP)
    return dates[n - k:], vals[n - k:]
def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
series = {}
# EIA
for sid, rel in [("EIA_CRUDE_STOCKS_W", "EIA_CRUDE_STOCKS_W/WCESTUS1w.xls"), ("EIA_NATGAS_STORAGE_W", "EIA_NATGAS_STORAGE_W/NW2_EPG0_SWO_R48_BCFw.xls"),
                 ("EIA_ETHANOL_PROD_W", "EIA_ETHANOL_PROD_W/W_EPOOXE_YOP_NUS_MBBLDw.xls"), ("EIA_REFINERY_UTIL_W", "EIA_REFINERY_UTIL_W/WPULEUS3w.xls"),
                 ("EIA_GASOLINE_STOCKS_W", "EIA_GASOLINE_STOCKS_W/WGTSTUS1w.xls")]:
    wb = xlrd.open_workbook(raw + "/" + rel); ws = wb.sheet_by_name("Data 1")
    assert ws.ncols == 2, sid
    d, v = [], []
    for r in range(3, ws.nrows):
        c0 = ws.cell(r, 0)
        if c0.ctype in (xlrd.XL_CELL_DATE, xlrd.XL_CELL_NUMBER):
            t = xlrd.xldate_as_tuple(c0.value, wb.datemode); d.append(dt.date(*t[:3]))
            c1 = ws.cell(r, 1); v.append(c1.value if c1.ctype == xlrd.XL_CELL_NUMBER else None)
    series[sid] = retained(d, v, "W")
# tsf
for sid, rel in [("ZEN_SAUGEEN_DAY", "ZEN_SAUGEEN_DAY/saugeenday_dataset.zip"), ("ZEN_USBIRTHS_DAY", "ZEN_USBIRTHS_DAY/us_births_dataset.zip")]:
    z = zipfile.ZipFile(raw + "/" + rel)
    lines = z.read(z.namelist()[0]).decode("utf8", "replace").splitlines()
    data = [ln for ln in lines if ln.strip() and not ln.startswith("@") and not ln.startswith("#")]
    assert len(data) == 1, sid
    _, stamp, vstr = data[0].split(":", 2)
    start = dt.datetime.strptime(stamp.strip(), "%Y-%m-%d %H-%M-%S").date()
    v = []
    for s in vstr.split(","):
        try: v.append(float(s.strip()))
        except ValueError: v.append(None)
    d = [start + dt.timedelta(days=i) for i in range(len(v))]
    series[sid] = retained(d, v, "D")
# World Bank
wbk = openpyxl.load_workbook(raw + "/WB_GOLD_M/CMO-Historical-Data-Monthly.xlsx", read_only=True, data_only=True)
rows = list(wbk["Monthly Prices"].iter_rows(values_only=True)); header = rows[4]
for sid, label in [("WB_GOLD_M", "Gold"), ("WB_COPPER_M", "Copper")]:
    idx = [i for i, h in enumerate(header) if isinstance(h, str) and h.strip() == label]
    assert len(idx) == 1, sid
    d, v = [], []
    for row in rows[6:]:
        a = row[0]
        if isinstance(a, str) and re.match(r"^\d{4}M\d{2}$", a.strip()):
            d.append(dt.date(int(a[:4]), int(a[5:7]), 1)); v.append(row[idx[0]])
    series[sid] = retained(d, v, "M")
# ONS monthly rows
rows = list(csv.reader(open(raw + "/ONS_D7BT/d7bt.csv", encoding="utf-8-sig")))
assert [r for r in rows[:8] if r and r[0] == "CDID"] == [["CDID", "D7BT"]]
d, v = [], []
for r in rows:
    if len(r) >= 2 and re.match(r"^\d{4} [A-Z]{3}$", r[0].strip()):
        d.append(dt.date(int(r[0][:4]), MON[r[0][5:8]], 1))
        try: v.append(float(r[1]))
        except ValueError: v.append(None)
series["ONS_D7BT"] = retained(d, v, "M")
# ABS
def abs_col(sid, rel, label_re, stype):
    ws = openpyxl.load_workbook(raw + "/" + rel, read_only=True, data_only=True)["Data1"]
    rows = list(ws.iter_rows(values_only=True))
    idx = [i for i, h in enumerate(rows[0]) if isinstance(h, str) and re.fullmatch(label_re, h.strip()) and isinstance(rows[2][i], str) and rows[2][i].strip() == stype]
    assert len(idx) == 1, sid
    d, v = [], []
    for row in rows[10:]:
        a = row[0]
        if isinstance(a, (dt.datetime, dt.date)):
            d.append(a.date() if isinstance(a, dt.datetime) else a); v.append(row[idx[0]])
    series[sid] = retained(d, v, "M")
abs_col("ABS_UNEMP_RATE_M", "ABS_UNEMP_RATE_M/62020001.xlsx", r"Unemployment rate ;\s+Persons ;", "Seasonally Adjusted")
abs_col("ABS_RETAIL_TURNOVER_M", "ABS_RETAIL_TURNOVER_M/850101.xlsx", r"Turnover ;\s+Total \(State\) ;\s+Total \(Industry\) ;", "Seasonally Adjusted")
EXPECT = {  # Part A of the new-series rule file: n, first, last
    "WB_COPPER_M": (803, "1960-01-01", "2026-11-01"), "EIA_CRUDE_STOCKS_W": (2272, "1983-06-03", "2026-12-11"), "ZEN_SAUGEEN_DAY": (5000, "1966-04-24", "1979-12-31"),
    "ONS_D7BT": (467, "1988-01-01", "2026-11-01"), "ABS_UNEMP_RATE_M": (586, "1978-02-01", "2026-11-01"), "EIA_ETHANOL_PROD_W": (863, "2010-06-04", "2026-12-11"),
    "WB_GOLD_M": (803, "1960-01-01", "2026-11-01"), "EIA_NATGAS_STORAGE_W": (885, "2010-01-01", "2026-12-11"), "EIA_REFINERY_UTIL_W": (1885, "1990-11-02", "2026-12-11"),
    "ZEN_USBIRTHS_DAY": (5000, "1975-04-25", "1988-12-31"), "EIA_GASOLINE_STOCKS_W": (1928, "1990-01-05", "2026-12-11"), "ABS_RETAIL_TURNOVER_M": (519, "1982-04-01", "2025-06-01"),
}
assert set(series) == set(EXPECT)
ok = True
for sid, (d, v) in series.items():
    got = (len(d), d[0].isoformat(), d[-1].isoformat())
    miss = sum(0 if num(x) else 1 for x in v)
    flag = "ok" if got == EXPECT[sid] and miss == 0 else "MISMATCH"
    ok &= flag == "ok"
    with open(f"{out}/{sid}.csv", "w", newline="\n", encoding="utf8") as f:
        f.write("date,value\n")
        for a, b in zip(d, v): f.write(f"{a.isoformat()},{repr(float(b))}\n")
    h = hashlib.sha256(open(f"{out}/{sid}.csv", "rb").read()).hexdigest()
    print(f"{sid:24s} n={got[0]:5d} first={got[1]} last={got[2]} missing={miss} {flag} sha256={h}")
print("ALL MATCH PART A" if ok else "STOP: MISMATCH")
sys.exit(0 if ok else 1)
