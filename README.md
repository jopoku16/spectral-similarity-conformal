# Similarity weights in adaptive conformal inference: code and stored outputs

Code and stored outputs for "Similarity Weights in Adaptive Conformal Inference: What Remains after Tuning the Step and Matching the Rank" (Opoku and Banahene).
This release (v3.1.0) of the repository `jopoku16/spectral-similarity-conformal` holds the code and the stored outputs of this paper. It contains the first analysis of the study, as released in v3.0.0 (release v3.0.0 carries the earlier title "Spectral Similarity Weights versus Equal Weights in Adaptive Conformal Prediction with Tuned Step Sizes: Simulations and Public Time Series"), and the class study, which compares three similarity weightings with equal weights on 18 series (folder `class_study/`). Release v2.0.0 holds the code, the nine series and the files of the first release of the study (arXiv:2606.15950, version 3). Release v3.1.0 does not repeat them, apart from the nine modules that the scripts import.

License: MIT, see `LICENSE`. To cite, see `CITATION.cff`: please cite the paper when you use this code.

## What this release contains and what it leaves out

It contains:

* the first analysis (as in release v3.0.0): the code of the tuned-step simulations, of the rolling-origin comparison on twelve further public series, of the extensions, the stored outputs from which its tables are built, and the script that builds those tables;
* the class study (`class_study/`): its code, its stored outputs (development and evaluation rows, analysis tables, verdicts), the separately written script that recomputes its main analysis from the stored outputs, the script that writes its table files, and the table files of the paper.

The class study compares three weightings of the calibration scores inside adaptive conformal inference with equal weights (ACI) under one protocol: spectral weights, OLCP-style weights and ResCP-style weights. Recency weights serve as a further reference. The OLCP-style and ResCP-style weightings are our re-implementations from the published definitions, with our own scaling of the weight mass; they are not the code of the original papers. All methods use the same finite-sample rank rule and the same step grid. The main set has 18 series: the nine series of the first real-series analysis and the twelve further series (21 in all), less the three short series (Nile flow, U.S. real GDP, sunspots), which enter only a sensitivity analysis (`all21`). A subset of ten series (`unseen` in the stored files) excludes eight series on which two of the weightings had been run before.

It leaves out four kinds of files:

* Per-repetition files of the simulations and extensions. They are too large (about 107 MB for the files that the extension scripts need, and several GB for the full simulation).
* The FRED series, the Australian Bureau of Statistics files, and the World Bank workbook with the two copper and gold series extracted from it. They are not redistributed. The sources are given in "Data". The class study reads all 21 series, so its runs from the series cannot be repeated from this release alone; its stored outputs are shipped instead.
* The earlier release's data and results (`vendor_A/data/`, `vendor_A/results/`). They stay in release v2.0.0.
* The text of the papers and their supplements, and the rule text and freeze file that the evaluation stage of `class_study/code/study.py` checks (see "Class study").

## What you can rebuild from this release

* The 42 table files rebuild from the stored outputs and are byte-identical to the ones used in the paper: `cd tables_and_extensions` then `python make_tables.py`.
* `python scripts/unit_checks.py` reproduces its stored output `outputs/unit_checks.txt` exactly.
* A run of one of the twelve series reproduces the stored rows for that series (checked for `EIA_CRUDE_STOCKS_W`).
* Class study, from the stored outputs only: `python class_study/code/recompute_independent.py` rewrites `class_study/recompute_P1.csv` and `class_study/recompute_report.txt` with the same bytes as the stored files (126 of 126 rows matched); `python class_study/code/make_ext_tables.py` writes 13 table files and `SOURCES.json`; `python class_study/code/test_analysis.py` ends with `synthetic checks: ALL PASS`. Commands: `class_study/README_RUN.md`.
* The simulation analyses and the extension analyses cannot be rebuilt from the stored outputs alone. They need the per-repetition files, which are not shipped. The simulations can be rerun with the scripts (see "Order of the runs"). It takes hours.
* The class study cannot be rerun from the series in this release (see "Class study").

## What the code does

* `scripts/` runs the tuned-step simulation comparison of adaptive conformal inference (ACI) with spectral, recency and phase similarity weights (designs 1, 1b, 2, 3, 4, 5, 6a, 6b), the rolling-origin comparison on the nine series of the earlier version (regression and ARIMA residuals), the forecast-accuracy tables, and the single-split analyses.
* `new_series/` repeats the rolling-origin comparison on twelve further public series.
* `tables_and_extensions/` holds the extension analyses (X1 to X9) and `make_tables.py`, which builds every table file and both figures from the stored outputs.
* `class_study/` holds the class study (see "Class study").
* `vendor_A/src/` holds the nine modules of release v2.0.0 that the scripts import.

## Folder tree

```
README.md                     this file
requirements.txt              package versions of the runs
CHECKSUMS.sha256              sha256 of every other file in this folder
scripts/                      simulation, rolling-origin, analysis and unit-check scripts (engine.py is the shared engine)
vendor_A/src/                 nine modules of release v2.0.0 imported by the scripts (read only)
outputs/                      compact stored outputs of the nine-series and simulation runs (analysis json/txt, per-origin csv)
rerun_independent/part2/outputs/   analysis files of the second-seed run of designs 1, 1b and 3
new_series/scripts/           scripts of the twelve-series run (driver, engine, forecasters, extraction, report)
new_series/series_csv/        eight of the twelve extracted series (date,value), see "Data"
new_series/data_raw/          raw files as downloaded, for the sources whose terms are recorded below
new_series/run/               compact stored outputs of the twelve-series run
new_series/extras/            leave-one-series-out script and its stored output
tables_and_extensions/        make_tables.py, extension scripts (extensions/), their stored outputs, feature_lag.tex (lag_table/)
tables_and_extensions/figures/   receives the two figure files written by make_tables.py
class_study/                  the class study: README_RUN.md, code/ (5 scripts), stored outputs (csv, json, txt), tables_paper/ (table files of the paper)
```

## What is stored and what must be fetched or regenerated

Stored here: the analysis outputs listed above (numbers behind every table and figure), the per-origin result tables of the rolling-origin runs, the selected steps, the extension outputs, eight of the twelve extracted series, and the raw files of eight of the twelve series.

Not stored here:

1. Per-repetition simulation files (`outputs/metrics_<design>_dev.npz`, `_eval.npz`, about 80 MB in total, and `outputs/sim/`, several GB of per-test-time radii). They are regenerated by `scripts/run_test1.py` (see "Order of the runs"). The extension runs that start from them (`run_x1_x6.py` and the `x7`, `x8`, `x9` analysis scripts) need them and the per-repetition files of the extension runs (`extensions/x7_runs`, `x8_runs`, `x9_runs`, written by the `x*_run_*.py` scripts).
2. Release v2.0.0 content: `vendor_A/data/` (nine earlier series) and `vendor_A/results/` (saved results used only by the reproduction guards) and the remaining modules of `vendor_A/src/`. Copy them from release v2.0.0 into `vendor_A/` to run the guards and the nine-series runs. Two of the nine series (U.S. utilities, U.S. gasoline) come from FRED; no FRED file is in this release, and the file in v2.0.0 is not repeated here. Fetch those two series from FRED under its terms.
3. Small files that the scripts of the first analysis read and that are not part of this release: `TEST_RULES.sha256` (repository root), `new_series/NEW_SERIES_RULES_FROZEN.sha256`, and `EXTENSION_RULES_FIX4.md/.sha256`, `EXTENSION_RULES_FIX4_X8.md/.sha256`, `EXTENSION_RULES_FIX4_X9.md/.sha256` (in `tables_and_extensions/extensions/`). The scripts copy the first word of each `.sha256` file into the header line of their outputs. The extension scripts also check that the `.md` file matches its `.sha256` file. To rerun, create small files with the names above; each extension `.md` file must hash to the value in its `.sha256` file. Only the header lines of the outputs change, and no statistic depends on these files.
4. Raw files of the Australian Bureau of Statistics (two series) and the World Bank workbook, with the two series extracted from it (`WB_COPPER_M`, `WB_GOLD_M`; see "Data").
5. For the class study: the rule text and the freeze file that the evaluation stage of `class_study/code/study.py` verifies, the stored ARIMA forecasts that `study.py` reads (`outputs/arima_preds/`, `new_series/run/arima_preds/`), and a local copy of a published repository that check 6 of `sanity.py` read. `study.py --stage eval` therefore stops with `REFUSED` in this release. The stored outputs of the study are shipped, and the analyses and the table files are recomputed from them with `recompute_independent.py` and `make_ext_tables.py`.

## Software

Python 3.13.7 with the packages in `requirements.txt` (numpy 2.4.6, scipy 1.16.3, pandas 2.3.3, statsmodels 0.14.6; matplotlib 3.11.0 for `make_tables.py`; openpyxl 3.1.5 and xlrd 2.0.1 for `new_series/scripts/extract_series.py`). The runs used 8 processes. Set the environment variable `PYTHONDONTWRITEBYTECODE=1`. `extract_series.py` is meant to run under `python -I`; the other scripts import numpy and pandas and run with plain `python`.

## Order of the runs

All paths are relative to the folder that holds this README. Run every command from that folder.

1. Unit check of the engine against the released functions (about 12 s): `python scripts/unit_checks.py` (writes `outputs/unit_checks.txt`; the stored file is reproduced exactly).
2. Simulations (needs release v2.0.0 content for the guards, placeholders from item 3 above):
   * guards: `python scripts/run_test1.py repro 1` (also `1b`, `2`, `3`), about 10 minutes each;
   * `bash scripts/chain_test1.sh` runs development, selection and evaluation for designs 1, 1b, 3, 2, 4, 5, 6a, 6b, about 1 hour on 8 cores; `python scripts/run_test1.py ext 2` is the extension of design 2 to 1,000 repetitions;
   * `python scripts/analyze_test1.py <design>` for each design writes `outputs/test1_analysis_<design>.json/.txt`.
3. Real-series analysis, nine series: `python scripts/run_test2.py guard`, `python scripts/run_test2.py main`, `python scripts/analyze_test2.py regression`; `python scripts/run_test3a.py` (accuracy and residual description, ARIMA forecasts); `python scripts/run_test2.py arima`, `python scripts/analyze_test2.py arima`; `python scripts/run_test3d.py guard`, `python scripts/run_test3d.py 3d`, `python scripts/run_test3d.py 3e`. A rerun in place overwrites the stored outputs: copy the folder first, or give the scripts an output folder as the last argument (`run_test2.py`, `run_test3a.py`, `run_test3d.py`).
4. Real-series analysis, twelve further series (about 10 minutes in total: 527 s for the accuracy run, 21 s and 22 s for the interval runs): fetch the missing raw files (see "Data"), run `python -I new_series/scripts/extract_series.py new_series` (stops if a count or date differs from the expected values in the script), then from `new_series/`: `python scripts/driver.py guard` (needs the release v2.0.0 content and, from step 3, the folder `outputs/arima_preds/`, which is not stored here) and `python scripts/driver.py run`. A single series can be run alone with `SERIES_ONLY=<ID>` and `RUN_DIR=<existing folder>`: `python scripts/run_test3a.py`. For `EIA_CRUDE_STOCKS_W` this reproduces the stored `test3a_*` rows of `new_series/run/` exactly (checked; about 50 s).
5. Extensions: `python tables_and_extensions/extensions/run_x1_x6.py`; `x7_run_bandwidths.py` then `x7_analyze.py`; `x8_run_bandwidths.py` then `x8_analyze.py`; `x9_run_plain_aci.py` then `x9_analyze.py`.
6. Tables and figures (about 8 s, reads only stored outputs): `cd tables_and_extensions` then `python make_tables.py`. It writes 42 table files and `SOURCES.json` into `tables_and_extensions/tables/` and two figures (pdf and png each) into `tables_and_extensions/figures/`. `SOURCES.json` lists, for each table file, the stored output files it was built from. The table files written from the stored outputs in this release are byte-identical to the ones used for the paper.
7. Class study, from the stored outputs (about two minutes each; all paths relative to this folder): `python class_study/code/recompute_independent.py`, `python class_study/code/make_ext_tables.py` (writes `class_study/tables/`), `python class_study/code/test_analysis.py`. Details in `class_study/README_RUN.md`.

## Random seeds

Class study: the seeds are in `class_study/code/study.py` (the bootstrap of the analysis and the four extra reservoir seeds are set there).

Simulations: `numpy.random.SeedSequence([20261222, design_code, stream, rep])`, stream 1 for development and stream 2 for evaluation; the bootstrap of `run_test3d.py 3d` uses seed 20261223 and the one of `3e` uses 20261224. The twelve-series run uses no random numbers: a rerun gives the same numbers up to the fields that hold times and paths.

## Which stored outputs build which tables

`make_tables.py` names every table file by a short label. Labels that start with `t_` are tables of the main paper. Labels that start with `s_` are tables of the supplement. The groups are:

| Table files | Stored outputs |
|---|---|
| `t_tuned`, `s_labels`, `s_comp`, `s_covwid`, `s_dev`, `s_eq_a` to `s_eq_c`, `s_eq_plain`, `s_seed`, `s_covreg`, `s_shares`, `s_selsteps`, `s_cce`, `s_reading1`, and the two figures | `outputs/test1_analysis_<design>.json/.txt`, `outputs/selected_steps_<design>.json`, `rerun_independent/part2/outputs/`, extension outputs `x1` to `x5` |
| `s_x2`, `s_x3pairs`, `s_x7d`, `s_x7lo`, `s_x8d`, `s_x8lo`, `s_x9d`, `s_x9lo` | `tables_and_extensions/extensions/x2_*`, `x3_*`, `x7_bandwidth_profile.json`, `x8_plain_rank_bandwidth.json`, `x9_plain_rank_like_for_like.json` |
| `t_acc`, `s_acc_mae`, `t_resid`, `s_orders` (nine series) | `outputs/test3a_*.csv`, `outputs/test3b_residual_description.csv` |
| `t_int9`, `s_other`, `s_common`, `s_means9`, `s_caps` (nine series) | `outputs/test2_analysis_arima.json/.txt`, `outputs/test2_analysis_regression.json/.txt`, extension output `x5` |
| `s_acc_new`, `s_acc_new_mae`, `s_resid_new`, `t_int12`, `s_means12`, `s_perseries`, and the twelve-series halves of `s_other`, `s_common`, `s_caps`, `s_orders` | `new_series/run/` |
| `s_loo` | `new_series/extras/post_hoc_checks_output.txt` |
| `s_german`, `s_onerule` | `outputs/test3d_german_other_forecasters.csv`, `outputs/test3e_single_splits_one_rule.csv` |
| `s_lag` | `tables_and_extensions/lag_table/feature_lag.tex` (from the lag diagnostic of release v2.0.0) |
| class study: `S_P1_all21`, `S_P1_joint`, `S_P1_regression`, `S_P1_unseen`, `S_P1_vs_recency`, `S_P2_correlations`, `S_P2_survivors`, `S_P3`, `S_sanity`, `S_seed`, `S_series`, `S_verdicts`, `T_main` (written by `class_study/code/make_ext_tables.py`) | `class_study/eval_P1.csv`, `eval_P2_survivors.csv`, `eval_P2_correlations.csv`, `eval_P3.csv`, `eval_seed_sensitivity.csv`, `eval_verdicts.csv`, `frozen_settings.json`, `sanity_output.txt` (the sanity table is typed into the script from that output) |

## Class study

* Methods and forecasters. Score: absolute residual; target coverage 0.90; level update with a step from a grid of 12 values (0.005 to 0.5; 0.005 is the default step). Weight parameters: bandwidth (recency, spectral; 8 values), scale `c` (OLCP-style; 5 values) and temperature (`tau` in the code; ResCP-style; 5 values), chosen on each origin by the validation rule of the first analysis. Residuals come from stored one-step ARIMA forecasts (primary) and from the regression forecaster (secondary).
* Split. Four rolling origins with test blocks of 10% of the record starting at 55%, 65%, 75% and 85%. The first two origins are development origins and the last two are evaluation origins. Under the default regime the step is 0.005; under the tuned regime the step is the one with the lowest mean normalized interval score on the development origins; a joint choice of parameter and step is a sensitivity analysis. The development stage wrote `dev_results.csv` and `frozen_settings.json`; the evaluation stage ran once and wrote `eval_results.csv`.
* Analyses. P1 (mean difference in normalized interval score against equal weights, with a 98.75% t interval, an exact sign-flip p-value, a bootstrap check and a label), P2 (series with a gain of at least 1%, with series features) and P3 (coverage) are written by `study.py` into `eval_P1.csv`, `eval_P2_survivors.csv`, `eval_P2_correlations.csv`, `eval_P3.csv`, `eval_verdicts.csv` and `.json`, `eval_series_D.csv` and `eval_seed_sensitivity.csv`.
* Sanity checks. `sanity.py` ran six checks on the development origins (`sanity_output.txt`). Check 6 compared the weight function and the reservoir update of ResCP-style weights with the formulas in the published source code of that method by transcribing the formulas into the test. No external code is imported, called or shipped, and the repository it read is not part of this deposit; the line of `sanity_output.txt` that gave the local path of that copy is replaced by a bracketed note. The stored output shows check 4 as failed.

| File or folder | What it is | Reads | Writes |
|---|---|---|---|
| `class_study/code/study.py` | the study: `--stage dev`, `--stage eval` | the 21 series, the stored ARIMA forecasts (`outputs/arima_preds/`, `new_series/run/arima_preds/`), the modules of `new_series/scripts/` and `vendor_A/src/` | `dev_results.csv`, `frozen_settings.json`; `eval_results.csv` and the analysis files above |
| `class_study/code/sanity.py` | the six sanity checks | development origins of the series; for check 6 a local copy of a published repository | `sanity_output.txt` |
| `class_study/code/test_analysis.py` | analysis code on synthetic numbers | nothing but `study.py` | prints; writes to a temporary folder |
| `class_study/code/recompute_independent.py` | separately written recomputation of `eval_P1.csv` | `eval_results.csv`, `eval_P1.csv` | `recompute_P1.csv`, `recompute_report.txt` |
| `class_study/code/make_ext_tables.py` | table files | `eval_P1.csv`, `eval_P2_survivors.csv`, `eval_P2_correlations.csv`, `eval_P3.csv`, `eval_seed_sensitivity.csv`, `eval_verdicts.csv`, `frozen_settings.json` | `class_study/tables/*.tex` (13 files), `class_study/tables/SOURCES.json` |

Why the evaluation stage does not run here. `study.py --stage eval` verifies a freeze file and a rule text before it runs, and stops if `eval_results.csv` exists. Neither the freeze file nor the rule text is part of this deposit, so the stage stops with `REFUSED`. The stored outputs are shipped instead, and the analyses and tables are recomputed from them: `recompute_independent.py` recomputes `eval_P1.csv` from `eval_results.csv` alone (it reproduces `recompute_P1.csv` and `recompute_report.txt` byte for byte; 126 of 126 rows matched, largest difference 2.3e-14, no label differs), and `make_ext_tables.py` writes the table files from the stored analysis files. `study.analyse` applied to `eval_results.csv` and `frozen_settings.json` gives the stored P1, P2, P3, verdict and seed tables up to floating-point differences of about 4e-14 (command in `class_study/README_RUN.md`). In `frozen_settings.json` the field `prereg_sha256` reads `[rule-file hash not shipped]`; no analysis reads it.

Paths. The five scripts find their files from their own location: `class_study/` is the study folder and the folder that holds `class_study/` (the folder of this README) is the project root. `study.py` reads `new_series/scripts/`, `vendor_A/src/`, `outputs/arima_preds/` and `new_series/run/arima_preds/` below the project root. Exact commands: `class_study/README_RUN.md`.

The table files in `class_study/tables_paper/` are those used in the paper, except the table of choices and departures, which is not shipped. They were written by `make_ext_tables.py` and then edited in wording (method and label names, capitalisation, two series sources, column widths); the survivors table was split into two files (`S_P2_survivors.tex` for ARIMA residuals, `S_P2_survivors_reg.tex` for regression residuals), and the second file is not written by the script. The numbers are those of the stored csv files. The 13 files that the script writes are not byte-identical to the paper's files. The script as shipped has the block that wrote the table of choices and departures removed, so it writes 13 files, not 14; the other 13 files are byte-identical to the ones the unshortened script wrote.

## Data

The nine series of the first real-series analysis. The files are in `vendor_A/data/` of release v2.0.0; this release does not repeat them. The class study uses these nine series and the twelve further series below, 21 in all. The series it needs and this release does not ship are the two FRED series, `WB_COPPER_M`, `WB_GOLD_M`, `ABS_UNEMP_RATE_M` and `ABS_RETAIL_TURNOVER_M`; the sources are in the two tables. The stored outputs of the class study hold every number behind its tables.

| Series | Source | Terms as recorded (looked up 2026-12-25) | Shipped here |
|---|---|---|---|
| U.S. utilities (`IPG2211A2N`), U.S. gasoline (`GASREGW`) | FRED, series `IPG2211A2N` (industrial production: electric and gas utilities, Board of Governors of the Federal Reserve System) and `GASREGW` (U.S. regular all formulations gas price, U.S. Energy Information Administration) | FRED labels both series "Public Domain: Citation Requested". Suggested citations: "Board of Governors of the Federal Reserve System (US), Industrial Production: Utilities: Electric and Gas Utilities (NAICS = 2211,2) [IPG2211A2N], retrieved from FRED, Federal Reserve Bank of St. Louis" and "U.S. Energy Information Administration, US Regular All Formulations Gas Price [GASREGW], retrieved from FRED, Federal Reserve Bank of St. Louis", each with the FRED series address and the retrieval date | no (the file in release v2.0.0 is not repeated). Download both from FRED under its terms as csv with columns `observation_date` and the series ID, and save them as `vendor_A/data/fred_us_electric_power_generation.csv` and `vendor_A/data/fred_us_regular_gasoline_price.csv` |
| Seattle maximum temperature | the `seattle-weather` file of the vega-datasets repository, `vendor_A/data/seattle_weather.csv` | the package metadata of vega-datasets lists this file as a "U.S. Government Dataset" from the NOAA National Climatic Data Center (the package's BSD-3-Clause licence covers its code, not the data) | in release v2.0.0 |
| German electricity consumption | Open Power System Data, daily time series of Germany, `vendor_A/data/opsd_germany_daily.csv` | the platform's README for its time-series package asks for attribution ("Open Power System Data. 2017. Data Package Time series. Version 2017-07-09. https://data.open-power-system-data.org/time_series/2017-07-09/. (Primary data from various sources, for a complete list see URL).") and states no licence for the data, and the file itself carries none; the primary data belong to the system operators and other sources listed there, and their terms apply | in release v2.0.0 |
| Mauna Loa CO2, sunspots, El Nino, U.S. real GDP, Nile flow | the example datasets distributed with the `statsmodels` package (`co2`, `sunspots`, `elnino`, `macrodata`, `nile`), `vendor_A/data/benchmark/` | the package states "public domain" in the copyright field of each of the five datasets. Sources named there: Scripps Mauna Loa flask data via CDIAC (`co2`); NOAA National Geophysical Data Center (`sunspots`); NOAA National Weather Service, ERSST.V3B Nino 1+2 (`elnino`); FRED and the U.S. Bureau of Labor Statistics (`macrodata`); Cobb (1978), Biometrika 65, 243-251 (`nile`) | in release v2.0.0 |

The terms in the table were read from the sources' own pages and package metadata on 2026-12-25; they are a record, not legal advice, and the sources' current terms apply. The MIT License of this release covers the code and the table files made by the code, not the data files of others. The German electricity file is the one series whose data licence could not be confirmed. Please credit the sources when you reuse the files.

The twelve further series, as recorded when they were downloaded on 2026-12-22. "Shipped" means the extracted series file in `new_series/series_csv/` and, where noted, the raw file in `new_series/data_raw/`.

| Series (ID) | Source | Terms as recorded | Shipped |
|---|---|---|---|
| EIA_CRUDE_STOCKS_W, EIA_NATGAS_STORAGE_W, EIA_ETHANOL_PROD_W, EIA_REFINERY_UTIL_W, EIA_GASOLINE_STOCKS_W | U.S. Energy Information Administration, weekly spreadsheets from `https://www.eia.gov/dnav/` (files `WCESTUS1w.xls`, `NW2_EPG0_SWO_R48_BCFw.xls`, `W_EPOOXE_YOP_NUS_MBBLDw.xls`, `WPULEUS3w.xls`, `WGTSTUS1w.xls`) | public domain; EIA asks for acknowledgment with date: "Source: U.S. Energy Information Administration (Dec 2026)" | csv and raw |
| WB_COPPER_M, WB_GOLD_M | World Bank Commodity Price Data (The Pink Sheet), page `https://www.worldbank.org/en/research/commodity-markets`, "Monthly prices" (December 2026 edition), workbook `CMO-Historical-Data-Monthly.xlsx`, `https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx` | terms as on the World Bank pages (the commodity page prints no licence line for the workbook) | neither; the World Bank workbook is not redistributed here. Fetch it into `new_series/data_raw/WB_GOLD_M/` (both series are read from this one file), then run `extract_series.py` |
| ZEN_SAUGEEN_DAY, ZEN_USBIRTHS_DAY | Zenodo records 4656058 (`saugeenday_dataset.zip`) and 4656049 (`us_births_dataset.zip`) | CC BY 4.0 | csv and raw |
| ONS_D7BT | U.K. Office for National Statistics, series D7BT, `https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23` | Open Government Licence v3.0 | csv and raw |
| ABS_UNEMP_RATE_M, ABS_RETAIL_TURNOVER_M | Australian Bureau of Statistics, table 62020001 (`https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia/nov-2026/62020001.xlsx`) and table 850101 (`https://www.abs.gov.au/statistics/industry/retail-and-wholesale-trade/retail-trade-australia/jun-2025/850101.xlsx`) | not recorded in enough detail to redistribute here | neither; fetch both workbooks into `new_series/data_raw/ABS_UNEMP_RATE_M/` and `new_series/data_raw/ABS_RETAIL_TURNOVER_M/`, then run `extract_series.py` |

Sources may have changed since 2026-12-22 (the EIA and World Bank files are updated regularly); `extract_series.py` stops when a count or a date differs.
Please credit the sources when reusing the series files.

Attribution for the shipped raw files of two sources. Zenodo records 4656058 (`saugeenday_dataset.zip`) and 4656049 (`us_births_dataset.zip`): licensed under CC BY 4.0; credit the creators named on those records. U.K. Office for National Statistics, series D7BT: contains public sector information licensed under the Open Government Licence v3.0. The EIA acknowledgement is given in the table above.

## Checksums

`CHECKSUMS.sha256` lists the sha256 of every file in this folder except itself: `sha256sum -c CHECKSUMS.sha256`.

## Notes on the files

* In the file names and comments, `A` means the earlier version of the study (release v2.0.0; its code is in `vendor_A/`), for example "A's release v2.0.0" and "A's saved rolling-origin files". No `B` study label occurs.
* Docstrings and comments in some scripts cite section labels (for example F2, F4, B4) of a separate text that is not part of this release; the code does not read it.
* In the stored outputs, the header field that would show the code read from the files in item 3 above reads `[rule-file hash not shipped]`.
* `outputs/guard_test*.txt` and `outputs/unit_checks.txt` record that the scripts reproduce the saved results of release v2.0.0 and the released functions within the stated tolerances.
* In `class_study/`, docstrings, comments and messages of the scripts and stored outputs refer to a protocol text and other working files that are not part of this deposit; the code reads none of them except the check of the evaluation stage described under "Class study". In `study.py` and `sanity.py` only comments, docstrings and message strings were reworded (and the same two sentences in `sanity_output.txt`); the code and every result are as they were run. `test_analysis.py` is as it was run.
* In `class_study/`, `study.py` uses the label `paper A` for the first analysis (release v3.0.0) and the word `unseen` for the ten-series subset in some comments and column values; `KILLTEST_SERIES` in `study.py` names the eight series of an earlier exploratory run. In the docstrings of `study.py` and `make_ext_tables.py`, "Extension study" means the class study, not the extensions X1 to X9.
* Two scripts of `class_study/code/` differ from the ones that were run, in the text only: `make_ext_tables.py` no longer holds the block that wrote the table of choices and departures, and `recompute_independent.py` has the references to the rule text and to that table removed from its docstring, comments and the notes of its report. No computation changed. `recompute_report.txt` was rewritten by the changed script and `recompute_P1.csv` is unchanged.
