# Class study: layout and commands

The scripts in `code/` were run on the authors' machine with the folder layout below. They find their files from their own location, so the layout is all that is needed; no path in them has to be changed.

```
<project root>/                  the folder that holds README.md of this deposit
    class_study/                 the study folder (STUDY in study.py)
        code/                    the five scripts
        *.csv, *.json, *.txt     stored outputs
        tables_paper/            the table files of the paper
    new_series/scripts/          imported by study.py (engine, test2_lib, series_source)
    vendor_A/src/                imported by study.py (benchmark_rolling_origin, simulation_study, ...)
```

Python 3.13.7 with the packages of `requirements.txt` (numpy, scipy, pandas, statsmodels). Set `PYTHONDONTWRITEBYTECODE=1`. Run the commands from the project root. Each takes under two minutes except where noted.

1. Separately written recomputation of `eval_P1.csv` from `eval_results.csv`. It rewrites `class_study/recompute_P1.csv` and `class_study/recompute_report.txt`, with the same bytes as the stored files:
   `python class_study/code/recompute_independent.py`
2. Table files. It writes 13 table files, `class_study/tables/*.tex`, and `class_study/tables/SOURCES.json`. The table files of the paper are in `class_study/tables_paper/` (see README.md, "Class study"):
   `python class_study/code/make_ext_tables.py`
3. Analysis code on synthetic numbers (ends with `synthetic checks: ALL PASS`):
   `python class_study/code/test_analysis.py`
4. Analysis tables P1, P2, P3 from the stored evaluation rows, written to a temporary folder (they equal the stored tables up to floating-point differences of about 4e-14; this takes a few minutes because of the bootstrap):
   `python -c "import sys,json,tempfile; sys.path.insert(0,'class_study/code'); import pandas as pd, study; fr=json.load(open('class_study/frozen_settings.json')); d=tempfile.mkdtemp(); study.analyse(pd.read_csv('class_study/eval_results.csv'), fr['series'], d); print(d)"`

Not runnable from this deposit:

* `python class_study/code/study.py --stage dev` and `--stage eval` need the 21 series (the FRED, World Bank and Australian Bureau of Statistics series are not shipped) and a rule text and a freeze file that are not part of this deposit. The evaluation stage checks that freeze file and stops without it (the message begins `REFUSED`). The stored outputs are shipped instead, and steps 1 to 4 redo the analyses and the tables from them.
* `python class_study/code/sanity.py` needs the 21 series and, for check 6, a local copy of a published repository in `class_study/external/rescp` (not shipped).
