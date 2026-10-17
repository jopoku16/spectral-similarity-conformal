# Data sources

All data in this package are public.

- U.S. utilities: FRED series `IPG2211A2N`.
- U.S. gasoline price: FRED series `GASREGW`.
- Seattle weather: the public `vega-datasets` repository.
- German electricity: Open Power System Data, Germany daily series.
- Mauna Loa carbon dioxide, sunspots, El Nino, U.S. real GDP, and Nile flow:
  public example datasets distributed with `statsmodels` 0.14.6.

`src/prepare_benchmark_datasets.py` creates local CSV copies of the five
`statsmodels` datasets. The script also writes `data/benchmark/manifest.csv`.
