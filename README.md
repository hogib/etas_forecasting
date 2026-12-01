# etas_forecasting

A space-time ETAS model fitted to the AFAD catalog of Türkiye, as a clustering
baseline and as the source of labels for tests with GNSS and broadband data.

The model, the fitting scheme and the guards are described in
`src/etas_forecasting/model.py` and `src/etas_forecasting/protocol.py`.
Training years are 2009 to 2013. Every command refuses windows past
2014-01-01, which belong to validation (2014-2015) and test (from 2016).
The one exception is `labels --end 2016-01-01 --allow-validation`, which runs
the training-year fit forward over the validation years without refitting, and
`val-check` on its output (criterion in `src/etas_forecasting/valcheck.py`).
Nothing reads the test years.

```
uv sync
uv run pytest
uv run etas-forecasting check-catalog --catalog data/catalog/catalog_afad_full_2026-08-30.csv --out runs/catalog_check
uv run etas-forecasting fit --catalog data/catalog/catalog_afad_full_2026-08-30.csv --mag-min 3.5 --out runs/m35
uv run etas-forecasting plot --run runs/m35 --out figures
```

The catalog is not checked in; see `data/catalog/PROVENANCE.md`.
