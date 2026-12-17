# 🧼 Data Cleaning & EDA Sandbox

An interactive web sandbox where a participant can **upload a dataset → inspect its quality → clean it → run EDA → build interactive charts → download everything** – without writing code (and with the equivalent pandas code exported for learning).

| Layer | Technology |
|---|---|
| Language / server | Python 3.11+ · FastAPI + Uvicorn |
| Data engine | **pandas** + **NumPy** (SciPy only for p-values / statistical tests) |
| Charts | **Plotly only** – figures are built with `plotly.express` / `graph_objects` in Python and rendered by plotly.js in the browser |
| Web UI | Vanilla JS single-page app + **Three.js** 3-D "data cube" (each cell = a bar; red = missing, amber = outlier, violet = duplicate) |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # opens http://127.0.0.1:8000
```

* `PORT=9000 python app.py` – change port · `python app.py --no-browser` – don't auto-open a tab
* Three.js is loaded from `static/vendor/three.min.js` → CDN → 2-D fallback. For fully offline classrooms run `python fetch_vendor.py` once while online. Plotly.js is always served locally from the `plotly` package.

## Feature map

| Requirement | Where |
|---|---|
| **CSV / Excel / JSON upload** (delimiter sniffing, multi-sheet Excel, nested JSON flattening, JSON-Lines) | ① Data → *Load data* |
| **Sample datasets** – Finance, Lending, Healthcare, each with planted problems | ① Data → sample cards |
| Dimensions, column names, dtypes, sample records, searchable / sortable / paged table | ① Data |
| Descriptive stats, numeric / categorical / datetime / text summaries | ① Data → *Descriptive statistics* |
| **Data-quality report** with 0-100 score (completeness, uniqueness, consistency, validity) + one-click fixes | ② Quality & Cleaning |
| Missing values: placeholder → NaN, drop rows/cols, mean / median / mode / constant / ffill / bfill / interpolate / group-wise / KNN, "was missing" flags | ② toolbox → *Missing values* |
| Duplicates (whole row or subset, keep first / last / none) | ② toolbox → *Duplicates* |
| Outliers: IQR, Z-score, modified Z (MAD), percentile · cap / set-NaN / median / remove · live preview · business-rule ranges | ② toolbox → *Outliers* |
| Type correction (numeric from `$1,234`, datetime with mixed formats, boolean, category), whitespace / case clean-up, rename, drop | ② toolbox → *Data types* |
| Inconsistent categories: exact-variant + typo detection with editable mapping, rare-level grouping | ② toolbox → *Inconsistent categories* |
| Transformations: log / log1p / sqrt / Box-Cox / Yeo-Johnson, z-score / min-max / robust scaling, binning, one-hot / label encoding, date parts, derived columns | ② toolbox → *Transformations* |
| **Undo / Redo / Reset**, activity log with pandas code per step | top bar (Ctrl+Z / Ctrl+Y) · ② Activity log |
| **Univariate**, **bivariate** (num×num, cat×num, cat×cat – auto-selected tests), **Pearson correlation** (+ Spearman / Kendall, target view, multicollinearity warnings), **time series** (trend, moving average, growth, seasonality, day-of-week) | ③ Explore |
| **Auto-generated insights and plain-language explanations** next to every analysis | ③ Explore (right-hand panel) + *Auto insights* |
| Histogram, box, violin, scatter (+ marginals/trend), bar, line, area, pie, density heat-map, ECDF, pair-plot, 3-D scatter, correlation / pivot heat-map, facets | ④ Chart Builder |
| **PNG / interactive-HTML download of any chart** | ⬇ buttons on every chart card |
| **Charts update automatically** after any cleaning step, undo/redo, reset or **global filter** (⚲ Filters) – including pinned charts | everywhere |
| Cleaned data (CSV / Excel / JSON), cleaning log, **reproducible Python script**, **HTML EDA report**, ZIP bundle | ⑤ Export |

## Suggested exercise (≈ 30 min)

1. Load **Lending**. Open *Quality & Cleaning*, read the issues, press **⚡ Apply all safe fixes**.
2. Fix the rest by hand: `age` outside 18-100 → *Range rule* → set to missing; impute `age`, `credit_score`, `annual_income` (median) and `dti_ratio` (group-wise by `loan_purpose`); cap income outliers with IQR.
3. Compare *before vs after* for `annual_income` and watch the 3-D cube turn from red/amber to blue.
4. In *Explore* find which numeric variables relate to `default` (Correlation → target `default`; Bivariate `default × credit_score`). Read the insight cards.
5. Filter `employment_status = Employed`, see how every chart changes, then **Make permanent** or clear.
6. Export the ZIP and run `cleaning_pipeline.py` on the raw CSV to reproduce your dataset.

## Project layout

```
app.py                 FastAPI app + REST API + downloads
sandbox/core.py        loaders, column kinds, filters, outlier maths, Session (undo / redo / reset)
sandbox/samples.py     synthetic Finance / Lending / Healthcare data with planted problems
sandbox/profiling.py   overview, describe, quality report, category clustering, 3-D cube payload
sandbox/cleaning.py    every cleaning / transformation operation (+ equivalent pandas code)
sandbox/eda.py         univariate, bivariate, correlation, time series, automatic insights (Plotly)
sandbox/charts.py      chart builder, missingness & before/after visuals (Plotly)
sandbox/export.py      CSV / Excel / JSON / log / script / HTML report / ZIP
static/                index.html · style.css · app.js (UI + Three.js cube)
```

## Notes & design choices

* Placeholders such as `N/A`, `None`, `?` are **not** silently converted on load, so learners can discover and handle them (pandas' default would hide them).
* "Safe" auto-fixes are non-destructive normalisations; imputation and outlier treatment are always an explicit learner decision.
* State is kept in server memory per browser session (cookie); up to 40 undo steps; files up to 100 MB / 1 M rows.
* Single-user / classroom tool – `derive column` evaluates pandas expressions; do not expose the server to untrusted users.
