# Store Item Demand Forecasting

A time-series forecasting project on 5 years of daily retail sales data, comparing a classical statistical approach (Prophet) against a gradient-boosted machine learning model (LightGBM), with results served through an interactive Streamlit dashboard.

> **Status:** ✅ Complete — EDA, feature engineering, both models, a formal model comparison, and the dashboard are all done. See **Key findings** below.

**🔴 [Live demo](https://demand-forecasting-iukc8rzmfkb2aepcipbmqt.streamlit.app/)** — runs on synthetic data with the same
structure as the real dataset (see [Dashboard data](#dashboard-data) below); the
**Key findings** section below has the results on the real Kaggle data.

## Overview

A retailer with **10 stores** and **50 items** wants to know: **how much of each item will each store sell over the next 90 days?** Accurate demand forecasts drive inventory planning, staffing, and cash flow — order too little and you lose sales; order too much and you tie up capital in unsold stock.

This project builds and compares two forecasting approaches on the same problem, then deploys the better-performing model behind an interactive dashboard so a planner could actually use it.

## Dataset

- **Source:** [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) (Kaggle)
- **Training data:** 913,000 daily observations, 10 stores × 50 items × 5 years (2013–2017)
- **Test data:** 45,000 rows — forecast target is Q1 2018 (90 days) for all 500 store-item combinations
- **Evaluation metric:** SMAPE (Symmetric Mean Absolute Percentage Error) — the competition's official metric

## Approach

1. **Exploratory analysis** — trend, weekly/yearly seasonality, and differences in sales patterns across stores and items
2. **Feature engineering** — calendar features (day-of-week, month, etc.), lag features (91+ days, chosen to avoid recursive forecasting over the 90-day test horizon), and rolling statistics
3. **Classical baseline (Prophet)** — fit on representative store-item series to establish an interpretable trend/seasonality baseline
4. **Machine learning model (LightGBM)** — a single model trained across all 500 series simultaneously, using store/item as categorical features alongside lag and rolling features
5. **Model comparison** — SMAPE on a held-out validation window (final 3 months of 2017), classical vs. ML, on a stratified 30-series sample
6. **Dashboard** — a Streamlit app serving the LightGBM model's forecasts, with store/item selection and historical trend context

## Repository structure

```
demand-forecasting/
├── data/
│   ├── raw/                   # train.csv, test.csv, sample_submission.csv
│   ├── processed/             # features.csv, submission.csv (generated — gitignored, see notebooks)
│   └── demo/                  # committed synthetic train.csv.gz + submission.csv, used
│                               # only as a fallback by dashboard/app.py (see below)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_prophet.ipynb
│   ├── 04_model_lightgbm.ipynb
│   └── 05_model_comparison.ipynb
├── models/
│   └── lgbm_model.pkl         # saved model artifact (gitignored)
├── images/                    # exported charts used in this README
├── dashboard/
│   └── app.py                 # Streamlit forecasting dashboard
├── report/
│   └── case_study.md          # business-audience write-up of findings
├── requirements.txt
└── README.md
```

## Tools

- **Python** — pandas, numpy for data wrangling
- **Prophet** — classical statistical baseline
- **LightGBM** — gradient-boosted trees for the production forecasting model
- **scikit-learn** — validation utilities, metrics
- **Matplotlib / Seaborn** — exploratory and diagnostic visualization
- **Streamlit + Plotly** — interactive forecasting dashboard

## How to reproduce

```bash
git clone <repo-url>
cd demand-forecasting
pip install -r requirements.txt

# The raw Kaggle competition files aren't tracked in this repo (see .gitignore) —
# download them into data/raw/ before running the notebooks:
#   https://www.kaggle.com/c/demand-forecasting-kernels-only/data
# You'll need train.csv, test.csv, and sample_submission.csv in data/raw/.

jupyter notebook notebooks/01_eda.ipynb
```

Run the notebooks in order (01 → 05); each one saves the artifacts the next one needs (`data/processed/features.csv`, `data/processed/submission.csv`, `models/lgbm_model.pkl`).

To run the dashboard once `04_model_lightgbm.ipynb` has produced `data/processed/submission.csv`:

```bash
streamlit run dashboard/app.py
```

## Dashboard data

`dashboard/app.py` prefers the real data (`data/raw/train.csv` +
`data/processed/submission.csv`) if present locally. Since the real Kaggle
data isn't tracked in this repo (license terms — see **How to reproduce**),
the [live demo](#store-item-demand-forecasting) instead falls back to
`data/demo/train.csv.gz` + `data/demo/submission.csv`: synthetic data with
the same shape (10 stores × 50 items) produced by
`scripts/generate_synthetic_data.py`, with a LightGBM forecast trained on it
using the same `scripts/features.py` pipeline as `04_model_lightgbm.ipynb`.
The dashboard shows a banner when it's running on this fallback. Numbers
there won't match the **Key findings** below — those come from the real
data.

## Key findings

**Data.** The dataset is unusually clean — all 500 store-item series have the full 1,826-day history with no gaps or missing values.

**Trend & seasonality.** Sales grow every year, but the YoY growth rate fluctuates rather than declining smoothly (+15.0% in 2014, +4.4% in 2015, +8.6% in 2016, +3.6% in 2017 — 2016 actually re-accelerated before falling again). Net effect across the window is weaker growth by 2017 than 2014, just not a monotonic slowdown. Both weekly seasonality (Sunday ~50% above Monday) and yearly seasonality (July ~2x January) are strong and consistent — not noise.

<p align="center">
  <img src="images/yearly_trend.png" width="49%" alt="Total yearly sales, 2013-2017">
  <img src="images/weekly_seasonality.png" width="49%" alt="Average sales by day of week">
</p>
<p align="center">
  <img src="images/yearly_seasonality.png" width="49%" alt="Average sales by month">
</p>

**Store/item structure.** Store and item effects are almost perfectly separable/multiplicative (profile correlation ≈ 0.9998) — a store that sells more of one item sells proportionally more of *every* item. This is the structural reason a single model with `store`/`item` as features works well, instead of needing 500 independent models.

<p align="center">
  <img src="images/store_profile_correlation.png" width="60%" alt="Store profile correlation heatmap">
</p>

**Model comparison** (stratified 30-series sample, held-out final 90 days of 2017, same SMAPE metric for both):

| Volume tier | Prophet (mean SMAPE) | LightGBM (mean SMAPE) | LightGBM win rate |
|---|---|---|---|
| Low  | 16.97% | 16.53% | 8/10 |
| Mid  | 12.41% | 11.53% | 9/10 |
| High | 9.87%  | 8.79%  | 10/10 |
| **Overall** | **13.08%** | **12.29%** | **27/30** |

*(Numbers above are from the most recent run of `05_model_comparison.ipynb`. LightGBM's default training is multi-threaded and not perfectly deterministic even with a fixed `random_state`, so the exact win count can shift by around ±1 series between runs — treat the tier-level pattern as the reliable takeaway, not the single-series tally.)*

<p align="center">
  <img src="images/model_comparison.png" width="70%" alt="Prophet vs LightGBM SMAPE by volume tier">
</p>

LightGBM wins on accuracy in every volume tier and is also the practical choice for the dashboard: one trained model covers all 500 series, versus one Prophet fit per series (~4 minutes to cover all 500 vs. under a minute for the single LightGBM fit). **Decision: LightGBM powers the dashboard.**

<p align="center">
  <img src="images/lightgbm_validation_sample.png" width="49%" alt="LightGBM validation forecast, sample series">
  <img src="images/lightgbm_feature_importance.png" width="49%" alt="LightGBM feature importance">
</p>

**A caught issue, left in as a note on process: the `year` categorical bug.** An early version of the LightGBM model encoded `year` as a categorical feature. Since the real test period (2018) is a year the model never saw in training, this produced a forecast ~13% *below* actual Q1 2017 — directly contradicting five straight years of positive Q1 growth. Keeping `year` numeric instead (so tree splits can extrapolate) fixed it, with validation-set accuracy on in-sample years essentially unchanged. Caught by comparing the aggregate forecast total against the historical year-over-year trend before trusting any per-series chart — now a permanent sanity-check cell in `04_model_lightgbm.ipynb`.

**A second caught issue: validation leakage in the aggregate-encoding features.** The `store_mean`, `item_mean`, `store_item_mean`, `store_item_dow_mean/std`, and `store_item_month_mean/std` features in `02_feature_engineering.ipynb` are fit on the full 2013–2017 training period. That period includes the Oct–Dec 2017 window later used as the validation holdout in `04_model_lightgbm.ipynb` and `05_model_comparison.ipynb` — so scoring LightGBM there was, at first, partly evaluating it on features that already encoded statistics from the same rows being predicted. Prophet uses none of these features, so this made the comparison unfair in LightGBM's favor (validation SMAPE was optimistic by about 0.15–0.2 points). Fixed by recomputing these features using only pre-validation data for both notebooks' validation splits; the table above reflects the corrected, leakage-safe numbers. The final production model and `submission.csv` were never affected by this, since Q1 2018 test rows never contributed to any aggregate in the first place.

**Volume-dependent accuracy.** Low-volume items score worse on SMAPE than high-volume ones, for both models. This is a property of a percentage-based metric on small numbers, not a modeling failure — worth stating explicitly so low-volume forecasts aren't misread as "the model doing badly."

## Author

**Masoud Kamali**
