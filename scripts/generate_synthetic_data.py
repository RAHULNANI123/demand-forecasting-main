"""
Generate a synthetic stand-in for the Kaggle "Store Item Demand Forecasting
Challenge" dataset (https://www.kaggle.com/c/demand-forecasting-kernels-only).

This is NOT the real competition data. It exists so the notebooks in this repo
can be run end-to-end (for testing / demoing the pipeline) without needing a
Kaggle account. Metrics computed on this synthetic data will NOT match the
numbers reported in the README, which come from the real dataset.

It reproduces the structural properties described in the README so the code
behaves the same way it does on the real data:
  - 10 stores x 50 items, daily, 2013-01-01 through 2017-12-31 (train)
  - Q1 2018 (90 days) x 500 store-item combos (test)
  - store/item effects are ~multiplicative (separable), so a single model
    with store/item as categorical features should outperform 500
    independent per-series models
  - weekly seasonality (weekend > weekday) and yearly seasonality
    (summer > winter)
  - irregular (non-monotonic) year-over-year growth
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

N_STORES = 10
N_ITEMS = 50
TRAIN_START = "2013-01-01"
TRAIN_END = "2017-12-31"
TEST_START = "2018-01-01"
TEST_END = "2018-03-31"  # 90 days

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def _year_multiplier(year: int) -> float:
    # Irregular YoY growth, deliberately not a smooth decline, mirroring the
    # "re-acceleration in 2016" pattern described in the README.
    growth = {2013: 1.00, 2014: 1.150, 2015: 1.150 * 1.044,
              2016: 1.150 * 1.044 * 1.086, 2017: 1.150 * 1.044 * 1.086 * 1.036}
    return growth.get(year, 1.0)


def _weekly_multiplier(dow: np.ndarray) -> np.ndarray:
    # Monday=0 ... Sunday=6. Sunday ~50% above Monday, smooth ramp between.
    base = np.array([1.00, 1.05, 1.08, 1.10, 1.15, 1.30, 1.50])
    return base[dow]


def _yearly_multiplier(day_of_year: np.ndarray, is_leap: np.ndarray) -> np.ndarray:
    # Smooth annual cycle peaking in July, trough in January (~2x amplitude).
    denom = np.where(is_leap, 366.0, 365.0)
    return 1.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 80) / denom)


def build_panel(start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    stores = np.arange(1, N_STORES + 1)
    items = np.arange(1, N_ITEMS + 1)

    idx = pd.MultiIndex.from_product([dates, stores, items],
                                      names=["date", "store", "item"])
    df = pd.DataFrame(index=idx).reset_index()

    # Multiplicative store and item effects -> near-perfect separability,
    # matching the "profile correlation ~0.9998" finding in the README.
    store_effect = pd.Series(RNG.uniform(0.6, 1.6, N_STORES), index=stores)
    item_effect = pd.Series(RNG.uniform(0.3, 2.5, N_ITEMS), index=items)

    df["store_eff"] = df["store"].map(store_effect)
    df["item_eff"] = df["item"].map(item_effect)

    dow = df["date"].dt.dayofweek.to_numpy()
    doy = df["date"].dt.dayofyear.to_numpy()
    leap = df["date"].dt.is_leap_year.to_numpy()
    year = df["date"].dt.year.to_numpy()

    year_mult = np.array([_year_multiplier(y) for y in year])
    week_mult = _weekly_multiplier(dow)
    year_cycle_mult = _yearly_multiplier(doy, leap)

    base_level = 8.0
    mean_sales = (base_level * df["store_eff"] * df["item_eff"]
                  * year_mult * week_mult * year_cycle_mult)

    # Poisson noise gives realistic small-integer daily counts.
    df["sales"] = RNG.poisson(np.clip(mean_sales, 0.1, None))

    return df[["date", "store", "item", "sales"]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = build_panel(TRAIN_START, TRAIN_END)
    train["date"] = train["date"].dt.strftime("%Y-%m-%d")
    train.to_csv(OUT_DIR / "train.csv", index=False)

    test_dates = pd.date_range(TEST_START, TEST_END, freq="D")
    stores = np.arange(1, N_STORES + 1)
    items = np.arange(1, N_ITEMS + 1)
    test_idx = pd.MultiIndex.from_product([test_dates, stores, items],
                                           names=["date", "store", "item"])
    test = pd.DataFrame(index=test_idx).reset_index()
    test.insert(0, "id", range(len(test)))
    test["date"] = test["date"].dt.strftime("%Y-%m-%d")
    test.to_csv(OUT_DIR / "test.csv", index=False)

    sample_submission = test[["id"]].copy()
    sample_submission["sales"] = 0
    sample_submission.to_csv(OUT_DIR / "sample_submission.csv", index=False)

    print(f"train.csv:  {len(train):,} rows  ({train['date'].min()} to {train['date'].max()})")
    print(f"test.csv:   {len(test):,} rows   ({test['date'].min()} to {test['date'].max()})")
    print(f"Wrote files to {OUT_DIR}")


if __name__ == "__main__":
    main()
