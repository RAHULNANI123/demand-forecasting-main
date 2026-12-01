"""
Shared feature engineering used by notebooks 02, 04, and 05.

Kept as a plain module (rather than re-implemented per notebook) so the
leak-safe target-encoding logic exists in exactly one place. See the README
section "A second caught issue: validation leakage in the aggregate-encoding
features" for why `fit_target_encodings` takes an explicit `cutoff_date`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Lag features start at 91 days, not 1, because the forecast horizon is 90
# days (Q1 2018). A lag shorter than the horizon would require recursive
# (multi-step) forecasting; lags >= horizon can be computed directly for
# every day of the forecast window in one shot.
LAG_DAYS = [91, 98, 105, 112, 119, 126, 182, 364]
ROLLING_WINDOWS = [7, 28, 90]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year.astype("int32")       # kept NUMERIC, not categorical
    df["month"] = df["date"].dt.month.astype("int8")
    df["day"] = df["date"].dt.day.astype("int8")
    df["dayofweek"] = df["date"].dt.dayofweek.astype("int8")
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype("int8")
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds lag_{n} and rolling mean/std features, computed per store-item
    series and shifted so nothing after the target day is ever used."""
    df = df.sort_values(["store", "item", "date"]).copy()
    grp = df.groupby(["store", "item"], sort=False)["sales"]

    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = grp.shift(lag)

    # Rolling stats computed on top of the lag_91 series, so the most recent
    # value contributing to any rolling window is still >= 91 days old.
    base_shifted = grp.shift(LAG_DAYS[0])
    for window in ROLLING_WINDOWS:
        df[f"rolling_mean_{window}"] = (
            base_shifted.groupby([df["store"], df["item"]])
            .rolling(window, min_periods=max(3, window // 4))
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )
        df[f"rolling_std_{window}"] = (
            base_shifted.groupby([df["store"], df["item"]])
            .rolling(window, min_periods=max(3, window // 4))
            .std()
            .reset_index(level=[0, 1], drop=True)
        )
    return df


def fit_target_encodings(df: pd.DataFrame, cutoff_date: str) -> dict[str, pd.Series]:
    """Fits every aggregate/target encoding using ONLY rows strictly before
    `cutoff_date`. Passing the validation-window start as `cutoff_date`
    prevents the leakage described in the README: encodings must never be
    computed over rows they will later be used to help predict."""
    fit_df = df[df["date"] < pd.Timestamp(cutoff_date)]

    encodings = {
        "store_mean": fit_df.groupby("store")["sales"].mean(),
        "item_mean": fit_df.groupby("item")["sales"].mean(),
        "store_item_mean": fit_df.groupby(["store", "item"])["sales"].mean(),
        "store_item_dow_mean": fit_df.groupby(["store", "item", fit_df["date"].dt.dayofweek])["sales"].mean(),
        "store_item_dow_std": fit_df.groupby(["store", "item", fit_df["date"].dt.dayofweek])["sales"].std(),
        "store_item_month_mean": fit_df.groupby(["store", "item", fit_df["date"].dt.month])["sales"].mean(),
        "store_item_month_std": fit_df.groupby(["store", "item", fit_df["date"].dt.month])["sales"].std(),
    }
    return encodings


def apply_target_encodings(df: pd.DataFrame, encodings: dict[str, pd.Series]) -> pd.DataFrame:
    df = df.copy()
    global_mean = encodings["store_item_mean"].mean()

    df["store_mean"] = df["store"].map(encodings["store_mean"])
    df["item_mean"] = df["item"].map(encodings["item_mean"])
    df["store_item_mean"] = df.set_index(["store", "item"]).index.map(encodings["store_item_mean"])

    dow_idx = pd.MultiIndex.from_arrays([df["store"], df["item"], df["dayofweek"]])
    df["store_item_dow_mean"] = dow_idx.map(encodings["store_item_dow_mean"])
    df["store_item_dow_std"] = dow_idx.map(encodings["store_item_dow_std"])

    month_idx = pd.MultiIndex.from_arrays([df["store"], df["item"], df["month"]])
    df["store_item_month_mean"] = month_idx.map(encodings["store_item_month_mean"])
    df["store_item_month_std"] = month_idx.map(encodings["store_item_month_std"])

    encoded_cols = ["store_mean", "item_mean", "store_item_mean",
                     "store_item_dow_mean", "store_item_dow_std",
                     "store_item_month_mean", "store_item_month_std"]
    for col in encoded_cols:
        df[col] = df[col].fillna(global_mean)
    return df


def build_feature_matrix(df: pd.DataFrame, encoding_cutoff_date: str) -> pd.DataFrame:
    """Full pipeline: calendar + lag/rolling + leak-safe target encodings."""
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df)
    encodings = fit_target_encodings(df, encoding_cutoff_date)
    df = apply_target_encodings(df, encodings)
    return df


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    diff = np.zeros_like(denom, dtype=float)
    np.divide(
        np.abs(y_true - y_pred),
        denom,
        out=diff,
        where=denom != 0,
    )
    return float(200.0 * np.mean(diff))
