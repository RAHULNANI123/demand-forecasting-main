import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from features import (  # noqa: E402
    add_calendar_features,
    add_lag_and_rolling_features,
    apply_target_encodings,
    fit_target_encodings,
    smape,
)


def _toy_panel(days=130):
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rows = []
    for store in [1, 2]:
        for item in [1, 2]:
            for idx, date in enumerate(dates):
                rows.append(
                    {
                        "date": date,
                        "store": store,
                        "item": item,
                        "sales": idx + store * 10 + item,
                    }
                )
    return pd.DataFrame(rows)


def test_smape_handles_zero_denominator():
    assert smape(np.array([0]), np.array([0])) == 0.0
    assert round(smape(np.array([100]), np.array([110])), 6) == round(200 * 10 / 210, 6)


def test_calendar_features_keep_year_numeric():
    df = add_calendar_features(pd.DataFrame({"date": ["2018-01-01"]}))
    assert pd.api.types.is_integer_dtype(df["year"])
    assert not isinstance(df["year"].dtype, pd.CategoricalDtype)


def test_lag_features_do_not_use_recent_future_values():
    df = add_lag_and_rolling_features(_toy_panel())
    one_series = df[(df["store"] == 1) & (df["item"] == 1)].sort_values("date").reset_index(drop=True)

    row = one_series.iloc[91]
    expected_sales_91_days_ago = one_series.iloc[0]["sales"]
    assert row["lag_91"] == expected_sales_91_days_ago

    early_rows = one_series.iloc[:91]
    assert early_rows["lag_91"].isna().all()


def test_target_encodings_use_only_rows_before_cutoff():
    df = _toy_panel(days=20)
    cutoff = "2020-01-11"

    featured = add_calendar_features(df)
    encodings = fit_target_encodings(featured, cutoff_date=cutoff)

    manual = (
        featured[featured["date"] < pd.Timestamp(cutoff)]
        .groupby(["store", "item"])["sales"]
        .mean()
    )
    pd.testing.assert_series_equal(encodings["store_item_mean"].sort_index(), manual.sort_index())

    encoded = apply_target_encodings(featured, encodings)
    after_cutoff = encoded[
        (encoded["date"] >= pd.Timestamp(cutoff))
        & (encoded["store"] == 1)
        & (encoded["item"] == 1)
    ]
    assert (after_cutoff["store_item_mean"] == manual.loc[(1, 1)]).all()

