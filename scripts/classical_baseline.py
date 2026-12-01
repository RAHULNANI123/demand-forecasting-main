"""
Classical (non-ML) per-series forecasting baseline.

Primary implementation: Facebook/Meta Prophet, matching the tool described
in the README. The official Prophet wheel for common platforms ships with a
prebuilt Stan binary, so `pip install prophet` is normally all that's
needed. On platforms/architectures without a matching prebuilt wheel,
Prophet needs a one-time `cmdstanpy.install_cmdstan()` build step (which
needs outbound network access); if that hasn't been done, this module falls
back automatically to statsmodels' Holt-Winters exponential smoothing (also
a standard classical baseline) so the surrounding pipeline can still be
exercised without a hard dependency on that build step.
"""
from __future__ import annotations

import warnings
import pandas as pd
import numpy as np

_PROPHET_OK = None


def _prophet_available() -> bool:
    global _PROPHET_OK
    if _PROPHET_OK is not None:
        return _PROPHET_OK
    try:
        from prophet import Prophet
        # Prophet only actually fails at *fit* time if cmdstan isn't built,
        # so do a minimal real fit here to test it properly rather than
        # just checking the import.
        test_df = pd.DataFrame({
            "ds": pd.date_range("2020-01-01", periods=30, freq="D"),
            "y": np.arange(30, dtype=float),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Prophet().fit(test_df)
        _PROPHET_OK = True
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a capability probe
        print(f"[classical_baseline] Prophet unavailable ({type(exc).__name__}: {exc}). "
              f"Falling back to statsmodels Holt-Winters for this run.")
        _PROPHET_OK = False
    return _PROPHET_OK


def fit_predict_series(dates: pd.Series, values: pd.Series,
                        forecast_periods: int) -> np.ndarray:
    """Fits a classical model on one store-item series and returns a point
    forecast for the next `forecast_periods` days."""
    if _prophet_available():
        from prophet import Prophet
        df = pd.DataFrame({"ds": pd.to_datetime(dates), "y": values.to_numpy()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                             daily_seasonality=False)
            model.fit(df)
        future = model.make_future_dataframe(periods=forecast_periods, include_history=False)
        forecast = model.predict(future)
        return np.clip(forecast["yhat"].to_numpy(), 0, None)

    # --- Fallback: Holt-Winters (statsmodels) ---
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = values.to_numpy(dtype=float)
    y_safe = np.clip(y, 1e-3, None)  # multiplicative seasonality needs > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y_safe, trend="add", seasonal="add", seasonal_periods=7,
            initialization_method="estimated",
        ).fit()
    forecast = model.forecast(forecast_periods)
    return np.clip(forecast, 0, None)
