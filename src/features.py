"""Shared feature construction for phase-1 baselines and the phase-2 GPU models.

Leakage controls
----------------
Target: day-ahead price for delivery hour t (EUR/MWh). The day-ahead auction
for delivery day D clears around midday on D-1, so at forecast time we may use

* TSO day-ahead forecasts for hour t (load, wind, solar) -- with the caveat
  documented in the README: SMARD archives the forecast values without a
  publication vintage, so we cannot prove these are exactly the values that
  were public before the auction. Phase 1 is therefore framed as day-ahead
  price-formation / scenario forecasting, not a tradable system.
* prices from delivery days up to D-1, i.e. lags of 24h and more, and rolling
  statistics computed on prices shifted by at least 24h;
* calendar information for hour t.

Actual (realised) load/generation for hour t is never used as a feature; it
is kept in the dataset for EDA and error analysis only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "price_eur_mwh"

EXOG_FEATURES = [
    "fc_load_mw", "fc_wind_onshore_mw", "fc_wind_offshore_mw", "fc_solar_mw",
    "fc_wind_solar_mw", "fc_residual_load_mw", "fc_renewable_share",
]
CALENDAR_FEATURES = [
    "hour", "dow", "month", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
LAG_FEATURES = [
    "price_lag_24", "price_lag_48", "price_lag_168",
    "price_roll_mean_24", "price_roll_std_24",
    "price_roll_mean_168", "fc_residual_lag_24", "fc_residual_lag_168",
]
FEATURES = EXOG_FEATURES + CALENDAR_FEATURES + LAG_FEATURES


def _easter(year: int) -> pd.Timestamp:
    """Gregorian computus -> Easter Sunday."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def german_federal_holidays(years) -> set:
    """Nationwide German public holidays (regional ones are ignored)."""
    days = set()
    for y in years:
        easter = _easter(y)
        fixed = [(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)]
        days.update(pd.Timestamp(year=y, month=m, day=d).date() for m, d in fixed)
        for offset in (-2, 1, 39, 50):  # Good Friday, Easter Mon, Ascension, Whit Mon
            days.add((easter + pd.Timedelta(days=offset)).date())
    return days


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with calendar + lag features; index stays UTC hourly."""
    out = df.copy()
    berlin = out.index.tz_convert("Europe/Berlin")
    out["hour"] = berlin.hour
    out["dow"] = berlin.day_of_week
    out["month"] = berlin.month
    out["is_weekend"] = (berlin.day_of_week >= 5).astype(int)
    holidays = german_federal_holidays(range(berlin.year.min(), berlin.year.max() + 1))
    out["is_holiday"] = np.array([d in holidays for d in berlin.date], dtype=int)
    out["hour_sin"] = np.sin(2 * np.pi * berlin.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * berlin.hour / 24)
    out["doy_sin"] = np.sin(2 * np.pi * berlin.day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * berlin.day_of_year / 365.25)

    price = out[TARGET]
    out["price_lag_24"] = price.shift(24)
    out["price_lag_48"] = price.shift(48)
    out["price_lag_168"] = price.shift(168)
    shifted = price.shift(24)  # nothing from the delivery day itself
    out["price_roll_mean_24"] = shifted.rolling(24).mean()
    out["price_roll_std_24"] = shifted.rolling(24).std()
    out["price_roll_mean_168"] = shifted.rolling(168).mean()
    out["fc_residual_lag_24"] = out["fc_residual_load_mw"].shift(24)
    out["fc_residual_lag_168"] = out["fc_residual_load_mw"].shift(168)
    return out


def split_masks(df: pd.DataFrame):
    """Time-based split on Berlin dates: train <=2024, val 2025, test 2026+."""
    dates = df["date_berlin"]
    train = dates <= "2024-12-31"
    val = (dates >= "2025-01-01") & (dates <= "2025-12-31")
    test = dates >= "2026-01-01"
    return train, val, test


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp_utc"], index_col="timestamp_utc")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.sort_index()
