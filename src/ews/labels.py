from __future__ import annotations

import numpy as np
import pandas as pd


def label_stress_event_from_forward_change(
    df: pd.DataFrame,
    *,
    forward_change_col: str = "unemp_change_fwd",
    threshold_pp: float = 0.2,
    out_col: str = "stress_event",
) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = (out[forward_change_col] > threshold_pp).astype(int)
    return out


def label_turning_point_up(
    df: pd.DataFrame,
    *,
    unemployment_col: str = "unemployment_rate",
    smooth_window: int = 3,
    min_rise_pp: float = 0.2,
    rise_horizon: int = 5,
    out_col: str = "turning_point_up",
) -> pd.DataFrame:
    """
    Simple, documented rule:
    - Smooth unemployment with rolling mean (window=smooth_window)
    - Turning point up at time t if smoothed series has a local minimum at t
      and rises by at least min_rise_pp within next rise_horizon months.
    """
    out = df.copy()
    u = out[unemployment_col].astype(float)
    us = u.rolling(smooth_window, center=True, min_periods=1).mean()

    prev_ = us.shift(1)
    next_ = us.shift(-1)
    local_min = (us <= prev_) & (us < next_)

    future_max = us.shift(-1).rolling(rise_horizon, min_periods=1).max()
    rise = (future_max - us) >= min_rise_pp

    out[out_col] = (local_min & rise).astype(int)
    return out


def add_known_shock_window(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    covid_start: str = "2020-03-01",
    covid_end: str = "2021-12-31",
    out_col: str = "shock_covid",
) -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out[date_col])
    out[out_col] = ((d >= pd.Timestamp(covid_start)) & (d <= pd.Timestamp(covid_end))).astype(int)
    return out
