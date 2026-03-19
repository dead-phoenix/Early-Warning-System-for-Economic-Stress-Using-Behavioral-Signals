from __future__ import annotations

import pandas as pd


def add_forward_unemployment_change(
    df: pd.DataFrame,
    *,
    unemployment_col: str = "unemployment_rate",
    horizon_months: int = 5,
    out_col: str = "unemp_change_fwd",
) -> pd.DataFrame:
    out = df.copy()
    out[out_col] = out[unemployment_col].shift(-horizon_months) - out[unemployment_col]
    return out


def add_lagged_column(df: pd.DataFrame, col: str, *, lag: int = 1, out_col: str | None = None) -> pd.DataFrame:
    out = df.copy()
    out_col = out_col or f"{col}_lag{lag}"
    out[out_col] = out[col].shift(lag)
    return out


def month_start(df: pd.DataFrame, *, date_col: str = "date") -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col]).dt.to_period("M").dt.to_timestamp()
    return out
