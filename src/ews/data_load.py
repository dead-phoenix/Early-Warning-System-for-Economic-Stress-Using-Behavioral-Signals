from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class DatasetSchema:
    date_col: str = "date"
    unemployment_col: str = "unemployment_rate"


def load_merged_monthly_csv(path: Path, schema: DatasetSchema = DatasetSchema()) -> pd.DataFrame:
    df = pd.read_csv(path)
    if schema.date_col not in df.columns:
        raise ValueError(f"Missing required column: {schema.date_col!r}")
    df[schema.date_col] = pd.to_datetime(df[schema.date_col])
    df = df.sort_values(schema.date_col).reset_index(drop=True)
    if schema.unemployment_col not in df.columns:
        raise ValueError(f"Missing required column: {schema.unemployment_col!r}")
    return df


def infer_behavioral_columns(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    economic_cols: Iterable[str] | None = None,
) -> list[str]:
    if economic_cols is None:
        economic_cols = []
    exclude = set([date_col, *economic_cols])
    return [c for c in df.columns if c not in exclude]
