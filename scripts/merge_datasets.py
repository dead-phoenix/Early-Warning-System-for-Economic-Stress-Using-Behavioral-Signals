"""
Merge ABS-style economic indicators with Google Trends monthly series.

Requires:
  - data/combined_indicators_complete.csv
  - data/google_trends/google_trends_combined.csv

Writes:
  - data/merged_economic_behavioral_data.csv
  - data/merged_data_metadata.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ECON_FILE = ROOT / "data" / "combined_indicators_complete.csv"
TRENDS_FILE = ROOT / "data" / "google_trends" / "google_trends_combined.csv"
OUTPUT_FILE = ROOT / "data" / "merged_economic_behavioral_data.csv"
METADATA_FILE = ROOT / "data" / "merged_data_metadata.txt"


def main() -> None:
    print("=" * 80)
    print("MERGING ECONOMIC + CPI/WPI + GOOGLE TRENDS DATASETS")
    print("=" * 80)

    print("\n1. Loading Economic Indicators...")
    econ_df = pd.read_csv(ECON_FILE)
    econ_df["date"] = pd.to_datetime(econ_df["date"], format="%d-%m-%Y", errors="coerce")
    econ_df = econ_df.dropna(subset=["date"])
    print(f"✓ Economic data shape: {econ_df.shape}")
    print(f"Date range: {econ_df['date'].min().date()} → {econ_df['date'].max().date()}")

    print("\n2. Loading Google Trends Data...")
    if not TRENDS_FILE.exists():
        raise FileNotFoundError(f"{TRENDS_FILE} not found!")
    trends_df = pd.read_csv(TRENDS_FILE)
    if "date" not in trends_df.columns:
        trends_df = trends_df.rename(columns={trends_df.columns[0]: "date"})
    trends_df["date"] = pd.to_datetime(trends_df["date"], format="%Y-%m-%d", errors="coerce")
    trends_df = trends_df.dropna(subset=["date"])
    print(f"✓ Trends data shape: {trends_df.shape}")

    print("\n3. Normalizing Dates → Month Start...")
    econ_df["date"] = econ_df["date"].dt.to_period("M").dt.to_timestamp()
    trends_df["date"] = trends_df["date"].dt.to_period("M").dt.to_timestamp()

    print("\n4. Building Master Monthly Timeline...")
    start_date = min(econ_df["date"].min(), trends_df["date"].min())
    end_date = max(econ_df["date"].max(), trends_df["date"].max())
    master_calendar = pd.DataFrame({"date": pd.date_range(start=start_date, end=end_date, freq="MS")})

    print("\n5. Merging Datasets...")
    merged_df = master_calendar.merge(econ_df, on="date", how="left").merge(trends_df, on="date", how="left")
    merged_df = merged_df.sort_values("date")

    print("\n6. Handling Missing Values...")
    econ_cols = [c for c in econ_df.columns if c != "date"]
    trend_cols = [c for c in trends_df.columns if c != "date"]
    merged_df[econ_cols] = merged_df[econ_cols].ffill()
    merged_df[trend_cols] = merged_df[trend_cols].fillna(0)

    print("\n7. Saving Dataset...")
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print(f"✓ Saved merged dataset → {OUTPUT_FILE}")

    metadata = f"""
MERGED DATASET METADATA
{'=' * 70}

Generated: {pd.Timestamp.now()}

OBSERVATIONS
{'=' * 70}
Rows: {len(merged_df)}
Columns: {len(merged_df.columns)}

DATE RANGE
{'=' * 70}
Start: {merged_df['date'].min()}
End: {merged_df['date'].max()}
"""
    METADATA_FILE.write_text(metadata, encoding="utf-8")
    print(f"✓ Metadata saved → {METADATA_FILE}")
    print("\n" + "=" * 80)
    print("MERGE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
