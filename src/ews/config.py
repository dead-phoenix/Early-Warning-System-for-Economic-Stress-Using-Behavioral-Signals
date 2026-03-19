from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    project_root: Path = Path(".")

    # Core data inputs (derived artifacts should exist in-repo)
    merged_data_csv: Path = Path("data") / "merged_economic_behavioral_data.csv"

    # Core modeling defaults
    horizon_months: int = 5
    min_train_size: int = 60

    # Stress event labeling
    stress_threshold_pp: float = 0.2  # percentage points change in unemployment over horizon

    # Signal selection (time-safe)
    signal_select_frac: float = 0.4
    n_signals: int = 10

    # Outputs
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports") / "figures"
    tables_dir: Path = Path("reports") / "tables"
