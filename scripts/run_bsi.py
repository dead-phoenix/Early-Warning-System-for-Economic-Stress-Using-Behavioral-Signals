from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ews.bsi import compute_pca_bsi, compute_weighted_bsi
from ews.config import Config
from ews.data_load import DatasetSchema, infer_behavioral_columns, load_merged_monthly_csv
from ews.features import add_forward_unemployment_change
from ews.labels import add_known_shock_window, label_stress_event_from_forward_change


def main() -> None:
    cfg = Config()
    df = load_merged_monthly_csv(cfg.merged_data_csv, schema=DatasetSchema())
    df = add_forward_unemployment_change(df, horizon_months=cfg.horizon_months, out_col="unemp_change_fwd")
    df = df.dropna(subset=["unemp_change_fwd"]).reset_index(drop=True)

    economic_cols = [
        "unemployment_rate",
        "participation_rate",
        "employment_pop_ratio",
        "cpi_index",
        "cpi_yoy",
        "cpi_qoq",
        "wpi_index",
        "wpi_yoy",
        "wpi_qoq",
        "real_wage_growth",
        "personal_loans",
        "housing_loans_owner",
        "housing_loans_investor",
        "business_loans",
        "dwelling_approvals",
        "building_approvals",
    ]
    behavioral_cols = infer_behavioral_columns(df, economic_cols=economic_cols)

    # time-safe signal selection: first signal_select_frac of sample, abs corr vs unemployment level
    cutoff = int(len(df) * cfg.signal_select_frac)
    train0 = df.iloc[:cutoff].copy()
    corrs = {}
    for c in behavioral_cols:
        if train0[c].notna().sum() < 10:
            continue
        corrs[c] = float(train0[c].corr(train0["unemployment_rate"]))
    top = pd.Series(corrs).sort_values(key=lambda s: s.abs(), ascending=False).head(cfg.n_signals).index.tolist()

    X = df[top].ffill().bfill()
    train_X = X.iloc[:cutoff]

    # Define BSI as index (not model prediction)
    pca_res = compute_pca_bsi(train_X=train_X, X=X)
    w_res = compute_weighted_bsi(train_X=train_X, X=X, target_train=train0["unemployment_rate"])

    out = df.copy()
    out["bsi_pca"] = pca_res.bsi.values
    out["bsi_weighted"] = w_res.bsi.values

    out = label_stress_event_from_forward_change(out, threshold_pp=cfg.stress_threshold_pp)
    out = add_known_shock_window(out)

    Path("data").mkdir(exist_ok=True)
    out_path = Path("data") / "data_with_bsi.csv"
    out.to_csv(out_path, index=False)

    # save contributions (small-ish)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pca_res.contributions.to_csv(cfg.tables_dir / "bsi_pca_contributions.csv", index=False)
    w_res.contributions.to_csv(cfg.tables_dir / "bsi_weighted_contributions.csv", index=False)
    pca_res.weights.to_csv(cfg.tables_dir / "bsi_pca_weights.csv")
    w_res.weights.to_csv(cfg.tables_dir / "bsi_weighted_weights.csv")

    print(f"Saved: {out_path}")
    print(f"Saved: {cfg.tables_dir / 'bsi_pca_contributions.csv'}")
    print(f"Saved: {cfg.tables_dir / 'bsi_weighted_contributions.csv'}")


if __name__ == "__main__":
    main()

