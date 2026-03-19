from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ews.config import Config
from ews.data_load import load_merged_monthly_csv
from ews.evaluation import compute_early_warning_metrics, lead_times
from ews.features import add_forward_unemployment_change, add_lagged_column
from ews.labels import add_known_shock_window, label_stress_event_from_forward_change, label_turning_point_up
from ews.plots import (
    plot_bsi_vs_unemployment,
    plot_contributions_heatmap,
    plot_lead_time_hist,
    plot_pr_curve_placeholder,
    plot_rolling_stability,
)
from ews.walkforward import walk_forward_fit_predict


def main() -> None:
    cfg = Config()
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)

    # Prefer the derived artifact if present
    data_with_bsi = Path("data") / "data_with_bsi.csv"
    if data_with_bsi.exists():
        df = pd.read_csv(data_with_bsi)
        df["date"] = pd.to_datetime(df["date"])
    else:
        df = load_merged_monthly_csv(cfg.merged_data_csv)
        df = add_forward_unemployment_change(df, horizon_months=cfg.horizon_months, out_col="unemp_change_fwd")
        df = df.dropna(subset=["unemp_change_fwd"]).reset_index(drop=True)

    # Labels
    if "unemp_change_fwd" not in df.columns:
        df = add_forward_unemployment_change(df, horizon_months=cfg.horizon_months, out_col="unemp_change_fwd")
    df = label_stress_event_from_forward_change(df, threshold_pp=cfg.stress_threshold_pp, out_col="stress_event")
    df = label_turning_point_up(df, out_col="turning_point_up")
    df = add_known_shock_window(df)

    # Warnings: use BSI threshold as simple warning system
    bsi_col = "bsi_pca" if "bsi_pca" in df.columns else None
    if bsi_col is None:
        raise RuntimeError("Missing BSI columns. Run `python scripts/run_bsi.py` first.")

    # binary warning: top 15% of BSI values (simple, interpretable)
    thr = float(df[bsi_col].quantile(0.85))
    df["warning_binary"] = (df[bsi_col] >= thr).astype(int)
    df["warning_score"] = df[bsi_col].astype(float)

    # Early warning metrics for stress events
    metrics = compute_early_warning_metrics(
        event=df["stress_event"],
        warning_score=df["warning_score"],
        warning_binary=df["warning_binary"],
        lookback=6,
        precision_k=12,
        max_lead=12,
    )

    # Optional walk-forward classifier: behavioral-only logistic on selected terms (if present)
    # If your merged file contains the named behavioral terms, this will run; otherwise we skip.
    candidate_terms = [
        "rent increase",
        "inflation",
        "cost of living",
        "st vincent de paul",
        "food bank",
        "centrelink",
        "bankruptcy",
        "salvation army",
        "buy now pay later",
        "credit card debt",
    ]
    available_terms = [c for c in candidate_terms if c in df.columns]
    pr_auc = metrics.pr_auc
    if len(available_terms) >= 5:
        cls_df = df.dropna(subset=["stress_event"]).copy()
        res = walk_forward_fit_predict(
            cls_df,
            date_col="date",
            feature_cols=available_terms,
            target_col="stress_event",
            min_train_size=cfg.min_train_size,
            model_factory=lambda: LogisticRegression(max_iter=500),
            task="classification",
        )
        if res.y_prob is not None and len(np.unique(res.y_true)) > 1:
            pr_auc = float(
                __import__("sklearn.metrics").metrics.average_precision_score(res.y_true.astype(int), res.y_prob)
            )

    # Save metrics table
    metrics_df = pd.DataFrame(
        [
            {
                "roc_auc": metrics.roc_auc,
                "pr_auc": metrics.pr_auc,
                "event_recall_lookback6": metrics.event_recall,
                "precision_at_12": metrics.precision_at_k,
                "median_lead_time_months": metrics.median_lead_time,
            }
        ]
    )
    metrics_df.to_csv(cfg.tables_dir / "early_warning_metrics.csv", index=False)

    # Figures
    plot_bsi_vs_unemployment(
        df,
        date_col="date",
        unemployment_col="unemployment_rate",
        bsi_col=bsi_col,
        event_col="stress_event",
        shock_col="shock_covid",
        out_path=cfg.figures_dir / "bsi_vs_unemployment.png",
    )

    # Contributions heatmap (from previously saved tables, if available)
    contrib_path = cfg.tables_dir / "bsi_pca_contributions.csv"
    if contrib_path.exists():
        contrib = pd.read_csv(contrib_path)
        plot_contributions_heatmap(contrib, out_path=cfg.figures_dir / "bsi_contributions_heatmap.png", top_n=12)

    leads = lead_times(df["stress_event"], df["warning_binary"], max_lead=12)
    plot_lead_time_hist(leads, out_path=cfg.figures_dir / "event_leadtime_hist.png")
    plot_pr_curve_placeholder(out_path=cfg.figures_dir / "classifier_pr_curve.png", pr_auc=pr_auc)

    # Rolling stability: use existing level-forecast walk-forward artifact if available
    wf_path = Path("data") / "walkforward_forecasts.csv"
    if wf_path.exists():
        wf = pd.read_csv(wf_path)
        wf["date"] = pd.to_datetime(wf["date"])
        pred_cols = {
            "Persistence": "pred_persistence",
            "Ridge+Lag": "pred_ridge_with_lag",
            "Ridge(beh)": "pred_ridge",
            "PCA_BSI_model": "pred_pca",
        }
        if "future_unemployment" in wf.columns:
            plot_rolling_stability(
                wf,
                date_col="date",
                actual_col="future_unemployment",
                pred_cols=pred_cols,
                window=24,
                out_path=cfg.figures_dir / "rolling_stability.png",
            )

    print("Saved tables/figures to reports/.")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()

