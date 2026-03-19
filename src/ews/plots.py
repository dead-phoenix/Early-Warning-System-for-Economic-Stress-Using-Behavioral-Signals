from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def plot_bsi_vs_unemployment(
    df: pd.DataFrame,
    *,
    date_col: str,
    unemployment_col: str,
    bsi_col: str,
    event_col: str | None,
    shock_col: str | None,
    out_path: Path,
) -> None:
    ensure_dirs(out_path.parent)
    sns.set_style("whitegrid")
    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.plot(df[date_col], df[unemployment_col], color="black", linewidth=2.2, label="Unemployment (%)")
    ax1.set_ylabel("Unemployment rate (%)")

    ax2 = ax1.twinx()
    ax2.plot(df[date_col], df[bsi_col], color="tab:blue", linewidth=2, alpha=0.85, label="BSI (index)")
    ax2.set_ylabel("BSI (index units)")

    if shock_col and shock_col in df.columns:
        shock = df[shock_col].astype(int) == 1
        if shock.any():
            ax1.axvspan(df.loc[shock, date_col].min(), df.loc[shock, date_col].max(), alpha=0.12, color="red", label="Shock window")

    if event_col and event_col in df.columns:
        ev = df[event_col].astype(int) == 1
        ax1.scatter(df.loc[ev, date_col], df.loc[ev, unemployment_col], color="tab:red", s=30, label="Stress event")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title("Behavioral Stress Index vs Unemployment")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_contributions_heatmap(contrib: pd.DataFrame, *, out_path: Path, top_n: int = 12) -> None:
    ensure_dirs(out_path.parent)
    sns.set_style("whitegrid")
    # pick terms by average absolute contribution
    cols = contrib.abs().mean().sort_values(ascending=False).head(top_n).index
    data = contrib[cols].copy()
    # downsample if too wide (monthly is fine, but keep readability)
    plt.figure(figsize=(14, 6))
    sns.heatmap(data.T, cmap="RdBu_r", center=0)
    plt.title("BSI term contributions (top terms)")
    plt.xlabel("Time")
    plt.ylabel("Term")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_lead_time_hist(leads: list[int], *, out_path: Path) -> None:
    ensure_dirs(out_path.parent)
    plt.figure(figsize=(10, 5))
    if len(leads) == 0:
        plt.text(0.5, 0.5, "No lead times observed", ha="center", va="center")
    else:
        plt.hist(leads, bins=range(1, max(leads) + 2), align="left", rwidth=0.85)
        plt.xlabel("Lead time (months)")
        plt.ylabel("Count (events recalled)")
    plt.title("Lead time distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_pr_curve_placeholder(*, out_path: Path, pr_auc: float | None) -> None:
    """
    Minimal placeholder plot so the repo always produces the expected artifact even
    if the user chooses not to run classifier scoring in a given run.
    """
    ensure_dirs(out_path.parent)
    plt.figure(figsize=(6, 4))
    plt.axis("off")
    label = "PR AUC: N/A" if pr_auc is None else f"PR AUC: {pr_auc:.3f}"
    plt.text(0.5, 0.5, label, ha="center", va="center")
    plt.title("Classifier PR curve")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_rolling_stability(
    df: pd.DataFrame,
    *,
    date_col: str,
    actual_col: str,
    pred_cols: dict[str, str],
    window: int,
    out_path: Path,
) -> None:
    ensure_dirs(out_path.parent)
    sns.set_style("whitegrid")
    plt.figure(figsize=(14, 6))
    for label, col in pred_cols.items():
        if col not in df.columns:
            continue
        rolling_corr = df[col].rolling(window).corr(df[actual_col])
        plt.plot(df[date_col], rolling_corr, linewidth=2, alpha=0.8, label=label)
    plt.axhline(0, color="black", linewidth=1, alpha=0.6)
    plt.title(f"Rolling {window}-month correlation (stability)")
    plt.ylabel("Correlation")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
