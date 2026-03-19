from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class EarlyWarningMetrics:
    roc_auc: float | None
    pr_auc: float | None
    event_recall: float
    precision_at_k: float
    median_lead_time: float | None


def precision_at_k(warning_score: pd.Series, event: pd.Series, k: int) -> float:
    k = int(min(k, len(warning_score)))
    if k <= 0:
        return float("nan")
    top_idx = warning_score.sort_values(ascending=False).head(k).index
    return float(event.loc[top_idx].mean())


def event_recall_within_lookback(event: pd.Series, warning: pd.Series, lookback: int) -> float:
    """
    For each event time t (event[t]==1), count it as recalled if any warning occurred in [t-lookback, t-1].
    """
    event_idx = event.index[event == 1]
    if len(event_idx) == 0:
        return float("nan")
    recalled = 0
    for idx in event_idx:
        pos = event.index.get_loc(idx)
        start = max(0, pos - lookback)
        if warning.iloc[start:pos].max() >= 1:
            recalled += 1
    return float(recalled / len(event_idx))


def lead_times(event: pd.Series, warning: pd.Series, max_lead: int) -> list[int]:
    """
    For each event t, find smallest lead L in [1,max_lead] such that warning[t-L]==1.
    """
    leads = []
    event_idx = event.index[event == 1]
    for idx in event_idx:
        pos = event.index.get_loc(idx)
        found = None
        for L in range(1, max_lead + 1):
            if pos - L < 0:
                break
            if warning.iloc[pos - L] == 1:
                found = L
                break
        if found is not None:
            leads.append(found)
    return leads


def compute_early_warning_metrics(
    *,
    event: pd.Series,
    warning_score: pd.Series,
    warning_binary: pd.Series,
    lookback: int = 6,
    precision_k: int = 12,
    max_lead: int = 12,
) -> EarlyWarningMetrics:
    event = event.astype(int)

    roc = None
    pr = None
    if event.nunique() > 1:
        roc = float(roc_auc_score(event.values, warning_score.values))
        pr = float(average_precision_score(event.values, warning_score.values))

    er = event_recall_within_lookback(event, warning_binary.astype(int), lookback=lookback)
    pk = precision_at_k(warning_score, event, k=precision_k)

    leads = lead_times(event, warning_binary.astype(int), max_lead=max_lead)
    med_lead = float(np.median(leads)) if leads else None

    return EarlyWarningMetrics(roc_auc=roc, pr_auc=pr, event_recall=er, precision_at_k=pk, median_lead_time=med_lead)

