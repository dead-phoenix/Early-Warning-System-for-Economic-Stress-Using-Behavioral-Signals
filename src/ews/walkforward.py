from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TaskType = Literal["regression", "classification"]


@dataclass(frozen=True)
class WalkForwardResult:
    dates: pd.Series
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray | None = None


def walk_forward_fit_predict(
    df: pd.DataFrame,
    *,
    date_col: str,
    feature_cols: list[str],
    target_col: str,
    min_train_size: int,
    model_factory: Callable[[], BaseEstimator],
    task: TaskType = "regression",
) -> WalkForwardResult:
    """
    Expanding-window walk-forward.
    - Fits scaler+model only on past data each step (no leakage).
    - For classification returns predicted probability of class 1 in y_prob.
    """
    dates = []
    y_true = []
    y_pred = []
    y_prob = []

    X_all = df[feature_cols].copy()
    y_all = df[target_col].copy()

    for t in range(min_train_size, len(df)):
        X_train = X_all.iloc[:t]
        y_train = y_all.iloc[:t]
        X_test = X_all.iloc[t : t + 1]
        y_test = y_all.iloc[t : t + 1]

        pipe = Pipeline([("scaler", StandardScaler()), ("model", model_factory())])
        pipe.fit(X_train, y_train)

        if task == "classification":
            prob = pipe.predict_proba(X_test)[0, 1]
            pred = int(prob >= 0.5)
            y_prob.append(prob)
            y_pred.append(pred)
        else:
            pred = float(pipe.predict(X_test)[0])
            y_pred.append(pred)

        dates.append(df[date_col].iloc[t])
        y_true.append(float(y_test.iloc[0]))

    return WalkForwardResult(
        dates=pd.Series(dates),
        y_true=np.array(y_true, dtype=float),
        y_pred=np.array(y_pred, dtype=float),
        y_prob=np.array(y_prob, dtype=float) if y_prob else None,
    )
