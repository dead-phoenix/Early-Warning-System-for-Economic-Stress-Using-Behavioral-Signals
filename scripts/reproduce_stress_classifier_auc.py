"""
Walk-forward logistic regression on behavioral Google Trends terms predicting
forward stress events (large unemployment increases). Reproduces the headline
ROC AUC reported in the README (~0.73 on the current merged dataset).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

HORIZON = 5
MIN_TRAIN_SIZE = 60
STRESS_THRESHOLD_PP = 0.2

BEHAVIORAL_FEATURES = [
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


def main() -> None:
    path = ROOT / "data" / "merged_economic_behavioral_data.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["unemp_change"] = df["unemployment_rate"].shift(-HORIZON) - df["unemployment_rate"]
    df = df.dropna(subset=["unemp_change"]).reset_index(drop=True)
    df["stress_event"] = (df["unemp_change"] > STRESS_THRESHOLD_PP).astype(int)

    X = df[BEHAVIORAL_FEATURES]
    y = df["stress_event"]

    probs: list[float] = []
    actuals: list[int] = []

    for t in range(MIN_TRAIN_SIZE, len(X)):
        X_train, y_train = X.iloc[:t], y.iloc[:t]
        X_test, y_test = X.iloc[t : t + 1], y.iloc[t : t + 1]
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logit", LogisticRegression(max_iter=500)),
            ]
        )
        model.fit(X_train, y_train)
        probs.append(float(model.predict_proba(X_test)[0, 1]))
        actuals.append(int(y_test.values[0]))

    auc = roc_auc_score(np.array(actuals), np.array(probs))
    print(f"Walk-forward ROC AUC (behavioral stress classifier): {auc:.4f}")
    print(f"Out-of-sample steps: {len(probs)}")


if __name__ == "__main__":
    main()
