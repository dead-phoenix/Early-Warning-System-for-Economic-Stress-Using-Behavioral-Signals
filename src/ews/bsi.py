from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BSIResult:
    bsi: pd.Series
    contributions: pd.DataFrame  # per-term contribution per timestamp
    weights: pd.Series  # term weights/loadings aligned to contributions columns


def _zscore_frame(train_X: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    scaler.fit(train_X)
    Z = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    return Z, scaler


def compute_weighted_bsi(
    train_X: pd.DataFrame,
    X: pd.DataFrame,
    *,
    target_train: pd.Series | np.ndarray | None = None,
    weights: pd.Series | None = None,
) -> BSIResult:
    """
    Weighted BSI: zscore(term) * weight(term), summed across terms.

    If weights not provided, and target_train provided, weights are abs(corr(term, target_train))
    computed on train_X only (time-safe when called inside walk-forward).
    """
    Z, _ = _zscore_frame(train_X, X)

    if weights is None:
        if target_train is None:
            raise ValueError("Provide `weights` or `target_train` to estimate weights from training data.")
        y = pd.Series(target_train, index=train_X.index)
        w = {}
        for c in train_X.columns:
            valid = train_X[c].notna() & y.notna()
            if valid.sum() < 10:
                w[c] = 0.0
            else:
                w[c] = float(abs(train_X.loc[valid, c].corr(y.loc[valid])))
        weights = pd.Series(w).astype(float)
        if weights.sum() > 0:
            weights = weights / weights.sum()
    else:
        weights = weights.reindex(train_X.columns).fillna(0.0)
        if weights.sum() > 0:
            weights = weights / weights.sum()

    contrib = Z.mul(weights, axis=1)
    bsi = contrib.sum(axis=1)
    return BSIResult(bsi=bsi, contributions=contrib, weights=weights)


def compute_pca_bsi(train_X: pd.DataFrame, X: pd.DataFrame) -> BSIResult:
    """
    PCA-1 BSI: first principal component of standardized terms fit on train_X only.
    Contributions are zscore(term) * loading(term).
    """
    Z_train, scaler = _zscore_frame(train_X, train_X)
    Z, _ = _zscore_frame(train_X, X)

    pca = PCA(n_components=1)
    pca.fit(Z_train.values)
    loading = pd.Series(pca.components_[0], index=train_X.columns, dtype=float)

    # orient so that higher BSI means higher average zscore across terms (stable sign convention)
    if loading.sum() < 0:
        loading = -loading

    contrib = Z.mul(loading, axis=1)
    bsi = contrib.sum(axis=1)
    return BSIResult(bsi=bsi, contributions=contrib, weights=loading)
