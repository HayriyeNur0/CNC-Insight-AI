"""Modeller, çapraz doğrulama ve metrikler."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

from . import config as C


def make_model(key: str):
    if key == "rf":
        return RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=10,   # model dosyasını küçük tutar
            n_jobs=-1,
            random_state=C.RANDOM_STATE,
        )
    if key == "gb":
        return GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=C.RANDOM_STATE,
        )
    raise ValueError(f"Bilinmeyen model: {key}")


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def cross_validate(df: pd.DataFrame, features: list[str], model_key: str):
    """Leave-one-experiment-out: her seferinde bir takım tamamen teste ayrılır.

    Döndürür: (fold metrikleri DataFrame, tüm satırlar için out-of-fold tahmin dizisi)
    """
    X, y, groups = df[features], df[C.TARGET], df[C.GROUP]
    oof = np.zeros(len(df))
    rows = []
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        model = make_model(model_key).fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        oof[test_idx] = pred
        rows.append({
            "test_takimi": groups.iloc[test_idx[0]],
            "n_test": len(test_idx),
            **metrics(y.iloc[test_idx], pred),
        })
    return pd.DataFrame(rows), oof
