"""Gradient-boosted xG with monotonic constraints (scikit-learn HistGradientBoostingClassifier).

* native categorical splits for body part, technique, shot type, play pattern, assist type, previous action
* monotonic constraints encode football knowledge (xG falls with distance, rises with the unblocked goal fraction,
  ...), which regularises the model in sparse regions such as long-range headers
* hyper-parameters are tuned by grouped (match-level) cross-validation, so no match is in both train and validation
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .features import MONOTONE, model_columns


def prepare_X(df: pd.DataFrame, num: list[str], cat: list[str], categories: dict | None = None):
    X = df[num + cat].copy()
    cats = {}
    for c in cat:
        levels = categories[c] if categories else sorted(X[c].astype(str).unique())
        X[c] = pd.Categorical(X[c].astype(str), categories=levels)
        cats[c] = levels
    for c in num:
        X[c] = X[c].astype(float)
    return X, cats


def make_gbm(params: dict, num: list[str], cat: list[str], seed: int = 0) -> HistGradientBoostingClassifier:
    mono = [MONOTONE.get(c, 0) for c in num] + [0] * len(cat)
    return HistGradientBoostingClassifier(
        loss="log_loss",
        categorical_features="from_dtype",
        monotonic_cst=mono,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        max_iter=2000,
        random_state=seed,
        **params,
    )


PARAM_GRID = [
    dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2, max_features=mf)
    for lr in (0.03, 0.06)
    for leaves in (15, 31)
    for msl in (40, 120)
    for l2 in (0.0, 1.0)
    for mf in (0.6, 1.0)
]


def tune(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_configs: int = 12, n_splits: int = 5,
         seed: int = 0, verbose: bool = True) -> tuple[dict, pd.DataFrame]:
    num, cat = model_columns()
    X, _ = prepare_X(df, num, cat)
    rng = np.random.default_rng(seed)
    configs = [PARAM_GRID[i] for i in rng.choice(len(PARAM_GRID), n_configs, replace=False)]
    rows = []
    for k, params in enumerate(configs):
        losses = []
        for tr, va in GroupKFold(n_splits).split(X, y, groups):
            m = make_gbm(params, num, cat, seed).fit(X.iloc[tr], y[tr])
            losses.append(log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        rows.append(dict(**params, cv_log_loss=float(np.mean(losses))))
        if verbose:
            print(f"  config {k + 1}/{n_configs}: {rows[-1]['cv_log_loss']:.5f}  {params}", flush=True)
    res = pd.DataFrame(rows).sort_values("cv_log_loss")
    best = {k: v for k, v in res.iloc[0].items() if k != "cv_log_loss"}
    best["max_leaf_nodes"] = int(best["max_leaf_nodes"])
    best["min_samples_leaf"] = int(best["min_samples_leaf"])
    return best, res


def oof_predict(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray, params: dict, n_splits: int = 5,
                seed: int = 0) -> np.ndarray:
    num, cat = model_columns()
    X, _ = prepare_X(df, num, cat)
    oof = np.zeros(len(df))
    for tr, va in GroupKFold(n_splits).split(X, y, groups):
        assert not set(groups[tr]) & set(groups[va]), "match leakage between folds"
        m = make_gbm(params, num, cat, seed).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


class GBMxG:
    """Fitted GBM bundle that remembers category levels for scoring new data."""

    def __init__(self, params: dict, n_seeds: int = 3):
        self.params, self.n_seeds = params, n_seeds

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.num, self.cat = model_columns()
        X, self.categories = prepare_X(df, self.num, self.cat)
        self.models = [make_gbm(self.params, self.num, self.cat, s).fit(X, y) for s in range(self.n_seeds)]
        return self

    def X(self, df):
        return prepare_X(df, self.num, self.cat, self.categories)[0]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.X(df)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)


def baseline_logit(train: pd.DataFrame, y: np.ndarray):
    """Distance + angle logistic regression (the 'average global' reference model)."""
    cols = ["distance", "angle"]
    Xtr = np.column_stack([train[cols].values, np.log1p(train.distance.values)])
    lr = LogisticRegression(max_iter=1000).fit(Xtr, y)

    def predict(df):
        return lr.predict_proba(np.column_stack([df[cols].values, np.log1p(df.distance.values)]))[:, 1]

    return predict
