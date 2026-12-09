"""Probabilistic evaluation: proper scores, calibration diagnostics and match-level bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def ece(y, p, n_bins: int = 10) -> float:
    """Adaptive (equal-mass) expected calibration error."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic recalibration: y ~ a + b * logit(p). Perfect calibration gives a = 0, b = 1."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    rows = []
    for b in np.array_split(order, n_bins):
        if len(b):
            rows.append(dict(p_mean=p[b].mean(), y_mean=y[b].mean(), n=len(b),
                             se=np.sqrt(max(y[b].mean() * (1 - y[b].mean()), 1e-9) / len(b))))
    return pd.DataFrame(rows)


def scores(y, p, p_ref=None) -> dict:
    y = np.asarray(y)
    p = _clip(p)
    slope, intercept = calibration_slope_intercept(y, p)
    out = dict(
        n=len(y), goals=int(y.sum()), xg_sum=float(p.sum()),
        log_loss=log_loss(y, p, labels=[0, 1]), brier=brier_score_loss(y, p),
        auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        ece=ece(y, p), cal_slope=slope, cal_intercept=intercept,
    )
    if p_ref is not None:
        out["brier_skill"] = 1 - out["brier"] / brier_score_loss(y, _clip(p_ref))
    return out


def bootstrap_ci(df: pd.DataFrame, pred_cols: list[str], y_col: str = "goal", group_col: str = "match_id",
                 n_boot: int = 1000, seed: int = 0, metric: str = "log_loss") -> pd.DataFrame:
    """Match-level (cluster) bootstrap CIs for a metric, plus paired differences against the first column."""
    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).indices
    keys = np.array(list(groups))
    fn = {"log_loss": lambda y, p: log_loss(y, _clip(p), labels=[0, 1]),
          "brier": lambda y, p: brier_score_loss(y, _clip(p))}[metric]
    y_all = df[y_col].values
    P = {c: df[c].values for c in pred_cols}
    res = {c: [] for c in pred_cols}
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        for c in pred_cols:
            res[c].append(fn(y_all[idx], P[c][idx]))
    ref = np.array(res[pred_cols[0]])
    rows = []
    for c in pred_cols:
        a = np.array(res[c])
        d = a - ref
        rows.append(dict(model=c, point=fn(y_all, P[c]), lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5),
                         diff_vs_first=float(np.mean(d)), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5)))
    return pd.DataFrame(rows)
