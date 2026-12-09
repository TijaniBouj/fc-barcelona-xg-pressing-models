"""Pressure-success model: P(pressing team regains possession within 5 s | pressure onset context).

Trained on StatsBomb Pressure events with 360 context across the men's 360 pool (inspired by "valuing pressing"
work: Merckx et al. 2021; Robberechts et al.). Features use only what is known at the pressure onset, so the model
can be applied to pressures detected in tracking data (same geometry definitions).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

FEATURES = ["press_x", "press_y_abs", "duration", "counterpress", "carrier_dist", "n_press_5m", "n_support_10m",
            "n_carrier_mates_10m", "carrier_x_att"]


def build_training_table(ev: pd.DataFrame, fr360: pd.DataFrame) -> pd.DataFrame:
    """One row per Pressure event with a 360 frame, label = regain within 5 s."""
    ev = ev.sort_values(["match_id", "period", "t", "index"]).reset_index(drop=True)
    rows = []
    fr = fr360.groupby("id")
    fr_ids = set(fr360.id)
    for mid, e in ev.groupby("match_id", sort=False):
        ta = (e.period * 10000 + e.t).values
        pt = e.possession_team.values
        ids = e.id.values
        typ = e.type.values
        for i in np.flatnonzero(typ == "Pressure"):
            if ids[i] not in fr_ids:
                continue
            team = e.team.values[i]
            j = np.searchsorted(ta, ta[i] + 5.0, side="right")
            label = bool((pt[i + 1:j] == team).any())
            f = fr.get_group(ids[i])
            # 360 frame is in the presser's frame: presser team = teammate True; carrier = nearest opponent
            px, py = e.x.values[i], e.y.values[i]
            opp = f[~f.teammate]
            mates = f[f.teammate & ~f.actor]
            if opp.empty:
                continue
            dopp = np.hypot(opp.x - px, opp.y - py).values
            k = int(np.argmin(dopp))
            cx, cy = opp.x.values[k], opp.y.values[k]
            rows.append(dict(
                match_id=mid, id=ids[i], team=team, label=int(label),
                press_x=px, press_y_abs=abs(py - 40), duration=e.duration.values[i] or 0.0,
                counterpress=float(e.counterpress.values[i]),
                carrier_dist=dopp[k] * 0.9144,
                n_press_5m=int((np.hypot(mates.x - cx, mates.y - cy) * 0.9144 <= 5).sum()) + 1,
                n_support_10m=int((np.hypot(mates.x - cx, mates.y - cy) * 0.9144 <= 10).sum()),
                n_carrier_mates_10m=int((np.hypot(opp.x - cx, opp.y - cy) * 0.9144 <= 10).sum()) - 1,
                carrier_x_att=120 - cx,  # carrier position in its own attacking frame (SB units)
            ))
    return pd.DataFrame(rows)


def fit_evaluate(df: pd.DataFrame, n_splits: int = 5, seed: int = 0):
    X, y, g = df[FEATURES].astype(float), df.label.values, df.match_id.values
    oof = np.zeros(len(df))
    params = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0,
                  max_iter=600, early_stopping=True, random_state=seed)
    for tr, va in GroupKFold(n_splits).split(X, y, g):
        m = HistGradientBoostingClassifier(**params).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    model = HistGradientBoostingClassifier(**params).fit(X, y)
    base = np.full(len(y), y.mean())
    rep = dict(n=len(y), base_rate=y.mean(), log_loss=log_loss(y, oof), log_loss_base=log_loss(y, base),
               brier=brier_score_loss(y, oof), auc=roc_auc_score(y, oof))
    return model, oof, rep
