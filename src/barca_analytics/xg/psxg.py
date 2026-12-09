"""Post-shot xG (PSxG) for on-target shots, used to evaluate goalkeepers (goals prevented = PSxG - goals conceded).

Features: placement in the goal mouth (lateral offset and height from the StatsBomb end location), distance of the
placement from the corners and from the goalkeeper's lateral position at the moment of the shot, shot distance and
angle, body part, and pre-shot xG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..data.coords import YARD, sb_to_shot_metres
from .features import HALF_GOAL

ON_TARGET = {"Goal", "Saved", "Saved to Post"}
GOAL_H = 2.44
FEATURES = ["place_v", "place_abs_v", "place_z", "corner_dist", "gk_place_gap", "distance", "angle", "header",
            "xg_pre", "gk_dist_shot", "gk_dist_line"]
MONO = {"corner_dist": -1, "gk_place_gap": 1}


def psxg_table(df: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame:
    s = df[df.outcome.isin(ON_TARGET) & df.end_y.notna()].copy()
    s["place_v"] = (s.end_y - 40) * YARD
    s["place_abs_v"] = s.place_v.abs()
    s["place_z"] = (s.end_z * YARD).clip(0, GOAL_H)          # missing height -> NaN (handled by HGB)
    z = s.place_z.fillna(GOAL_H / 3)
    s["corner_dist"] = np.minimum.reduce([
        np.hypot(s.place_v - HALF_GOAL, z - GOAL_H), np.hypot(s.place_v + HALF_GOAL, z - GOAL_H),
        np.hypot(s.place_v - HALF_GOAL, z), np.hypot(s.place_v + HALF_GOAL, z),
    ])
    gk = freeze_frames[freeze_frames.keeper & ~freeze_frames.teammate].drop_duplicates("shot_id").set_index("shot_id")
    _, gv = sb_to_shot_metres(gk.x.values, gk.y.values)
    s["gk_v"] = s.shot_id.map(pd.Series(gv, index=gk.index))
    s["gk_id"] = s.shot_id.map(gk.player_id)
    # the keeper's lateral position projected onto the goal line along the shot direction is approximated by gk_v
    s["gk_place_gap"] = (s.place_v - s.gk_v).abs()
    s["header"] = (s.body_part == "Head").astype(float)
    return s


class PSxG:
    def fit(self, s: pd.DataFrame):
        mono = [MONO.get(c, 0) for c in FEATURES]
        self.m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60,
                                                l2_regularization=1.0, max_iter=800, early_stopping=True,
                                                monotonic_cst=mono, random_state=0).fit(s[FEATURES].astype(float),
                                                                                         s.goal.values)
        return self

    def predict(self, s: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(s[FEATURES].astype(float))[:, 1]
