"""Season-wide pressing from StatsBomb events + 360 frames (Barca La Liga 2020/21).

Event-based metrics per team-match:
* pressures per opponent-possession minute (possession time from consecutive event timestamps)
* PPDA: opponent passes in their own 60% / our defensive actions in that zone (Trainor 2014 convention)
* counterpress rate: share of our ball losses followed by one of our pressures within 5 s (StatsBomb also flags
  `counterpress` on pressures within 5 s of a turnover)
* pressing height: mean x of our pressures in our attacking frame
* regain within 5 s of a pressure (possession switches to us)
360-based proxy: distance from the opponent ball carrier to the nearest of our players at every opponent event
with a 360 frame (actor = the carrier).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEF_ACTIONS = {"Duel", "Interception", "Foul Committed", "Block", "Ball Recovery", "Clearance"}


def possession_minutes(ev: pd.DataFrame) -> pd.Series:
    """Approximate possession minutes per team from inter-event time deltas within each period."""
    e = ev.sort_values(["period", "t", "index"])
    # time until the next event, within the period; clipped to [0, 10] s so stoppages do not count
    dt = (e.groupby("period").t.shift(-1) - e.t).clip(lower=0, upper=10).fillna(0)
    return (dt.groupby(e.possession_team).sum() / 60)


def match_pressing(ev: pd.DataFrame, team: str) -> dict:
    ev = ev.sort_values(["period", "t", "index"])
    opp_team = [t for t in ev.team.dropna().unique() if t != team]
    opp_team = opp_team[0] if opp_team else None
    pm = possession_minutes(ev)
    opp_min = pm.get(opp_team, np.nan)
    press = ev[(ev.type == "Pressure") & (ev.team == team)]
    # PPDA: opponent passes in their own 60% (x < 72 in their frame); our defensive actions in our attacking 60%
    opp_pass = ev[(ev.type == "Pass") & (ev.team == opp_team) & (ev.x < 72)]
    our_def = ev[ev.type.isin(DEF_ACTIONS) & (ev.team == team) & (ev.x > 48)]
    our_def = our_def[~((our_def.type == "Duel") & (our_def.sub_type == "Aerial Lost"))]
    # regain within 5 s after a pressure
    t_abs = ev.period * 10000 + ev.t
    reg = []
    pt = ev.possession_team.values
    ta = t_abs.values
    for i in np.flatnonzero((ev.type == "Pressure").values & (ev.team == team).values):
        j = np.searchsorted(ta, ta[i] + 5.0, side="right")
        reg.append(bool((pt[i:j] == team).any()))
    # counterpress: our possessions ending, followed by a pressure of ours within 5 s
    losses = ev[(ev.possession_team == team) & (ev.possession_team.shift(-1) == opp_team)]
    cp = []
    press_t = (press.period * 10000 + press.t).values
    for r in losses.itertuples():
        t0 = r.period * 10000 + r.t
        cp.append(bool(((press_t > t0) & (press_t <= t0 + 5)).any()))
    return dict(
        team=team, opponent=opp_team, opp_poss_min=opp_min, pressures=len(press),
        pressures_per_opp_poss_min=len(press) / opp_min if opp_min else np.nan,
        ppda=len(opp_pass) / max(len(our_def), 1), counterpress_rate=np.mean(cp) if cp else np.nan,
        sb_counterpress_flags=int(press.counterpress.sum()), press_height=press.x.mean(),
        regain5_after_pressure=np.mean(reg) if reg else np.nan,
        high_press_share=(press.x > 80).mean() if len(press) else np.nan,
    )


def carrier_distance_360(ev: pd.DataFrame, fr360: pd.DataFrame, team: str) -> pd.DataFrame:
    """For opponent on-ball events with a 360 frame: distance (m) from carrier (actor) to nearest player of `team`.

    360 coordinates are in the acting team's frame; our players are `teammate == False` from the actor's view.
    """
    on_ball = ev[(ev.team != team) & ev.type.isin(["Pass", "Carry", "Ball Receipt*", "Dribble", "Shot"]) & ev.has_360]
    f = fr360[fr360.id.isin(set(on_ball.id))]
    actor = f[f.actor].drop_duplicates("id").set_index("id")[["x", "y"]]
    opp = f[~f.teammate].join(actor, on="id", rsuffix="_a").dropna(subset=["x_a"])
    opp["d"] = np.hypot(opp.x - opp.x_a, (opp.y - opp.y_a)) * 0.9144
    near = opp.groupby("id").agg(nearest=("d", "min"), n_within5=("d", lambda s: int((s <= 5).sum())))
    out = on_ball.set_index("id")[["match_id", "type", "period", "t", "x", "y", "player"]].join(near, how="inner")
    return out.reset_index()
