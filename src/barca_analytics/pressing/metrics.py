"""Team and player pressing metrics from tracking-derived pressure episodes.

All rates are normalised by *out-of-possession minutes* (frames in which the opponent has the ball according to
the tracking possession flag) and, because broadcast tracking only sees part of the pitch, also by *visible
out-of-possession minutes* (frames where the ball and a carrier are detected).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FPS = 10


def out_of_possession_minutes(ft: pd.DataFrame, team: str) -> tuple[float, float]:
    opp = ft.poss_team.notna() & (ft.poss_team != team)
    vis = opp & ft.carrier_x.notna()
    return opp.sum() / FPS / 60, vis.sum() / FPS / 60


def possession_changes(ft: pd.DataFrame) -> pd.DataFrame:
    """Frames where the tracking possession flag switches team (turnovers)."""
    f = ft.dropna(subset=["poss_team"]).sort_values("frame")
    ch = f[(f.poss_team != f.poss_team.shift()) & f.poss_team.shift().notna() & (f.period == f.period.shift())]
    return ch.assign(lost_by=f.poss_team.shift().loc[ch.index])[["frame", "period", "t", "poss_team", "lost_by"]]


def regain_within(ep: pd.DataFrame, ft: pd.DataFrame, seconds: float = 5.0) -> np.ndarray:
    """For each episode: does the pressing team gain possession within `seconds` of the episode start?"""
    pt = ft.set_index("frame").poss_team
    frames = pt.index.values
    vals = pt.values
    out = np.zeros(len(ep), bool)
    for i, (f0, team) in enumerate(zip(ep.start_frame.values, ep.team.values)):
        lo, hi = np.searchsorted(frames, [f0, f0 + seconds * FPS])
        out[i] = bool((vals[lo:hi] == team).any())
    return out


def counterpress_times(ft: pd.DataFrame, ep: pd.DataFrame, team: str, horizon: float = 10.0) -> pd.Series:
    """After each ball loss by `team`, seconds until its first pressure episode (NaN if none within horizon)."""
    ch = possession_changes(ft)
    losses = ch[ch.lost_by == team]
    mine = ep[ep.team == team].sort_values("start_frame")
    sf = mine.start_frame.values
    out = []
    for f0 in losses.frame.values:
        j = np.searchsorted(sf, f0)
        if j < len(sf) and (sf[j] - f0) / FPS <= horizon:
            out.append((sf[j] - f0) / FPS)
        else:
            out.append(np.nan)
    return pd.Series(out, index=losses.frame.values, name="time_to_pressure")


def team_metrics(ep: pd.DataFrame, dp: pd.DataFrame, ft: pd.DataFrame, flags: np.ndarray, team: str) -> dict:
    oop, oop_vis = out_of_possession_minutes(ft, team)
    e = ep[ep.team == team]
    reg = regain_within(e, ft)
    d_team = dp[dp.team == team]
    # nearest-defender distance to the carrier, per frame, while out of possession
    nearest = d_team.groupby("frame").d.min()
    # simultaneous pressers per frame where at least one presses
    fl = pd.Series(flags, index=dp.index)[dp.team == team]
    sim = d_team.assign(f=fl.values).groupby("frame").f.sum()
    sim = sim[sim > 0]
    # Bekkers-style intensity: 1 - prod(1 - p_i) across defenders
    inten = d_team.groupby("frame").p_int.apply(lambda s: 1 - np.prod(1 - s.values))
    cp = counterpress_times(ft, ep, team)
    return dict(
        team=team, oop_min=oop, oop_visible_min=oop_vis, pressures=len(e),
        pressures_per_oop_min=len(e) / oop if oop else np.nan,
        pressures_per_visible_min=len(e) / oop_vis if oop_vis else np.nan,
        onset_dist_mean=e.onset_d.mean(), min_dist_median=e.min_d.median(),
        nearest_def_dist_median=nearest.median(), closing_speed_mean=e.max_closing.mean(),
        simultaneous_pressers=sim.mean(), pressing_height_mean=e.carrier_x_att.mean(),
        intensity_mean=inten.mean(), intensity_p90=inten.quantile(0.9),
        regain5_rate=reg.mean() if len(reg) else np.nan,
        counterpress_rate_5s=(cp <= 5).mean() if len(cp) else np.nan,
        time_to_pressure_median=cp.median(), losses=len(cp),
    )


def player_metrics(ep: pd.DataFrame, dp: pd.DataFrame, ft: pd.DataFrame, team: str) -> pd.DataFrame:
    """Identified players only; minutes = visible out-of-possession frames in which the player is tracked."""
    d_team = dp[(dp.team == team) & dp.identified]
    vis_min = d_team.groupby("name").frame.nunique() / FPS / 60
    e = ep[(ep.team == team) & ep.identified]
    reg = pd.Series(regain_within(e, ft), index=e.index)
    g = e.assign(regain=reg).groupby("name")
    out = pd.DataFrame(dict(
        pressures=g.size(), onset_dist=g.onset_d.mean(), closing_speed=g.max_closing.mean(),
        regain5=g.regain.mean(), height=g.carrier_x_att.mean(),
    ))
    out["visible_oop_min"] = vis_min
    out["pressures_per_visible_min"] = out.pressures / out.visible_oop_min
    out["mean_p_int"] = d_team.groupby("name").p_int.mean()
    return out.sort_values("pressures", ascending=False)
