"""Three pressure models on the ball carrier, computed per (frame, defender).

(a) distance: a defender within R metres of the carrier (the spirit of StatsBomb's own pressure definition).
(b) Andrienko et al. (2017): a directional pressure zone, longest in front of the carrier towards the goal they
    attack (D_front) and shortest behind (D_back); pressure = (1 - d / L(theta))^q * 100 inside the zone.
(c) Bekkers (2025) pressing intensity: probability that a defender reaches the carrier within T seconds, from a
    Spearman/Shaw time-to-intercept with current velocity, reaction time and max speed; team intensity on the
    carrier = 1 - prod(1 - p_i).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HALF_LENGTH = 52.5


@dataclass
class PressureParams:
    radius: float = 5.0                 # (a) metres
    d_front: float = 9.0                # (b)
    d_back: float = 3.0
    q: float = 1.75
    andrienko_thr: float = 10.0         # (b) pressure units (0-100) to count as "pressing"
    reaction: float = 0.7               # (c) seconds
    vmax: float = 7.0                   # (c) m/s
    horizon: float = 1.5                # (c) T seconds
    sigma: float = 0.45                 # (c) logistic spread
    p_thr: float = 0.5                  # (c) probability to count as "pressing"


def andrienko_pressure(d, cos_theta, p: PressureParams):
    z = (1 + cos_theta) / 2
    L = p.d_back + (p.d_front - p.d_back) * (z ** 3 + 0.3 * z) / 1.3
    return np.clip(1 - d / L, 0, None) ** p.q * 100


def time_to_intercept(dx, dy, vx, vy, p: PressureParams):
    """dx, dy: target minus defender position; vx, vy: defender velocity."""
    rx = dx - np.nan_to_num(vx) * p.reaction
    ry = dy - np.nan_to_num(vy) * p.reaction
    return p.reaction + np.hypot(rx, ry) / p.vmax


def intercept_probability(tti, p: PressureParams):
    return 1 / (1 + np.exp(-np.pi / np.sqrt(3) / p.sigma * (p.horizon - tti)))


def defender_pressure_table(trk: pd.DataFrame, ft: pd.DataFrame, home: str, away: str, home_dir: dict,
                            params: PressureParams) -> pd.DataFrame:
    """One row per (frame with a carrier, visible defender): distance, angle, model scores."""
    f = ft.dropna(subset=["carrier_x"]).set_index("frame")
    pl = trk[(trk.kind == "player")]
    pl = pl[pl.frame.isin(f.index)]
    m = pl.join(f[["poss_team", "period", "carrier_obj", "carrier_x", "carrier_y", "carrier_vx", "carrier_vy"]],
                on="frame", rsuffix="_f")
    m = m[m.team != m.poss_team].copy()   # defenders only
    # direction the carrier's team attacks
    sign = np.where(m.poss_team == home, 1, -1) * m.period_f.map(home_dir).astype(float).values
    goal_x = sign * HALF_LENGTH
    dx, dy = m.x.values - m.carrier_x.values, m.y.values - m.carrier_y.values
    d = np.hypot(dx, dy)
    gx, gy = goal_x - m.carrier_x.values, -m.carrier_y.values
    cos_t = (dx * gx + dy * gy) / np.maximum(d * np.hypot(gx, gy), 1e-9)
    m["d"] = d
    m["cos_theta"] = cos_t
    m["andrienko"] = andrienko_pressure(d, cos_t, params)
    tti = time_to_intercept(-dx, -dy, m.vx.values, m.vy.values, params)
    m["tti"] = tti
    m["p_int"] = intercept_probability(tti, params)
    # closing speed: rate at which the defender approaches the carrier (positive = closing in)
    rvx = np.nan_to_num(m.vx.values) - np.nan_to_num(m.carrier_vx.values)
    rvy = np.nan_to_num(m.vy.values) - np.nan_to_num(m.carrier_vy.values)
    m["closing_speed"] = -(dx * rvx + dy * rvy) / np.maximum(d, 1e-9)
    m["carrier_x_att"] = m.carrier_x.values * sign  # carrier position in its own attacking frame (+ = forward)
    return m[["frame", "period", "t", "obj", "name", "team", "identified", "poss_team", "carrier_obj", "x", "y",
              "carrier_x", "carrier_y", "carrier_x_att", "d", "cos_theta", "andrienko", "tti", "p_int",
              "closing_speed"]].reset_index(drop=True)


def is_pressing(dp: pd.DataFrame, model: str, params: PressureParams) -> np.ndarray:
    if model == "distance":
        return (dp.d <= params.radius).values
    if model == "andrienko":
        return (dp.andrienko >= params.andrienko_thr).values
    if model == "bekkers":
        return (dp.p_int >= params.p_thr).values
    raise ValueError(model)


def pressure_episodes(dp: pd.DataFrame, flags: np.ndarray, max_gap: int = 3, min_len: int = 3) -> pd.DataFrame:
    """Group per-frame pressing flags into episodes per defender object (allowing short gaps)."""
    x = dp.loc[flags].sort_values(["obj", "frame"])
    if x.empty:
        return pd.DataFrame(columns=["obj", "name", "team", "period", "identified", "start_frame", "end_frame",
                                     "t_start", "onset_d", "min_d", "max_closing", "mean_andrienko", "max_p_int",
                                     "carrier_x_att", "n", "duration"])
    new = (x.obj != x.obj.shift()) | (x.frame - x.frame.shift() > max_gap + 1) | (x.poss_team != x.poss_team.shift())
    x = x.assign(ep=new.cumsum())
    g = x.groupby("ep")
    ep = g.agg(obj=("obj", "first"), name=("name", "first"), team=("team", "first"), period=("period", "first"),
               identified=("identified", "first"), start_frame=("frame", "min"), end_frame=("frame", "max"),
               t_start=("t", "min"), onset_d=("d", "first"), min_d=("d", "min"),
               max_closing=("closing_speed", "max"), mean_andrienko=("andrienko", "mean"),
               max_p_int=("p_int", "max"), carrier_x_att=("carrier_x_att", "first"), n=("frame", "size"))
    ep = ep[(ep.end_frame - ep.start_frame + 1) >= min_len].reset_index(drop=True)
    ep["duration"] = (ep.end_frame - ep.start_frame + 1) / 10.0
    return ep


def match_to_statsbomb(episodes: pd.DataFrame, sb_press: pd.DataFrame, team_map: dict, tol_frames: int = 10):
    """Precision/recall of detected episodes against StatsBomb Pressure events (team-level match).

    sb_press needs: frame, duration, team (StatsBomb name), detectable (bool).
    """
    sbp = sb_press.dropna(subset=["frame"]).copy()
    sbp["sc_team"] = sbp.team.map(team_map)
    sbp["f0"] = sbp.frame - tol_frames
    sbp["f1"] = sbp.frame + sbp.duration.fillna(0) * 10 + tol_frames
    ep_hit = np.zeros(len(episodes), bool)
    sb_hit = np.zeros(len(sbp), bool)
    for team in sbp.sc_team.unique():
        e_idx = np.flatnonzero(episodes.team.values == team)
        s_idx = np.flatnonzero(sbp.sc_team.values == team)
        es, ee = episodes.start_frame.values[e_idx], episodes.end_frame.values[e_idx]
        for j in s_idx:
            ov = (es <= sbp.f1.values[j]) & (ee >= sbp.f0.values[j])
            if ov.any():
                sb_hit[j] = True
                ep_hit[e_idx[ov]] = True
    det = sbp.detectable.values.astype(bool)
    precision = ep_hit.mean() if len(ep_hit) else np.nan
    recall = sb_hit.mean() if len(sb_hit) else np.nan
    recall_det = sb_hit[det].mean() if det.any() else np.nan
    f1 = 2 * precision * recall_det / (precision + recall_det) if precision + recall_det > 0 else 0.0
    return dict(n_detected=len(episodes), n_statsbomb=len(sbp), n_detectable=int(det.sum()), precision=precision,
                recall=recall, recall_detectable=recall_det, f1=f1)
