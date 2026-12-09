"""Tracking clean-up: short-gap interpolation, Savitzky-Golay velocities, speed sanity cap, ball carrier."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FPS = 10
MAX_GAP_FRAMES = 10      # interpolate gaps of <= 1 s
SG_WINDOW, SG_ORDER = 7, 2
SPEED_CAP = 12.0         # m/s, physically implausible above this
CARRIER_RADIUS = 2.5     # m, nearest possessing-team player within this of the ball is the carrier


def _object_key(df: pd.DataFrame) -> pd.Series:
    key = df.trackable_object.astype("Int64").astype(str)
    anon = df.trackable_object.isna()
    key[anon] = "t" + df.loc[anon, "track_id"].astype("Int64").astype(str)
    return key


def add_velocities(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with interpolated short gaps and vx, vy, speed per object (players and ball)."""
    df = df.copy()
    df["obj"] = _object_key(df)
    out = []
    for (obj, period), g in df.groupby(["obj", "period"], sort=False):
        g = g.sort_values("frame")
        frames = g.frame.values
        # split into segments where gaps exceed MAX_GAP_FRAMES
        seg = np.concatenate([[0], np.cumsum(np.diff(frames) > MAX_GAP_FRAMES)])
        for _, s in g.groupby(seg, sort=False):
            full = np.arange(s.frame.min(), s.frame.max() + 1)
            s2 = s.set_index("frame").reindex(full)
            interp = s2.x.isna()
            for c in ("x", "y", "t"):
                s2[c] = s2[c].interpolate(limit_direction="both")
            s2 = s2.ffill().bfill()
            s2["interpolated"] = interp.values
            if len(s2) >= SG_WINDOW:
                vx = savgol_filter(s2.x.values, SG_WINDOW, SG_ORDER, deriv=1, delta=1 / FPS)
                vy = savgol_filter(s2.y.values, SG_WINDOW, SG_ORDER, deriv=1, delta=1 / FPS)
            else:
                vx = np.gradient(s2.x.values) * FPS if len(s2) > 1 else np.zeros(len(s2))
                vy = np.gradient(s2.y.values) * FPS if len(s2) > 1 else np.zeros(len(s2))
            s2["vx"], s2["vy"] = vx, vy
            out.append(s2.reset_index().rename(columns={"index": "frame"}))
    res = pd.concat(out, ignore_index=True)
    res["speed"] = np.hypot(res.vx, res.vy)
    bad = (res.kind == "player") & (res.speed > SPEED_CAP)
    res.loc[bad, ["vx", "vy", "speed"]] = np.nan
    res["frame"] = res.frame.astype(int)
    return res.sort_values(["frame", "kind"]).reset_index(drop=True)


def frame_table(df: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Per-frame summary: ball position, possessing team (tracking flag), carrier object and its position."""
    ball = df[df.kind == "ball"].drop_duplicates("frame").set_index("frame")[["x", "y", "z", "vx", "vy"]]
    ball.columns = ["ball_x", "ball_y", "ball_z", "ball_vx", "ball_vy"]
    meta = df.drop_duplicates("frame").set_index("frame")[["period", "t", "possession_group", "possession_object"]]
    ft = meta.join(ball, how="left")
    obj_team = df[df.identified & (df.kind == "player")].drop_duplicates("trackable_object").set_index(
        "trackable_object").team
    ft["poss_team"] = ft.possession_group.map({"home team": home, "away team": away})
    ft["poss_team"] = ft.poss_team.fillna(ft.possession_object.map(obj_team))
    players = df[df.kind == "player"]
    carriers = []
    for fr, g in players.groupby("frame", sort=False):
        if fr not in ft.index or np.isnan(ft.at[fr, "ball_x"]) or pd.isna(ft.at[fr, "poss_team"]):
            continue
        pt = ft.at[fr, "poss_team"]
        cand = g[g.team == pt]
        if cand.empty:
            continue
        d = np.hypot(cand.x.values - ft.at[fr, "ball_x"], cand.y.values - ft.at[fr, "ball_y"])
        po = ft.at[fr, "possession_object"]
        own = np.flatnonzero(cand.trackable_object.values == po) if not pd.isna(po) else []
        # prefer the tracked possessor flagged by SkillCorner when it is near the ball, else the nearest player
        i = int(own[0]) if len(own) and d[own[0]] <= CARRIER_RADIUS * 1.5 else int(np.argmin(d))
        if d[i] <= CARRIER_RADIUS * (1.5 if len(own) else 1.0):
            r = cand.iloc[i]
            carriers.append((fr, r.obj, r["name"], r.x, r.y, r.vx, r.vy, d[i]))
    c = pd.DataFrame(carriers, columns=["frame", "carrier_obj", "carrier_name", "carrier_x", "carrier_y",
                                        "carrier_vx", "carrier_vy", "carrier_ball_dist"]).set_index("frame")
    return ft.join(c, how="left").reset_index()


def attacking_direction(df: pd.DataFrame, home_gk_objects: set) -> dict:
    """{period: +1 if the home team attacks towards +x}, from the side the home goalkeeper stands on."""
    out = {}
    is_gk = df.trackable_object.isin(home_gk_objects) | (df.group_name == "home goalkeeper")
    for period, g in df[is_gk].groupby("period"):
        out[int(period)] = 1 if g.x.median() < 0 else -1
    return out
