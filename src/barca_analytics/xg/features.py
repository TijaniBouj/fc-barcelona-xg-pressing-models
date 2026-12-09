"""Shot features: geometry, freeze-frame (defender) features and event context.

Shot frame (all in metres): the attacked goal centre is the origin, `u` is the distance in front of the goal
line (u > 0 on the pitch) and `v` the lateral offset (posts at v = +-3.66).

Feature families and their research lineage:
* geometry: distance and opening angle (classic xG; Pollard & Reep 1997).
* shot-cone counts, nearest-defender pressure, goalkeeper geometry (Lucey et al. 2015; Anzer & Bauer 2021).
* unblocked goal-mouth fraction: angular occlusion of the goal mouth by defender bodies (our formulation).
* lane interception probability: Spearman-style time-to-intercept of the shot path by defenders
  (Spearman et al. 2017; Spearman 2018), from positions only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.coords import GOAL_WIDTH_M, sb_to_shot_metres

HALF_GOAL = GOAL_WIDTH_M / 2
BODY_R = 0.4         # outfield body half-width (m) used for occlusion
GK_R = 0.9           # goalkeeper body half-width (m) used for occlusion
GK_DIVE_REACH = 1.6  # m, goalkeeper reach when diving
GK_SPEED = 4.0       # m/s, goalkeeper lateral movement during shot flight
REACTION_T = 0.25    # s, defender reaction during shot flight
DEF_SPEED = 6.0      # m/s, defender closing speed
BALL_SPEED = {"foot": 25.0, "head": 12.0}
SIGMA_T = 0.15       # s, logistic temperature of interception time margin


# --------------------------------------------------------------------------------------------
# Geometry primitives (vectorised where possible, unit-tested in tests/test_geometry.py)
# --------------------------------------------------------------------------------------------
def shot_distance(u, v):
    return np.hypot(u, v)


def opening_angle(u, v):
    """Angle (rad) subtended by the goal mouth at the shot location; pi when on the goal line inside the posts."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    a1 = np.arctan2(HALF_GOAL - v, u)
    a2 = np.arctan2(-HALF_GOAL - v, u)
    ang = np.abs(a1 - a2)
    return np.where(ang > np.pi, 2 * np.pi - ang, ang)


def in_triangle(pu, pv, su, sv):
    """Is point (pu, pv) inside the triangle (shot, left post, right post)? Arrays for points, scalars for shot."""
    a = np.array([su, sv])
    b = np.array([0.0, -HALF_GOAL])
    c = np.array([0.0, HALF_GOAL])
    p = np.stack([np.asarray(pu, float), np.asarray(pv, float)], axis=-1)

    def cross(o, q, r):
        return (q[0] - o[0]) * (r[..., 1] - o[1]) - (q[1] - o[1]) * (r[..., 0] - o[0])

    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def unblocked_fraction(su, sv, pu, pv, radii) -> float:
    """Fraction of the goal mouth's angular extent (seen from the shooter) not occluded by any blocker.

    A blocker at distance d occludes the angular interval phi +- asin(r / d); only blockers closer to the shooter
    than the goal line along their bearing can occlude.
    """
    if su <= 0:  # behind/on the goal line: degenerate
        return 0.0
    lo = np.arctan2(-HALF_GOAL - sv, su)
    hi = np.arctan2(HALF_GOAL - sv, su)
    lo, hi = min(lo, hi), max(lo, hi)
    width = hi - lo
    if width <= 0:
        return 0.0
    pu, pv, radii = (np.asarray(a, float) for a in (pu, pv, radii))
    if pu.size == 0:
        return 1.0
    du, dv = pu - su, pv - sv          # vector shooter -> blocker, with u pointing *away* from goal
    # direction towards goal is -u; bearing measured like goal posts: atan2(dv, -du)
    d = np.hypot(du, dv)
    phi = np.arctan2(dv, -du)
    # distance from shooter to the goal line along bearing phi
    cosb = np.cos(phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_line = np.where(cosb > 1e-6, su / cosb, np.inf)
    ok = (d > 1e-6) & (d < dist_line + radii)
    if not ok.any():
        return 1.0
    half = np.arcsin(np.clip(radii[ok] / np.maximum(d[ok], radii[ok]), 0, 1))
    ints = sorted(zip(phi[ok] - half, phi[ok] + half))
    covered, cur_lo, cur_hi = 0.0, None, None
    for a, b in ints:
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        if cur_hi is None or a > cur_hi:
            if cur_hi is not None:
                covered += cur_hi - cur_lo
            cur_lo, cur_hi = a, b
        else:
            cur_hi = max(cur_hi, b)
    if cur_hi is not None:
        covered += cur_hi - cur_lo
    return float(max(0.0, 1.0 - covered / width))


def lane_open_probability(su, sv, pu, pv, ball_speed, n_pts: int = 12, reach: float = BODY_R,
                          speed: float = DEF_SPEED, reaction: float = REACTION_T) -> float:
    """Probability that the shot path to the goal is not intercepted, averaged over 5 target points on the line.

    For each target, sample points along the path; a defender intercepts at a point if they can reach it before
    the ball (logistic in the time margin). The path survives if no point is intercepted.
    """
    pu, pv = np.asarray(pu, float), np.asarray(pv, float)
    if pu.size == 0:
        return 1.0
    targets = np.linspace(-HALF_GOAL + 0.3, HALF_GOAL - 0.3, 5)
    fr = np.linspace(0.08, 0.98, n_pts)
    probs = []
    for tv in targets:
        qu = su + (0.0 - su) * fr
        qv = sv + (tv - sv) * fr
        t_ball = np.hypot(qu - su, qv - sv) / ball_speed
        d = np.hypot(pu[:, None] - qu[None, :], pv[:, None] - qv[None, :])
        t_def = reaction + np.maximum(d - reach, 0) / speed
        p_int = 1 / (1 + np.exp(-(t_ball[None, :] - t_def) / SIGMA_T))
        probs.append(np.prod(1 - p_int))
    return float(np.mean(probs))


# --------------------------------------------------------------------------------------------
# Per-shot freeze-frame features
# --------------------------------------------------------------------------------------------
FF_FEATURES = [
    "n_opp_triangle", "n_team_triangle", "gk_in_triangle", "unblocked_frac", "unblocked_frac_outfield",
    "lane_open_prob", "gk_cover", "gk_dist_line", "gk_dist_shot", "gk_offset_line", "gk_missing",
    "nearest_opp_dist", "n_opp_1m", "n_opp_2m", "n_opp_3m", "n_opp_closer_goal", "n_team_closer_goal",
    "n_players_frame",
]


def _ff_features_one(su, sv, ff: pd.DataFrame | None, header: bool) -> dict:
    out = dict.fromkeys(FF_FEATURES, np.nan)
    if ff is None or len(ff) == 0:
        out.update(n_players_frame=0, gk_missing=1)
        return out
    u, v = sb_to_shot_metres(ff.x.values, ff.y.values)
    team = ff.teammate.values.astype(bool)
    gk = ff.keeper.values.astype(bool) & ~team
    opp = ~team
    dshot = np.hypot(u - su, v - sv)
    dgoal = np.hypot(u, v)
    sdist = np.hypot(su, sv)
    tri = in_triangle(u, v, su, sv)

    out["n_players_frame"] = len(ff)
    out["n_opp_triangle"] = int((tri & opp & ~gk).sum())
    out["n_team_triangle"] = int((tri & team).sum())
    out["gk_in_triangle"] = int((tri & gk).any())
    radii = np.where(gk, GK_R, BODY_R)
    out["unblocked_frac"] = unblocked_fraction(su, sv, u[opp], v[opp], radii[opp])
    out["unblocked_frac_outfield"] = unblocked_fraction(su, sv, u[opp & ~gk], v[opp & ~gk], radii[opp & ~gk])
    bs = BALL_SPEED["head" if header else "foot"]
    out["lane_open_prob"] = lane_open_probability(su, sv, u[opp & ~gk], v[opp & ~gk], bs)
    out["gk_cover"] = (
        1 - lane_open_probability(su, sv, u[gk], v[gk], bs, reach=GK_DIVE_REACH, speed=GK_SPEED, reaction=0.2)
        if gk.any() else 0.0
    )
    if gk.any():
        gi = np.flatnonzero(gk)[0]
        out["gk_missing"] = 0
        out["gk_dist_line"] = float(u[gi])
        out["gk_dist_shot"] = float(dshot[gi])
        # perpendicular distance from GK to the segment shot -> goal centre
        a = np.array([su, sv])
        ab = -a
        t = np.clip(np.dot(np.array([u[gi], v[gi]]) - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        proj = a + t * ab
        out["gk_offset_line"] = float(np.hypot(u[gi] - proj[0], v[gi] - proj[1]))
    else:
        out["gk_missing"] = 1
    if opp.any():
        do = dshot[opp]
        out["nearest_opp_dist"] = float(do.min())
        out["n_opp_1m"] = int((do <= 1).sum())
        out["n_opp_2m"] = int((do <= 2).sum())
        out["n_opp_3m"] = int((do <= 3).sum())
    else:
        out.update(nearest_opp_dist=30.0, n_opp_1m=0, n_opp_2m=0, n_opp_3m=0)
    out["n_opp_closer_goal"] = int((opp & ~gk & (dgoal < sdist)).sum())
    out["n_team_closer_goal"] = int((team & (dgoal < sdist)).sum())
    return out


# --------------------------------------------------------------------------------------------
# Full feature table
# --------------------------------------------------------------------------------------------
GEOM_FEATURES = ["distance", "angle", "u", "abs_v", "angle_x_dist"]
CONTEXT_NUM = [
    "assist_length", "prev_dt", "carry_length", "poss_duration", "poss_start_x", "poss_n_passes", "tempo",
    "game_state",
]
CONTEXT_BOOL = [
    "first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won", "redirect", "under_pressure",
    "rebound", "prev_by_shooter",
]
CATEGORICAL = ["body_part", "technique", "shot_type", "play_pattern", "assist_type", "prev_action"]
MONOTONE = {"distance": -1, "angle": 1, "unblocked_frac": 1, "lane_open_prob": 1, "n_opp_triangle": -1,
            "gk_cover": -1}


def build_features(shots: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame:
    """Return shots with all model features appended (penalties are kept; filter downstream)."""
    df = shots.copy()
    su, sv = sb_to_shot_metres(df.x.values, df.y.values)
    df["u"], df["v"] = su, sv
    df["abs_v"] = np.abs(sv)
    df["distance"] = shot_distance(su, sv)
    df["angle"] = opening_angle(su, sv)
    df["angle_x_dist"] = df.angle * df.distance
    df["tempo"] = (df.x - df.poss_start_x) / df.poss_duration.clip(lower=1.0)
    df["body_part"] = df.body_part.fillna("Other")
    for c in CATEGORICAL:
        df[c] = df[c].fillna("None").astype(str)
    for c in CONTEXT_BOOL:
        df[c] = df[c].astype(float)

    groups = dict(tuple(freeze_frames.groupby("shot_id", sort=False)))
    rows = [
        _ff_features_one(a, b, groups.get(sid), bp == "Head")
        for a, b, sid, bp in zip(su, sv, df.shot_id.values, df.body_part.values)
    ]
    ffdf = pd.DataFrame(rows, index=df.index)
    return pd.concat([df, ffdf], axis=1)


def model_columns() -> tuple[list[str], list[str]]:
    """(numeric feature names, categorical feature names) used by the GBM."""
    num = GEOM_FEATURES + FF_FEATURES + CONTEXT_NUM + CONTEXT_BOOL
    return num, CATEGORICAL
