"""Event-tracking synchronisation (StatsBomb events <-> SkillCorner frames).

Two stages, after ETSY (Van Roy, Cascioli & Davis 2023):
1. global alignment per period: orientation (y-flip) and a constant time offset chosen to minimise the median
   distance between event locations and the tracked ball;
2. per-event refinement: within +-W seconds of the globally aligned time, choose the frame that minimises
   d(ball, event location) + d(actor, ball), where the actor is the event player when identified in tracking.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

from ..data.coords import sb_to_centred  # noqa: F401  (used via events_to_tracking_frame)

BALL_EVENTS = {"Pass", "Shot", "Ball Receipt*", "Carry", "Clearance", "Ball Recovery", "Dribble", "Miscontrol",
               "Interception", "Goal Keeper"}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()


def map_players(sb_names: pd.Series, sc_players: pd.DataFrame) -> dict:
    """StatsBomb full name -> SkillCorner trackable_object, matching on accent-stripped last name tokens."""
    mapping = {}
    for full in sb_names.dropna().unique():
        nf = _norm(full)
        cands = [r for r in sc_players.itertuples() if _norm(r.last_name) and _norm(r.last_name) in nf]
        if len(cands) == 1:
            mapping[full] = cands[0].trackable_object
        elif len(cands) > 1:  # disambiguate with first name
            c2 = [r for r in cands if _norm(r.name.split()[0]) in nf]
            if len(c2) >= 1:
                mapping[full] = c2[0].trackable_object
    return mapping


def events_to_tracking_frame(ev: pd.DataFrame, team_dir: dict, length: float, width: float, flip_y: bool):
    """Event (team-relative SB) coords -> absolute centred metres. team_dir[(team, period)] = +1 / -1."""
    x, y = sb_to_centred(ev.x.values, ev.y.values, length, width)
    if not flip_y:
        y = -y
    s = np.array([team_dir.get((t, p), 1) for t, p in zip(ev.team.values, ev.period.values)])
    return x * s, y * s


def _period_time(ft: pd.DataFrame) -> pd.Series:
    t0 = ft.groupby("period").t.transform("min")
    return ft.t - t0


def synchronise(ev: pd.DataFrame, ft: pd.DataFrame, trk: pd.DataFrame, sc_players: pd.DataFrame, team_map: dict,
                sc_home: str, home_dir: dict, length: float, width: float, window: float = 1.5) -> tuple[pd.DataFrame, dict]:
    """Return events with `frame`, `sync_ball_dist`, `sync_actor_dist`, and a dict of sync diagnostics.

    team_map: StatsBomb team name -> SkillCorner team name; home_dir: {period: +1/-1} for the SkillCorner home team.
    """
    ev = ev[ev.period.isin([1, 2])].copy()
    ev["sc_team"] = ev.team.map(team_map)
    team_dir = {}
    for p, d in home_dir.items():
        for sc_team in set(team_map.values()):
            team_dir[(sc_team, p)] = d if sc_team == sc_home else -d

    ft = ft.copy()
    ft["pt"] = ft.t  # SkillCorner clock is already period-relative (see data/skillcorner.py)
    ballf = ft.dropna(subset=["ball_x"])

    # Stage 1a: orientation, chosen by the median best-match distance of ball events
    def per_event_best(ex, ey, search=15.0):
        off = np.full(len(ev), np.nan)
        dist = np.full(len(ev), np.nan)
        isball = ev.type.isin(BALL_EVENTS).values
        for p in (1, 2):
            bp = ballf[ballf.period == p]
            bt, bx, by = bp.pt.values, bp.ball_x.values, bp.ball_y.values
            for i in np.flatnonzero((ev.period.values == p) & isball & ~np.isnan(ex)):
                lo, hi = np.searchsorted(bt, [ev.t.values[i] - search, ev.t.values[i] + search])
                if hi - lo < 5:
                    continue
                d = np.hypot(bx[lo:hi] - ex[i], by[lo:hi] - ey[i])
                k = int(np.argmin(d))
                off[i], dist[i] = bt[lo + k] - ev.t.values[i], d[k]
        return off, dist

    tmp = ev.rename(columns={"team": "team_sb"}).assign(team=ev.sc_team)
    best = None
    for flip_y in (True, False):
        ex, ey = events_to_tracking_frame(tmp, team_dir, length, width, flip_y)
        off, dist = per_event_best(ex, ey)
        med = np.nanmedian(dist)
        if best is None or med < best[1]:
            best = (flip_y, med, off, dist, ex, ey)
    flip_y, global_med, off, dist, ex, ey = best
    ev["x_trk"], ev["y_trk"] = ex, ey

    # Stage 1b: local (piecewise) clock offset = rolling median of per-event best offsets among good matches.
    # The broadcast clock jumps by a few seconds at replays/cuts, so a single constant offset is not enough.
    good = pd.Series(np.where(dist < 3.0, off, np.nan), index=ev.index)
    local = pd.Series(np.nan, index=ev.index)
    for p in (1, 2):
        m = ev.period == p
        local[m] = good[m].rolling(25, center=True, min_periods=5).median()
        local[m] = local[m].interpolate(limit_direction="both")
    ev["clock_offset"] = local.values
    offsets = {p: float(np.nanmedian(local[ev.period == p])) for p in (1, 2)}

    # per-event refinement
    pmap = map_players(ev.player, sc_players)
    ev["actor_obj"] = ev.player.map(pmap)
    trk_p = trk[trk.kind == "player"]
    pos = {(int(r.frame), int(r.trackable_object)): (r.x, r.y)
           for r in trk_p[trk_p.identified].itertuples()}
    frames, bdist, adist = [], [], []
    for e in ev.itertuples():
        if e.period not in offsets:
            frames.append(np.nan); bdist.append(np.nan); adist.append(np.nan)
            continue
        bp = ballf[(ballf.period == e.period)]
        t_c = e.t + (e.clock_offset if not np.isnan(e.clock_offset) else offsets[e.period])
        win = bp[(bp.pt >= t_c - window) & (bp.pt <= t_c + window)]
        if win.empty or np.isnan(e.x_trk):
            # fall back to nearest frame in time (no ball): take any frame
            allp = ft[(ft.period == e.period)]
            j = (allp.pt - t_c).abs().idxmin() if len(allp) else None
            frames.append(allp.at[j, "frame"] if j is not None else np.nan)
            bdist.append(np.nan); adist.append(np.nan)
            continue
        db = np.hypot(win.ball_x.values - e.x_trk, win.ball_y.values - e.y_trk)
        da = np.zeros(len(win))
        if not pd.isna(e.actor_obj):
            for i, (fr, bx, by) in enumerate(zip(win.frame.values, win.ball_x.values, win.ball_y.values)):
                p = pos.get((int(fr), int(e.actor_obj)))
                da[i] = np.hypot(p[0] - bx, p[1] - by) if p else 5.0
        if e.type in BALL_EVENTS:
            sc = db + da
        else:  # non-ball events (pressure, duel...): stay close to the globally aligned time
            sc = db + np.abs(win.pt.values - t_c)
        i = int(np.argmin(sc))
        frames.append(int(win.frame.values[i])); bdist.append(db[i]); adist.append(da[i] if not pd.isna(e.actor_obj) else np.nan)
    ev["frame"], ev["sync_ball_dist"], ev["sync_actor_dist"] = frames, bdist, adist
    info = dict(flip_y=flip_y, offsets=offsets, best_match_median=float(global_med),
                n_clock_jumps=int((ev.clock_offset.diff().abs() > 1.0).sum()),
                n_players_mapped=len(pmap),
                median_ball_dist_ball_events=float(ev.loc[ev.type.isin(BALL_EVENTS), "sync_ball_dist"].median()))
    return ev, info
