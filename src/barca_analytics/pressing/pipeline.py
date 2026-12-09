"""End-to-end Clasico pressing pipeline: tracking -> velocities -> sync -> pressure models -> calibration -> metrics."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..config import PROCESSED
from ..data import skillcorner as sc
from ..data import statsbomb as sb
from . import metrics as M
from .preprocess import add_velocities, attacking_direction, frame_table
from .pressure_models import (PressureParams, defender_pressure_table, is_pressing, match_to_statsbomb,
                              pressure_episodes)
from .sync import synchronise

SB_TO_SC = {"Barcelona": "FC Barcelona", "Real Madrid": "Real Madrid"}


def prepare_match(entry: dict, use_cache: bool = True) -> dict:
    import pickle

    mid, sbid = entry["skillcorner_id"], entry["statsbomb_id"]
    pk = PROCESSED / f"prepared_{mid}.pkl"
    if use_cache and pk.exists():
        with open(pk, "rb") as f:
            return pickle.load(f)
    meta = sc.load_metadata(mid)
    home, away = meta["home_team"], meta["away_team"]
    vel_path = PROCESSED / f"skillcorner_{mid}_vel.parquet"
    if use_cache and vel_path.exists():
        trk = pd.read_parquet(vel_path)
    else:
        trk = add_velocities(sc.load_tracking(mid))
        trk.to_parquet(vel_path, index=False)
    ft = frame_table(trk, home, away)
    gk = set(meta["players"].loc[(meta["players"].team == home) & (meta["players"].role == "GK"), "trackable_object"])
    home_dir = attacking_direction(trk, gk)
    ev = sb.parse_match(sbid, keep_events=True)["events"]
    ev, sync_info = synchronise(ev, ft, trk, meta["players"], SB_TO_SC, home, home_dir,
                                meta["pitch_length"], meta["pitch_width"])
    out = dict(entry=entry, meta=meta, trk=trk, ft=ft, home_dir=home_dir, events=ev, sync=sync_info,
               home=home, away=away)
    with open(pk, "wb") as f:
        pickle.dump(out, f)
    return out


def sb_pressures(m: dict) -> pd.DataFrame:
    """StatsBomb pressure events with tracking frame and a 'detectable' flag (carrier visible within +-1 s)."""
    ev = m["events"]
    p = ev[ev.type == "Pressure"].copy()
    has_car = m["ft"].set_index("frame").carrier_x.notna()
    fr = has_car.index.values
    vals = has_car.values
    det = []
    for f in p.frame.values:
        if np.isnan(f):
            det.append(False)
            continue
        lo, hi = np.searchsorted(fr, [f - 10, f + 10])
        det.append(bool(vals[lo:hi].any()))
    p["detectable"] = det
    return p


def calibrate(matches: list[dict], model: str, grid: list[dict]) -> pd.DataFrame:
    """Grid-search one pressure model's parameters to maximise F1 against StatsBomb pressures (pooled matches)."""
    rows = []
    for g in grid:
        params = replace(PressureParams(), **g)
        agg = dict(tp_ep=0, n_ep=0, tp_sb=0, n_det=0)
        res_all = []
        for m in matches:
            dp = defender_pressure_table(m["trk"], m["ft"], m["home"], m["away"], m["home_dir"], params)
            ep = pressure_episodes(dp, is_pressing(dp, model, params))
            r = match_to_statsbomb(ep, m["sbp"], SB_TO_SC)
            res_all.append(r)
            agg["tp_ep"] += r["precision"] * r["n_detected"]
            agg["n_ep"] += r["n_detected"]
            agg["tp_sb"] += r["recall_detectable"] * r["n_detectable"]
            agg["n_det"] += r["n_detectable"]
        prec = agg["tp_ep"] / max(agg["n_ep"], 1)
        rec = agg["tp_sb"] / max(agg["n_det"], 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        rows.append(dict(model=model, **g, precision=prec, recall_detectable=rec, f1=f1, n_detected=agg["n_ep"]))
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


GRIDS = {
    "distance": [dict(radius=r) for r in (2.0, 3.0, 4.0, 5.0, 6.0)],
    "andrienko": [dict(andrienko_thr=t, d_front=df) for t in (10.0, 25.0, 40.0, 55.0) for df in (7.0, 9.0)],
    "bekkers": [dict(p_thr=p, horizon=h) for p in (0.5, 0.7, 0.9) for h in (0.75, 1.0, 1.5)],
}
