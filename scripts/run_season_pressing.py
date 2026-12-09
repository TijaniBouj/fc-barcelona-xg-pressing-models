"""Season-wide pressing for Barca 2020/21 (events + 360) and the pressure-success model (360 pool).

Outputs: data/processed/season_pressing_matches.parquet, season_carrier_dist.parquet, season_pressing_players.parquet,
         pressure_success_oof.parquet; models/pressure_success.pkl, models/pressure_success.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from barca_analytics.config import MODELS, PROCESSED, load_config  # noqa: E402
from barca_analytics.pressing import season_events as S  # noqa: E402
from barca_analytics.pressing import success_model as SM  # noqa: E402

CFG = load_config("sources")
BARCA = CFG["statsbomb"]["barca_team_name"]


def main():
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    t = CFG["statsbomb"]["barca_test_season"]
    season = matches[(matches.competition_id == t["competition_id"]) & (matches.season_id == t["season_id"])
                     & matches.is_barca].sort_values("match_date")
    ev = pd.read_parquet(PROCESSED / "events.parquet")
    fr = pd.read_parquet(PROCESSED / "frames360.parquet")

    # --- per-match pressing, Barca and their opponents (for league context)
    rows = []
    for m in season.itertuples():
        e = ev[ev.match_id == m.match_id]
        opp = m.away_team if m.home_team == BARCA else m.home_team
        for team in (BARCA, opp):
            r = S.match_pressing(e, team)
            rows.append(dict(match_id=m.match_id, match_date=m.match_date, home=m.home_team == BARCA,
                             barca=team == BARCA, **r))
    mp = pd.DataFrame(rows)
    mp.to_parquet(PROCESSED / "season_pressing_matches.parquet", index=False)
    print(mp.groupby("barca")[["pressures_per_opp_poss_min", "ppda", "counterpress_rate", "press_height",
                               "regain5_after_pressure"]].mean().round(3), flush=True)

    # --- 360 proxy: distance from the opponent carrier to the nearest Barca player
    e_season = ev[ev.match_id.isin(season.match_id)]
    cd = S.carrier_distance_360(e_season, fr[fr.match_id.isin(season.match_id)], BARCA)
    cd = cd.merge(season[["match_id", "match_date"]], on="match_id")
    cd.to_parquet(PROCESSED / "season_carrier_dist.parquet", index=False)
    print("360 carrier events:", len(cd), "median nearest Barca player (m):", round(cd.nearest.median(), 2), flush=True)

    # --- player pressing (events), per 90 of on-pitch time approximated by event minutes
    press = e_season[(e_season.type == "Pressure") & (e_season.team == BARCA)]
    mins = (e_season[e_season.team == BARCA].groupby(["match_id", "player"]).minute.agg(["min", "max"]))
    mins = (mins["max"] - mins["min"]).clip(lower=1).groupby("player").sum()
    pl = press.groupby("player").agg(pressures=("id", "size"), counterpresses=("counterpress", "sum"),
                                     mean_x=("x", "mean"))
    pl["minutes_proxy"] = mins.reindex(pl.index)
    pl["pressures_p90"] = pl.pressures / pl.minutes_proxy * 90
    pl = pl[pl.minutes_proxy >= 450].sort_values("pressures_p90", ascending=False)
    pl.reset_index().to_parquet(PROCESSED / "season_pressing_players.parquet", index=False)
    print(pl.head(12).round(2), flush=True)

    # --- pressure-success model across the men's 360 pool
    train = SM.build_training_table(ev, fr)
    print("pressure-success training rows:", len(train), "matches:", train.match_id.nunique(), flush=True)
    model, oof, rep = SM.fit_evaluate(train)
    print(rep, flush=True)
    train.assign(p_regain=oof).to_parquet(PROCESSED / "pressure_success_oof.parquet", index=False)
    with open(MODELS / "pressure_success.pkl", "wb") as f:
        pickle.dump(model, f)
    json.dump(rep, open(MODELS / "pressure_success.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
