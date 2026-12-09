"""Clasico pressing: sync, calibrate three pressure models against StatsBomb pressures, compute metrics.

Outputs: data/processed/pressing_*.parquet and models/pressing_calibration.csv
"""
from __future__ import annotations

import json
import pickle
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from barca_analytics.config import MODELS, PROCESSED, load_config  # noqa: E402
from barca_analytics.pressing import metrics as M  # noqa: E402
from barca_analytics.pressing.pipeline import GRIDS, SB_TO_SC, calibrate, prepare_match, sb_pressures  # noqa: E402
from barca_analytics.pressing.pressure_models import (PressureParams, defender_pressure_table, is_pressing,  # noqa: E402
                                                      match_to_statsbomb, pressure_episodes)


def main():
    entries = load_config("sources")["skillcorner"]["matches"]
    matches = []
    for e in entries:
        m = prepare_match(e)
        m["sbp"] = sb_pressures(m)
        matches.append(m)
        print(e["label"], json.dumps({k: (v if not isinstance(v, dict) else {str(a): round(b, 2) for a, b in v.items()})
                                      for k, v in m["sync"].items()}, default=float), flush=True)

    cal = pd.concat([calibrate(matches, model, grid) for model, grid in GRIDS.items()], ignore_index=True)
    cal.to_csv(MODELS / "pressing_calibration.csv", index=False)
    best = {}
    for model in GRIDS:
        row = cal[cal.model == model].iloc[0]
        g = {k: row[k] for k in GRIDS[model][0]}
        best[model] = replace(PressureParams(), **g)
        print(f"best {model}: {g}  P={row.precision:.3f} R={row.recall_detectable:.3f} F1={row.f1:.3f}", flush=True)

    team_rows, player_rows, ep_all, sync_rows, val_rows = [], [], [], [], []
    for m in matches:
        lab = m["entry"]["label"]
        sync_rows.append(dict(match=lab, **{k: v for k, v in m["sync"].items() if not isinstance(v, dict)}))
        for model, params in best.items():
            dp = defender_pressure_table(m["trk"], m["ft"], m["home"], m["away"], m["home_dir"], params)
            flags = is_pressing(dp, model, params)
            ep = pressure_episodes(dp, flags)
            r = match_to_statsbomb(ep, m["sbp"], SB_TO_SC)
            val_rows.append(dict(match=lab, model=model, **r))
            for team in (m["home"], m["away"]):
                team_rows.append(dict(match=lab, model=model, coach=m["entry"]["barca_coach"],
                                      **M.team_metrics(ep, dp, m["ft"], flags, team)))
                if model == "bekkers":
                    pm = M.player_metrics(ep, dp, m["ft"], team).reset_index().rename(columns={"index": "name"})
                    player_rows.append(pm.assign(match=lab, team=team))
            ep_all.append(ep.assign(match=lab, model=model))
        # StatsBomb-tagged pressures for the same matches, for comparison with the tracking-derived ones
        m["sbp"].assign(match=lab).drop(columns=["sc_team"], errors="ignore").to_parquet(
            PROCESSED / f"pressing_sb_pressures_{m['entry']['skillcorner_id']}.parquet", index=False)
        m["events"].to_parquet(PROCESSED / f"synced_events_{m['entry']['skillcorner_id']}.parquet", index=False)
        m["ft"].to_parquet(PROCESSED / f"frames_{m['entry']['skillcorner_id']}.parquet", index=False)

    pd.DataFrame(team_rows).to_parquet(PROCESSED / "pressing_team_metrics.parquet", index=False)
    pd.concat(player_rows, ignore_index=True).to_parquet(PROCESSED / "pressing_player_metrics.parquet", index=False)
    pd.concat(ep_all, ignore_index=True).to_parquet(PROCESSED / "pressing_episodes.parquet", index=False)
    pd.DataFrame(sync_rows).to_parquet(PROCESSED / "pressing_sync.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(PROCESSED / "pressing_validation.parquet", index=False)
    with open(MODELS / "pressing_params.pkl", "wb") as f:
        pickle.dump({k: asdict(v) for k, v in best.items()}, f)
    print(pd.DataFrame(team_rows)[["match", "model", "team", "pressures_per_oop_min", "pressures_per_visible_min",
                                   "onset_dist_mean", "intensity_mean", "regain5_rate", "counterpress_rate_5s"]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
