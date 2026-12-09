"""Bayesian finishing skill (Barca 2020/21 + Messi's La Liga career) and post-shot xG / goalkeeper evaluation.

Needs: train_xg.py outputs (models/test_predictions.parquet, models/oof_predictions.parquet).
Outputs: models/finishing_2020_21.csv, models/finishing_messi_career.csv, models/finishing_diag.json,
         models/psxg_scores.json, models/psxg_goalkeepers.csv, models/psxg_test.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from barca_analytics.config import MODELS, PROCESSED, load_config  # noqa: E402
from barca_analytics.xg import evaluate as E  # noqa: E402
from barca_analytics.xg.finishing import fit_finishing  # noqa: E402
from barca_analytics.xg.psxg import PSxG, psxg_table  # noqa: E402

CFG = load_config("sources")
BARCA = CFG["statsbomb"]["barca_team_name"]
MESSI = "Lionel Andrés Messi Cuccittini"


def main():
    feats = pd.read_parquet(PROCESSED / "shot_features.parquet")
    test = pd.read_parquet(MODELS / "test_predictions.parquet")
    oof = pd.read_parquet(MODELS / "oof_predictions.parquet")[["shot_id", "oof_final"]]
    nonpen = feats[~feats.is_penalty].copy()
    xg = pd.concat([test[["shot_id", "p_final"]].rename(columns={"p_final": "xg"}),
                    oof.rename(columns={"oof_final": "xg"})])
    nonpen = nonpen.merge(xg, on="shot_id", how="inner")

    # ---------------- finishing skill, Barca 2020/21 (out-of-sample xG)
    b21 = nonpen[nonpen.is_test & (nonpen.team == BARCA)]
    summ21, diag21, _ = fit_finishing(b21, min_shots=15)
    summ21.to_csv(MODELS / "finishing_2020_21.csv", index=False)
    print(summ21.round(3).to_string(), "\n", diag21, flush=True)

    # ---------------- Messi career arc: Barca La Liga 2004/05 - 2020/21, Messi split by season
    ll = nonpen[(nonpen.competition == "La Liga") & (nonpen.team == BARCA)].copy()
    ll["unit"] = np.where(ll.player == MESSI, "Messi " + ll.season.astype(str), ll.player)
    summ_c, diag_c, _ = fit_finishing(ll, player_col="unit", min_shots=20)
    messi = summ_c[summ_c.player.str.startswith("Messi ")].copy()
    messi["season"] = messi.player.str.replace("Messi ", "")
    messi = messi.sort_values("season")
    messi.to_csv(MODELS / "finishing_messi_career.csv", index=False)
    summ_c.to_csv(MODELS / "finishing_barca_laliga_all.csv", index=False)
    print(messi.round(3).to_string(), "\n", diag_c, flush=True)
    json.dump(dict(season_2020_21=diag21, career=diag_c), open(MODELS / "finishing_diag.json", "w"), indent=2)

    # ---------------- post-shot xG
    ff = pd.read_parquet(PROCESSED / "freeze_frames.parquet")
    s = psxg_table(nonpen.rename(columns={"xg": "xg_pre"}), ff)
    tr, te = s[~s.is_test], s[s.is_test].copy()
    model = PSxG().fit(tr)
    te["psxg"] = model.predict(te)
    sc = dict(test=E.scores(te.goal, te.psxg), test_statsbomb_preshot=E.scores(te.goal, te.statsbomb_xg),
              test_our_preshot=E.scores(te.goal, te.xg_pre), n_train=len(tr))
    print(json.dumps(sc, indent=1, default=float), flush=True)
    json.dump(sc, open(MODELS / "psxg_scores.json", "w"), indent=2, default=float)
    # goalkeeper names from the event table (player_id -> name)
    ev = pd.read_parquet(PROCESSED / "events.parquet", columns=["player_id", "player"]).dropna().drop_duplicates(
        "player_id")
    te["goalkeeper"] = te.gk_id.map(ev.set_index("player_id").player)
    faced = te[te.team != BARCA]
    gk = faced.groupby("goalkeeper").agg(shots_on_target=("goal", "size"), goals=("goal", "sum"),
                                         psxg=("psxg", "sum")).reset_index()
    gk["goals_prevented"] = gk.psxg - gk.goals
    gk.to_csv(MODELS / "psxg_goalkeepers.csv", index=False)
    te.to_parquet(MODELS / "psxg_test.parquet", index=False)
    print(gk.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
