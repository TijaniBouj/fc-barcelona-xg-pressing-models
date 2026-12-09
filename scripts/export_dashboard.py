"""Export compact JSON files for the interactive dashboard.

Every file is {"rows": [...], "meta": [...]}; meta carries this script's own source so readers
can see exactly how each table was derived from the project's model outputs.

Usage:  python scripts/export_dashboard.py
Writes: reports/dashboard_data/*.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from barca_analytics.config import MODELS, PROCESSED, ROOT
from barca_analytics.viz.pitch import short_name

OUT = ROOT / "reports" / "dashboard_data"
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text(encoding="utf-8")


def clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 5)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def write(name: str, df: pd.DataFrame, inputs: str):
    rows = [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]
    meta = [{"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


# ---------------------------------------------------------------- xG: test shots (Barça 2020/21 held out)
t = pd.read_parquet(MODELS / "test_predictions.parquet")
t["match_date"] = pd.to_datetime(t.match_date).dt.strftime("%Y-%m-%d")
# In test_predictions, is_barca marks a Barça *match*; the shooting side comes from the team name.
t["is_barca"] = t.team == "Barcelona"
mt = pd.read_parquet(PROCESSED / "matches.parquet").set_index("match_id")
opp = mt.home_team.where(mt.home_team != "Barcelona", mt.away_team)
t["opponent"] = t.match_id.map(opp)
t["player"] = t.player.map(short_name)
shots = t[["shot_id", "match_id", "match_date", "opponent", "minute", "team", "is_barca", "player",
           "x", "y", "goal", "outcome", "body_part", "play_pattern", "distance", "unblocked_frac",
           "n_opp_triangle", "p_final", "statsbomb_xg", "p_gbm", "p_gnn", "p_base"]].copy()
shots["side"] = np.where(shots.is_barca, "Barcelona", "Opponents")
shots["goal"] = shots.goal.astype(int)
write("test_shots", shots, "models/test_predictions.parquet")

# ---------------------------------------------------------------- xG: model scores (test + pool OOF)
S = json.loads((MODELS / "xg_scores.json").read_text())
keys = {"Baseline (distance+angle)": "base", "GBM (monotone)": "gbm", "GNN (GATv2, FA)": "gnn",
        "Stack": "stack", "Stack + beta calibration": "final", "Stack + isotonic": "iso",
        "StatsBomb xG (benchmark)": "statsbomb", "Baseline": "base", "GBM": "gbm", "GNN": "gnn",
        "Stack + beta": "final"}
labels = {"base": "Baseline logit (distance + angle)", "gbm": "Monotone GBM", "gnn": "GATv2 shot GNN",
          "stack": "Stack (GBM + GNN)", "final": "Stack + beta calibration (final)",
          "iso": "Stack + isotonic", "statsbomb": "StatsBomb xG (benchmark)"}
rows = []
for split in ("test", "oof"):
    for name, m in S[split].items():
        k = keys[name]
        rows.append(dict(id=f"{split}:{k}", split=split, key=k, model=labels[k], **m))
scores = pd.DataFrame(rows)
oof = pd.read_parquet(MODELS / "oof_predictions.parquet")
oof = oof.merge(pd.read_parquet(PROCESSED / "shot_features.parquet", columns=["shot_id", "statsbomb_xg"]),
                on="shot_id", how="left")
if oof.statsbomb_xg.notna().all():  # pool benchmark on exactly the same OOF shots
    from barca_analytics.xg.evaluate import scores as score_fn
    sb = score_fn(oof.goal.values, oof.statsbomb_xg.clip(1e-4, 1 - 1e-4).values)
    scores = pd.concat([scores, pd.DataFrame([dict(id="oof:statsbomb", split="oof", key="statsbomb",
                                                   model=labels["statsbomb"], **sb)])])
write("model_scores", scores, "models/xg_scores.json, models/oof_predictions.parquet, data/processed/shot_features.parquet")

# ---------------------------------------------------------------- xG: bootstrap CI vs StatsBomb
b = pd.read_csv(MODELS / "xg_bootstrap_logloss.csv")
bmap = {"statsbomb_xg": "statsbomb", "p_base": "base", "p_gbm": "gbm", "p_gnn": "gnn",
        "p_stack": "stack", "p_final": "final"}
b["key"] = b.model.map(bmap)
b["model"] = b.key.map(labels)
write("bootstrap_logloss", b[["key", "model", "point", "lo", "hi", "diff_vs_first", "diff_lo", "diff_hi"]],
      "models/xg_bootstrap_logloss.csv (match-level bootstrap, 2,000 resamples)")

# ---------------------------------------------------------------- xG: transfer experiments
e = pd.read_csv(MODELS / "xg_experiments.csv")
e["delta"] = e.log_loss - e.log_loss_statsbomb
e["id"] = e.experiment + ":" + e.competition
write("experiments", e, "models/xg_experiments.csv")

# ---------------------------------------------------------------- finishing + PSxG
f = pd.read_csv(MODELS / "finishing_2020_21.csv")
f["player"] = f.player.map(short_name)
write("finishing_2021", f, "models/finishing_2020_21.csv (PyMC hierarchical offset model)")
mc = pd.read_csv(MODELS / "finishing_messi_career.csv")
write("messi_career", mc.drop(columns="player"), "models/finishing_messi_career.csv")
gk = pd.read_csv(MODELS / "psxg_goalkeepers.csv")
gk["goalkeeper"] = gk.goalkeeper.map(short_name)
write("psxg_gk", gk, "models/psxg_goalkeepers.csv")

# ---------------------------------------------------------------- pressing: Clásicos (SkillCorner)
cal = pd.read_csv(MODELS / "pressing_calibration.csv")
best = cal.loc[cal.groupby("model").f1.idxmax()].copy()
best["setting"] = best.apply(lambda r: {"distance": f"radius {r.radius:g} m",
                                         "andrienko": f"oval, threshold {r.andrienko_thr:g}",
                                         "bekkers": f"P(intercept) ≥ {r.p_thr:g} within {r.horizon:g} s"}[r.model],
                             axis=1)
write("pressing_calibration", best[["model", "setting", "precision", "recall_detectable", "f1", "n_detected"]],
      "models/pressing_calibration.csv (best F1 per model vs StatsBomb Pressure events)")
tm = pd.read_parquet(PROCESSED / "pressing_team_metrics.parquet")
tm = tm[tm.model == "distance"].copy()
tm["team"] = tm.team.replace({"FC Barcelona": "Barcelona"})
tm["id"] = tm.match + ":" + tm.team
write("clasico_team", tm.drop(columns="model"), "data/processed/pressing_team_metrics.parquet (distance model)")
pm = pd.read_parquet(PROCESSED / "pressing_player_metrics.parquet")
pm = pm[(pm.team == "FC Barcelona") & (pm.visible_oop_min >= 5)]
write("clasico_players", pm.drop(columns="team"), "data/processed/pressing_player_metrics.parquet")
sy = pd.read_parquet(PROCESSED / "pressing_sync.parquet")
write("sync_quality", sy, "data/processed/pressing_sync.parquet")

# ---------------------------------------------------------------- pressing: season 2020/21 (StatsBomb)
sm = pd.read_parquet(PROCESSED / "season_pressing_matches.parquet")
sm["match_date"] = pd.to_datetime(sm.match_date).dt.strftime("%Y-%m-%d")
sm["side"] = np.where(sm.barca, "Barcelona", "Opponents")
sm["id"] = sm.match_id.astype(str) + ":" + sm.side
write("season_matches", sm, "data/processed/season_pressing_matches.parquet")
sp = pd.read_parquet(PROCESSED / "season_pressing_players.parquet")
sp["player"] = sp.player.map(short_name)
write("season_players", sp, "data/processed/season_pressing_players.parquet")

cd = pd.read_parquet(PROCESSED / "season_carrier_dist.parquet")
cd["zone"] = pd.cut(cd.x, [0, 40, 80, 120], labels=["Opponent build-up third", "Middle third",
                                                    "Barça defensive third"])
bins = np.arange(0, 15.5, 0.5)
hist = []
for zone, g in cd.groupby("zone", observed=True):
    h, _ = np.histogram(g.nearest.clip(upper=14.99), bins=bins)
    for lo, n in zip(bins[:-1], h):
        hist.append(dict(zone=str(zone), bin_lo=lo, share=n / len(g), events=len(g),
                         median=g.nearest.median()))
write("carrier_distance", pd.DataFrame(hist),
      "data/processed/season_carrier_dist.parquet (36k opponent on-ball events, 360 frames; >15 m in last bin)")

ps = pd.read_parquet(PROCESSED / "pressure_success_oof.parquet")
s = ps[ps.match_id.isin(set(sm.match_id))].copy()
s["side"] = np.where(s.team == "Barcelona", "Barcelona", "Opponents")
s["zone"] = pd.cut(s.press_x, [-1, 40, 80, 121], labels=["Own third", "Middle third", "Attacking third"])
agg = (s.groupby(["side", "zone"], observed=True)
       .agg(pressures=("id", "size"), regained=("label", "mean"), expected=("p_regain", "mean")).reset_index())
tot = s.groupby("side").agg(pressures=("id", "size"), regained=("label", "mean"),
                            expected=("p_regain", "mean")).reset_index().assign(zone="All pitch")
agg = pd.concat([tot, agg])
agg["zone"] = agg.zone.astype(str)
agg["id"] = agg.side + ":" + agg.zone
agg["over_expected"] = agg.regained - agg.expected
write("pressure_success", agg, "data/processed/pressure_success_oof.parquet (out-of-fold P(regain within 5 s))")

# ---------------------------------------------------------------- single facts
psx = json.loads((MODELS / "psxg_scores.json").read_text())
pss = json.loads((MODELS / "pressure_success.json").read_text())
facts = [
    ("stack_w_gbm", S["stack_weights"][0][0], "Stack weight on GBM logit"),
    ("stack_w_gnn", S["stack_weights"][0][1], "Stack weight on GNN logit"),
    ("psxg_auc", psx["test"]["auc"], "Post-shot xG AUC, Barça 2020/21 on-target shots"),
    ("psxg_n", psx["test"]["n"], "On-target shots in the PSxG test"),
    ("success_auc", pss["auc"], "Pressure-success model AUC (pool OOF)"),
    ("success_n", pss["n"], "Pressures in the pressure-success training pool"),
    ("success_base", pss["base_rate"], "Pool regain-within-5 s rate"),
]
write("facts", pd.DataFrame(facts, columns=["key", "value", "label"]),
      "models/xg_scores.json, models/psxg_scores.json, models/pressure_success.json")
