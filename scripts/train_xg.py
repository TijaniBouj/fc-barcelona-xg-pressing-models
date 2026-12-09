"""Train and evaluate the xG stack.

Design
------
* training pool: every men's non-penalty shot in StatsBomb open data, except the held-out test set
* test set: all 35 Barcelona La Liga 2020/21 matches (shots by and against Barca), never seen in training/tuning
* models: distance+angle logistic baseline; monotone GBM (tuned by match-grouped CV); GATv2 shot GNN (frame-averaged);
  logistic stacker on out-of-fold logits; beta calibration on stacked out-of-fold predictions
* benchmark: StatsBomb's own xG on exactly the same test shots
* extra experiments: leave-one-competition-out (GBM), La Liga domain adaptation (first half of 2020/21 added)

Usage:  python scripts/train_xg.py [--stage features|gbm|gnn|stack|experiments|all] [--gnn-seeds 3]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from barca_analytics.config import MODELS, PROCESSED, load_config  # noqa: E402
from barca_analytics.xg import evaluate as E  # noqa: E402
from barca_analytics.xg import gbm as G  # noqa: E402
from barca_analytics.xg.calibration import BetaCalibrator, IsotonicCalibrator  # noqa: E402
from barca_analytics.xg.features import build_features  # noqa: E402

CFG = load_config("sources")
FEAT = PROCESSED / "shot_features.parquet"
N_SPLITS = 5


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stage_features():
    shots = pd.read_parquet(PROCESSED / "shots.parquet")
    ff = pd.read_parquet(PROCESSED / "freeze_frames.parquet")
    matches = pd.read_parquet(PROCESSED / "matches.parquet")
    shots = shots.merge(matches[["match_id", "competition_id", "season_id", "competition", "season", "match_date",
                                 "is_barca"]], on="match_id", how="left")
    log(f"shots {len(shots):,}; building features ...")
    f = build_features(shots, ff)
    t = CFG["statsbomb"]["barca_test_season"]
    f["is_test"] = (f.competition_id == t["competition_id"]) & (f.season_id == t["season_id"]) & f.is_barca
    f["is_penalty"] = f.shot_type == "Penalty"
    f.to_parquet(FEAT, index=False)
    log(f"features saved: {f.shape}, test shots {int(f.is_test.sum())}, penalties {int(f.is_penalty.sum())}")


def load_split():
    f = pd.read_parquet(FEAT)
    f = f[~f.is_penalty & f.x.notna()].reset_index(drop=True)
    tr = f[~f.is_test].reset_index(drop=True)
    te = f[f.is_test].reset_index(drop=True)
    assert not set(tr.match_id) & set(te.match_id), "test matches leaked into training"
    return f, tr, te


def folds(tr):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(N_SPLITS).split(tr, tr.goal.values, tr.match_id.values))


def stage_gbm(n_configs=12):
    _, tr, te = load_split()
    y, g = tr.goal.values, tr.match_id.values
    log(f"train {len(tr):,} shots / {tr.match_id.nunique()} matches; test {len(te):,} / {te.match_id.nunique()}")
    best, res = G.tune(tr, y, g, n_configs=n_configs, n_splits=N_SPLITS)
    res.to_csv(MODELS / "gbm_tuning.csv", index=False)
    log("best params", best)
    oof = G.oof_predict(tr, y, g, best, n_splits=N_SPLITS)
    model = G.GBMxG(best, n_seeds=3).fit(tr, y)
    base = G.baseline_logit(tr, y)
    pd.DataFrame(dict(shot_id=tr.shot_id, oof_gbm=oof, oof_base=base(tr))).to_parquet(MODELS / "oof_gbm.parquet")
    pd.DataFrame(dict(shot_id=te.shot_id, p_gbm=model.predict(te), p_base=base(te))).to_parquet(
        MODELS / "test_gbm.parquet")
    with open(MODELS / "gbm.pkl", "wb") as fh:
        pickle.dump(dict(model=model, params=best), fh)
    log("GBM OOF", E.scores(y, oof))


def stage_gnn(n_seeds=3, epochs=60):
    import torch
    from barca_analytics.xg import gnn as N
    from barca_analytics.xg.graphs import build_graphs

    torch.set_num_threads(max(1, torch.get_num_threads()))
    _, tr, te = load_split()
    ff = pd.read_parquet(PROCESSED / "freeze_frames.parquet")
    log("building graphs ...")
    gtr, gte = build_graphs(tr, ff), build_graphs(te, ff)
    ctx_dim = gtr[0].ctx.shape[1]
    y = tr.goal.values
    oof = np.zeros(len(tr))
    rng = np.random.default_rng(0)
    for k, (a, b) in enumerate(folds(tr)):
        # inner validation split by match for early stopping
        ms = tr.match_id.values[a]
        val_m = set(rng.choice(np.unique(ms), size=max(1, len(np.unique(ms)) // 10), replace=False))
        inner_va = a[np.isin(ms, list(val_m))]
        inner_tr = a[~np.isin(ms, list(val_m))]
        t0 = time.time()
        model, vl = N.fit([gtr[i] for i in inner_tr], [gtr[i] for i in inner_va], ctx_dim, seed=k, epochs=epochs)
        oof[b] = N.predict(model, [gtr[i] for i in b])
        log(f"GNN fold {k}: val {vl:.4f}, fold log loss {E.scores(y[b], oof[b])['log_loss']:.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(dict(shot_id=tr.shot_id, oof_gnn=oof)).to_parquet(MODELS / "oof_gnn.parquet")
    log("GNN OOF", E.scores(y, oof))
    # final seed ensemble on all training data
    ms = tr.match_id.values
    preds, states = [], []
    for s in range(n_seeds):
        val_m = set(rng.choice(np.unique(ms), size=len(np.unique(ms)) // 10, replace=False))
        va = np.flatnonzero(np.isin(ms, list(val_m)))
        trn = np.flatnonzero(~np.isin(ms, list(val_m)))
        model, vl = N.fit([gtr[i] for i in trn], [gtr[i] for i in va], ctx_dim, seed=100 + s, epochs=epochs)
        preds.append(N.predict(model, gte))
        states.append(model.state_dict())
        log(f"GNN final seed {s}: val {vl:.4f}")
    torch.save(dict(states=states, ctx_dim=ctx_dim), MODELS / "gnn.pt")
    pd.DataFrame(dict(shot_id=te.shot_id, p_gnn=np.mean(preds, axis=0))).to_parquet(MODELS / "test_gnn.parquet")


def stage_stack():
    from sklearn.linear_model import LogisticRegression

    _, tr, te = load_split()
    oof = tr[["shot_id", "goal", "match_id"]].merge(pd.read_parquet(MODELS / "oof_gbm.parquet"), on="shot_id")
    oof = oof.merge(pd.read_parquet(MODELS / "oof_gnn.parquet"), on="shot_id")
    tst = te.merge(pd.read_parquet(MODELS / "test_gbm.parquet"), on="shot_id").merge(
        pd.read_parquet(MODELS / "test_gnn.parquet"), on="shot_id")
    Z = np.column_stack([E.logit(oof.oof_gbm), E.logit(oof.oof_gnn)])
    # second-level OOF for the stacker itself (so calibration is fitted on honest predictions)
    stack_oof = np.zeros(len(oof))
    for a, b in folds(oof):
        stack_oof[b] = LogisticRegression(C=1.0).fit(Z[a], oof.goal.values[a]).predict_proba(Z[b])[:, 1]
    stacker = LogisticRegression(C=1.0).fit(Z, oof.goal.values)
    cal_beta = BetaCalibrator().fit(stack_oof, oof.goal.values)
    cal_iso = IsotonicCalibrator().fit(stack_oof, oof.goal.values)
    Zt = np.column_stack([E.logit(tst.p_gbm), E.logit(tst.p_gnn)])
    tst["p_stack"] = stacker.predict_proba(Zt)[:, 1]
    tst["p_final"] = cal_beta.predict(tst.p_stack)
    tst["p_stack_iso"] = cal_iso.predict(tst.p_stack)
    oof["oof_stack"] = stack_oof
    oof["oof_final"] = cal_beta.predict(stack_oof)
    with open(MODELS / "stack.pkl", "wb") as fh:
        pickle.dump(dict(stacker=stacker, beta=cal_beta, iso=cal_iso, weights=stacker.coef_.tolist()), fh)

    cols = {"p_base": "Baseline (distance+angle)", "p_gbm": "GBM (monotone)", "p_gnn": "GNN (GATv2, FA)",
            "p_stack": "Stack", "p_final": "Stack + beta calibration", "p_stack_iso": "Stack + isotonic",
            "statsbomb_xg": "StatsBomb xG (benchmark)"}
    test_scores = {cols[c]: E.scores(tst.goal, tst[c], tst.p_base) for c in cols}
    oof_scores = {"Baseline": E.scores(oof.goal, oof.oof_base), "GBM": E.scores(oof.goal, oof.oof_gbm),
                  "GNN": E.scores(oof.goal, oof.oof_gnn), "Stack": E.scores(oof.goal, oof.oof_stack),
                  "Stack + beta": E.scores(oof.goal, oof.oof_final)}
    ci = E.bootstrap_ci(tst, ["statsbomb_xg", "p_base", "p_gbm", "p_gnn", "p_stack", "p_final"], n_boot=2000)
    ci_b = E.bootstrap_ci(tst, ["statsbomb_xg", "p_base", "p_gbm", "p_gnn", "p_stack", "p_final"], n_boot=2000,
                          metric="brier")
    tst.to_parquet(MODELS / "test_predictions.parquet", index=False)
    oof.to_parquet(MODELS / "oof_predictions.parquet", index=False)
    json.dump(dict(test=test_scores, oof=oof_scores, stack_weights=stacker.coef_.tolist(),
                   beta=dict(a=cal_beta.a, b=cal_beta.b, c=cal_beta.c)),
              open(MODELS / "xg_scores.json", "w"), indent=2, default=float)
    ci.to_csv(MODELS / "xg_bootstrap_logloss.csv", index=False)
    ci_b.to_csv(MODELS / "xg_bootstrap_brier.csv", index=False)
    log("TEST (Barca 2020/21):\n" + pd.DataFrame(test_scores).T.round(4).to_string())
    log("OOF (training pool):\n" + pd.DataFrame(oof_scores).T.round(4).to_string())
    log("bootstrap log loss:\n" + ci.round(4).to_string())


def stage_experiments():
    _, tr, te = load_split()
    with open(MODELS / "gbm.pkl", "rb") as fh:
        params = pickle.load(fh)["params"]
    rows = []
    # leave-one-competition-out on the larger recent competitions
    comps = tr.groupby(["competition", "season"]).size().sort_values(ascending=False)
    targets = [c for c in comps.index if comps[c] > 1200][:8]
    for comp, season in targets:
        m = (tr.competition == comp) & (tr.season == season)
        model = G.GBMxG(params, n_seeds=1).fit(tr[~m], tr.goal.values[~m])
        p = model.predict(tr[m])
        s = E.scores(tr.goal.values[m], p)
        sb_ = E.scores(tr.goal.values[m], tr.statsbomb_xg.values[m])
        rows.append(dict(experiment="LOCO", competition=f"{comp} {season}", n=int(m.sum()),
                         log_loss=s["log_loss"], log_loss_statsbomb=sb_["log_loss"], ece=s["ece"],
                         cal_slope=s["cal_slope"]))
        log(rows[-1])
    # domain adaptation: add the first half of Barca 2020/21 to training, evaluate on the second half
    te = te.copy()
    h1 = te.match_date < "2021-01-01"
    for name, train in [("pool only", tr), ("pool + Barca H1", pd.concat([tr, te[h1]], ignore_index=True))]:
        model = G.GBMxG(params, n_seeds=2).fit(train, train.goal.values)
        p = model.predict(te[~h1])
        s = E.scores(te.goal.values[~h1], p)
        rows.append(dict(experiment="domain adaptation", competition=name, n=int((~h1).sum()),
                         log_loss=s["log_loss"], log_loss_statsbomb=E.scores(te.goal.values[~h1],
                                                                             te.statsbomb_xg.values[~h1])["log_loss"],
                         ece=s["ece"], cal_slope=s["cal_slope"]))
        log(rows[-1])
    pd.DataFrame(rows).to_csv(MODELS / "xg_experiments.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--gnn-seeds", type=int, default=3)
    ap.add_argument("--gnn-epochs", type=int, default=60)
    ap.add_argument("--n-configs", type=int, default=12)
    a = ap.parse_args()
    st = a.stage
    if st in ("features", "all"):
        stage_features()
    if st in ("gbm", "all"):
        stage_gbm(a.n_configs)
    if st in ("gnn", "all"):
        stage_gnn(a.gnn_seeds, a.gnn_epochs)
    if st in ("stack", "all"):
        stage_stack()
    if st in ("experiments", "all"):
        stage_experiments()
