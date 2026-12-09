"""Generate the numbered analysis notebooks (executed afterwards with nbconvert).

Heavy computation lives in scripts/ and src/; notebooks load the processed outputs and tell the story.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = '''import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from barca_analytics.config import PROCESSED, MODELS, FIGURES
from barca_analytics.viz.pitch import set_style, half_pitch, full_pitch, source_note, short_name, BARCA, OPP, THIRD, INK, INK_2, SEQ_BLUE, SERIES
set_style()
pd.set_option("display.precision", 3); pd.set_option("display.width", 160)
BARCA_NAME = "Barcelona"'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)
    print("wrote", name)


# ------------------------------------------------------------------------------------------------ 01
write("01_data_audit.ipynb", [
    md("""# 01 · Data audit

What data is actually available for FC Barcelona from open sources, and how much of it can support an
advanced xG model and a pressing model?

All downloads are pinned to fixed commits (see `configs/sources.yaml`):
- **StatsBomb open data**, the `hudl/open-data` repository: events, shot freeze-frames and 360 frames.
- **SkillCorner open data**, its original 2020 release: broadcast tracking."""),
    code(SETUP),
    code('''matches = pd.read_parquet(PROCESSED / "matches.parquet")
shots = pd.read_parquet(PROCESSED / "shot_features.parquet")
men = matches[matches.gender == "male"]
print(f"men's matches: {len(men):,} | with 360: {men.has_360.sum()} | Barca matches: {men.is_barca.sum()}")
print(f"men's shots: {len(shots):,} | penalties: {shots.is_penalty.sum():,} | test shots (Barca 2020/21): {shots.is_test.sum()}")'''),
    code('''by = (shots[~shots.is_penalty].groupby(["competition", "season"])
        .agg(matches=("match_id", "nunique"), shots=("shot_id", "size"), goal_rate=("goal", "mean"),
             sb_xg_per_shot=("statsbomb_xg", "mean"), has_360=("has_360", "mean"))
        .sort_values("shots", ascending=False))
by.head(20)'''),
    md("""The training pool is dominated by **La Liga, 2004/05 to 2019/20**: the Barça matches from StatsBomb's Messi data biography. Tournaments and the 2015/16 Big-5 release add the rest.

Every StatsBomb shot carries a **freeze-frame** of player positions at the moment of the shot, in every season. That means defender-aware features are available for all ~65k non-penalty shots, not only for the 360 matches."""),
    code('''comp = (shots[~shots.is_penalty].assign(group=lambda d: np.where(d.competition == "La Liga", "La Liga", "Other competitions"))
        .groupby("group").agg(shots=("shot_id", "size"), goal_rate=("goal", "mean")))
fig, ax = plt.subplots(figsize=(8, 4.2))
top = by.reset_index().head(12).iloc[::-1]
labels = top.competition + " " + top.season
ax.barh(labels, top.shots, color=BARCA, height=0.6)
for y, (n, g) in enumerate(zip(top.shots, top.goal_rate)):
    ax.text(n + 60, y, f"{n:,} shots · {g:.1%} goals", va="center", fontsize=8, color=INK_2)
ax.set_xlabel("Non-penalty shots"); ax.set_title("Largest competition-seasons in the xG training pool")
ax.grid(axis="y", visible=False); ax.set_xlim(0, top.shots.max() * 1.45)
source_note(fig); fig.savefig(FIGURES / "01_training_pool.png"); plt.show()'''),
    md("""## The test season: Barça 2020/21
All 35 matches have 360 data. Every shot in them, by Barça and by their opponents, is **held out**: none of these matches is used to train or tune any model."""),
    code('''test = shots[shots.is_test & ~shots.is_penalty]
test.groupby(test.team == BARCA_NAME).agg(shots=("shot_id", "size"), goals=("goal", "sum"),
                                          statsbomb_xg=("statsbomb_xg", "sum")).rename(index={True: "Barcelona", False: "Opponents"})'''),
    code('''import json as _j
from matplotlib.path import Path as MplPath
vis = test.dropna(subset=["visible_area"]).copy()
def goal_visible(s):
    poly = MplPath(np.array(_j.loads(s)).reshape(-1, 2))
    return bool(poly.contains_point((119, 36.5)) and poly.contains_point((119, 43.5)))
try:
    vis["goal_visible"] = vis.visible_area.map(goal_visible)
    print(f"360 frames with both goalposts inside the camera's visible area: {vis.goal_visible.mean():.1%}")
except Exception as e:
    print("could not evaluate visible areas:", e)'''),
    md("""**Tracking data.** SkillCorner's first open release has the two 2019/20 Clásicos. StatsBomb has event data for the same two games, so the tracking and the events can be synchronised (see notebook 06).

| SkillCorner | StatsBomb | Match | Barça coach |
|---|---|---|---|
| 2841 | 303596 | Barcelona 0-0 Real Madrid, 18 Dec 2019 | Valverde |
| 3442 | 303470 | Real Madrid 2-0 Barcelona, 1 Mar 2020 | Setién |"""),
])

# ------------------------------------------------------------------------------------------------ 02
write("02_xg_features.ipynb", [
    md("""# 02 · Shot features from the freeze-frame

The features are in a goal-centred metric frame. The SB pitch is 120 × 80 yards, and 1 SB unit is taken as 1 yard, so the goal mouth keeps its true 7.32 m width.

| Family | Features | Lineage |
|---|---|---|
| Geometry | distance, opening angle, lateral offset | classic xG |
| Shot cone | opponents and teammates in the shot triangle | Lucey et al. 2015 |
| **Unblocked goal fraction** | angular occlusion of the goal mouth by defender bodies | this project |
| **Lane open probability** | Spearman-style time-to-intercept of the ball path by outfield defenders | Spearman et al. 2017, 2018 |
| **GK coverage** | how much of the goal the keeper can reach before the ball | adapted from the above |
| GK geometry | GK depth, distance to shooter, offset from the shot line | Anzer & Bauer 2021 |
| Pressure | nearest opponent, counts within 1/2/3 m | Anzer & Bauer 2021 |
| Context | assist type, previous action, possession tempo, rebound, game state | Decroos et al. 2019 (sequence context) |"""),
    code(SETUP),
    code('''f = pd.read_parquet(PROCESSED / "shot_features.parquet")
f = f[~f.is_penalty]
ff = pd.read_parquet(PROCESSED / "freeze_frames.parquet")
f[["distance", "angle", "unblocked_frac", "lane_open_prob", "gk_cover", "n_opp_triangle", "gk_dist_line", "nearest_opp_dist"]].describe().T'''),
    md("## The defender features separate goals from misses at fixed distance"),
    code('''fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
f["dist_band"] = pd.cut(f.distance, [0, 8, 13, 18, 25], labels=["<8 m", "8-13 m", "13-18 m", "18-25 m"])
for ax, (col, bins, lab) in zip(axes, [("unblocked_frac", [0, .25, .5, .75, 1.0001], "Unblocked goal fraction"),
                                      ("lane_open_prob", [0, .1, .3, .6, 1.0001], "Lane open probability"),
                                      ("gk_cover", [0, .3, .6, .85, 1.0001], "GK coverage")]):
    for k, (band, g) in enumerate(f.dropna(subset=["dist_band"]).groupby("dist_band", observed=True)):
        r = g.groupby(pd.cut(g[col], bins, include_lowest=True), observed=True).goal.agg(["mean", "size"])
        r = r[r["size"] >= 50]
        x = [iv.mid for iv in r.index]
        ax.plot(x, r["mean"], marker="o", color=SERIES[k], label=band)
    ax.set_xlabel(lab); ax.set_ylim(0, None)
axes[0].set_ylabel("Goal rate"); axes[0].legend(title="Shot distance", fontsize=8, title_fontsize=8)
axes[0].set_title("Goal rate rises with the open goal mouth", fontsize=11)
axes[1].set_title("…with a free shooting lane", fontsize=11); axes[2].set_title("…and falls with keeper coverage", fontsize=11)
source_note(fig); fig.savefig(FIGURES / "02_defender_features.png"); plt.show()'''),
    md("## A worked example: one Barça goal and its freeze-frame"),
    code('''from barca_analytics.xg.features import HALF_GOAL
ex = f[f.is_test & (f.team == BARCA_NAME) & (f.goal == 1) & (f.n_players_frame >= 8)].sort_values("statsbomb_xg").iloc[len(f[f.is_test & (f.team == BARCA_NAME) & (f.goal == 1) & (f.n_players_frame >= 8)]) // 2]
fr = ff[ff.shot_id == ex.shot_id]
pitch, ax = half_pitch(figsize=(7, 5.5))
ax.fill([ex.y, 36, 44], [ex.x, 120, 120], color=BARCA, alpha=0.12, zorder=1)
opp, mates = fr[~fr.teammate], fr[fr.teammate]
pitch.scatter(opp.x, opp.y, ax=ax, s=110, color=OPP, edgecolors="white", linewidth=1.5, zorder=3, label="Defenders")
pitch.scatter(mates.x, mates.y, ax=ax, s=110, color=BARCA, alpha=0.45, edgecolors="white", linewidth=1.5, zorder=3, label="Teammates")
pitch.scatter([ex.x], [ex.y], ax=ax, s=220, color=BARCA, marker="*", edgecolors="white", linewidth=1.2, zorder=4, label="Shooter")
ax.legend(loc="lower left", fontsize=8)
mt = pd.read_parquet(PROCESSED / "matches.parquet").set_index("match_id").loc[ex.match_id]
opp_name = mt.away_team if mt.home_team == BARCA_NAME else mt.home_team
ax.set_title(f"{short_name(ex.player)} vs {opp_name} ({ex.match_date}): unblocked goal {ex.unblocked_frac:.0%}, "
             f"lane open {ex.lane_open_prob:.0%}, GK coverage {ex.gk_cover:.0%}, StatsBomb xG {ex.statsbomb_xg:.2f}", fontsize=9.5)
source_note(ax.figure); ax.figure.savefig(FIGURES / "02_example_freeze_frame.png"); plt.show()'''),
    code('''corr = f[["distance", "angle", "unblocked_frac", "lane_open_prob", "gk_cover", "n_opp_triangle", "gk_offset_line", "nearest_opp_dist", "statsbomb_xg", "goal"]].corr(method="spearman")
corr[["goal", "statsbomb_xg"]].sort_values("goal")'''),
])

# ------------------------------------------------------------------------------------------------ 03
write("03_xg_models.ipynb", [
    md("""# 03 · Models, calibration and benchmark

**Protocol**
- **Training pool:** 64,995 men's non-penalty shots.
- **Tuning:** 5-fold CV grouped by match, so no match is ever in both train and validation.
- **Test set:** all 827 non-penalty shots from **Barça's 35 La Liga 2020/21 matches**, by Barça and by their opponents, never seen in training.
- **Benchmark:** StatsBomb's own xG on the same shots.

**Models**
1. **Baseline:** logistic regression on distance and angle, the "average global" xG.
2. **GBM:** scikit-learn `HistGradientBoostingClassifier` with native categorical splits and **monotonic constraints**: distance↓, angle↑, unblocked fraction↑, lane open↑, blockers↓, GK coverage↓.
3. **GNN:** GATv2 message passing over the freeze-frame graph (shooter, all players, two posts), with a context MLP. It is made **exactly reflection-invariant** by frame averaging (TacticAI-style).
4. **Stack:** logistic regression on the out-of-fold logits of models 2 and 3, then **beta calibration** (Kull et al. 2017) fitted on second-level out-of-fold predictions."""),
    code(SETUP),
    code('''S = json.load(open(MODELS / "xg_scores.json"))
test_tbl = pd.DataFrame(S["test"]).T[["n", "goals", "xg_sum", "log_loss", "brier", "brier_skill", "auc", "ece", "cal_slope", "cal_intercept"]]
test_tbl'''),
    code('''pd.DataFrame(S["oof"]).T[["log_loss", "brier", "auc", "ece", "cal_slope"]]'''),
    md("### Uncertainty: match-level bootstrap (2,000 resamples of the 35 test matches)"),
    code('''ci = pd.read_csv(MODELS / "xg_bootstrap_logloss.csv"); ci["model"] = ci.model.map({"statsbomb_xg": "StatsBomb xG", "p_base": "Baseline", "p_gbm": "GBM", "p_gnn": "GNN", "p_stack": "Stack", "p_final": "Stack + beta"})
ci'''),
    code('''fig, ax = plt.subplots(figsize=(7.5, 3.6))
c = ci.iloc[::-1]
ax.errorbar(c.point, range(len(c)), xerr=[c.point - c.lo, c.hi - c.point], fmt="o", color=BARCA, ecolor="#84b9f3", elinewidth=3, capsize=0, markersize=8)
ax.set_yticks(range(len(c)), c.model); ax.set_xlabel("Test log loss (lower is better), 95% match-bootstrap CI")
ax.set_title("Barça 2020/21 held-out shots"); ax.grid(axis="y", visible=False)
source_note(fig); fig.savefig(FIGURES / "03_logloss_ci.png"); plt.show()'''),
    md("### Calibration"),
    code('''from barca_analytics.xg.evaluate import reliability_table
tst = pd.read_parquet(MODELS / "test_predictions.parquet")
oof = pd.read_parquet(MODELS / "oof_predictions.parquet")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (df, cols, title) in zip(axes, [
        (oof, [("oof_base", "Baseline", SERIES[3]), ("oof_final", "Stack + beta", BARCA)], "Training pool (out-of-fold, 65k shots)"),
        (tst, [("p_base", "Baseline", SERIES[3]), ("statsbomb_xg", "StatsBomb xG", OPP), ("p_final", "Stack + beta", BARCA)], f"Barça 2020/21 test ({len(tst)} non-penalty shots)")]):
    ax.plot([0, 0.8], [0, 0.8], color="#c2c2c2", lw=1, ls="--")
    for col, lab, colr in cols:
        r = reliability_table(df.goal if "goal" in df else df.goal, df[col], n_bins=10 if len(df) < 2000 else 20)
        ax.plot(r.p_mean, r.y_mean, marker="o", color=colr, label=lab, markersize=6)
    ax.set_xlabel("Predicted xG (bin mean)"); ax.set_ylabel("Observed goal rate"); ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8); ax.legend(fontsize=8)
source_note(fig); fig.savefig(FIGURES / "03_reliability.png"); plt.show()'''),
    md("### Leave-one-competition-out and La Liga domain adaptation"),
    code('''pd.read_csv(MODELS / "xg_experiments.csv")'''),
    md("### What the GBM relies on: permutation importance on the test set"),
    code('''import pickle
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss
bundle = pickle.load(open(MODELS / "gbm.pkl", "rb")); gbm = bundle["model"]
feat = pd.read_parquet(PROCESSED / "shot_features.parquet")
te = feat[feat.is_test & ~feat.is_penalty].reset_index(drop=True)
X = gbm.X(te); m0 = gbm.models[0]
pi = permutation_importance(m0, X, te.goal.values, scoring="neg_log_loss", n_repeats=10, random_state=0)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.barh(imp.index[::-1], imp.values[::-1], color=BARCA, height=0.6)
ax.set_xlabel("Increase in test log loss when the feature is shuffled"); ax.set_title("GBM permutation importance (Barça 2020/21 test)")
ax.grid(axis="y", visible=False); source_note(fig); fig.savefig(FIGURES / "03_permutation_importance.png"); plt.show()'''),
    code('''from sklearn.inspection import partial_dependence
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=False)
Xtr = gbm.X(feat[~feat.is_test & ~feat.is_penalty].sample(3000, random_state=0))
labels = {"distance": "Distance to goal (m) ↓", "unblocked_frac": "Unblocked goal fraction ↑",
          "lane_open_prob": "Lane open probability ↑", "gk_cover": "GK coverage ↓"}
for ax, col in zip(axes, labels):
    pdp = partial_dependence(m0, Xtr, [col], kind="average", grid_resolution=25, method="brute",
                             response_method="predict_proba", percentiles=(0.02, 0.98))
    ax.plot(pdp["grid_values"][0], pdp["average"][0], color=BARCA)
    ax.set_xlabel(labels[col]); ax.set_ylim(0, None)
axes[0].set_ylabel("Average predicted xG")
fig.suptitle("Partial dependence of the GBM on its monotone-constrained features", x=0.01, ha="left", fontsize=11)
source_note(fig); fig.savefig(FIGURES / "03_pdp.png"); plt.show()'''),
])

# ------------------------------------------------------------------------------------------------ 04
write("04_xg_barca.ipynb", [
    md("""# 04 · Barça 2020/21 through the model

All xG values here are **out-of-sample** predictions from the final calibrated stack, because the whole season was held out."""),
    code(SETUP),
    code('''tst = pd.read_parquet(MODELS / "test_predictions.parquet")
matches = pd.read_parquet(PROCESSED / "matches.parquet").set_index("match_id")
tst["barca"] = tst.team == BARCA_NAME
per = (tst.groupby(["match_id", "barca"]).agg(xg=("p_final", "sum"), goals=("goal", "sum"), sb=("statsbomb_xg", "sum"))
         .unstack("barca"))
per.columns = [f"{a}_{'for' if b else 'against'}" for a, b in per.columns]
per = per.join(matches[["match_date", "home_team", "away_team", "home_score", "away_score"]]).sort_values("match_date")
per["opponent"] = np.where(per.home_team == BARCA_NAME, per.away_team, per.home_team)
per[["match_date", "opponent", "xg_for", "goals_for", "xg_against", "goals_against"]].round(2)'''),
    code('''fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(per))
roll = lambda s: s.rolling(5, min_periods=1).mean()
ax.plot(x, roll(per.xg_for), color=BARCA, label="xG for (5-match rolling)")
ax.plot(x, roll(per.xg_against), color=OPP, label="xG against (5-match rolling)")
ax.scatter(x, per.xg_for, color=BARCA, s=14, alpha=0.35); ax.scatter(x, per.xg_against, color=OPP, s=14, alpha=0.35)
ax.set_xticks(x[::3], per.opponent.iloc[::3], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Non-penalty xG"); ax.set_title("Barça 2020/21: chance creation and concession, match by match")
ax.legend(fontsize=8, loc="upper left"); source_note(fig, y=-0.12); fig.savefig(FIGURES / "04_season_xg.png"); plt.show()
print(per[["xg_for", "goals_for", "xg_against", "goals_against"]].sum().round(1))'''),
    md("## Players: volume and quality of chances"),
    code('''b = tst[tst.barca]
pl = b.groupby("player").agg(shots=("shot_id", "size"), goals=("goal", "sum"), xg=("p_final", "sum"),
                             sb_xg=("statsbomb_xg", "sum"), xg_per_shot=("p_final", "mean"),
                             mean_unblocked=("unblocked_frac", "mean")).sort_values("xg", ascending=False)
pl["goals_minus_xg"] = pl.goals - pl.xg
pl.head(12).round(2)'''),
    code('''messi = b[b.player.str.contains("Messi")]
pitch, ax = half_pitch(figsize=(7, 5.6))
miss = messi[messi.goal == 0]; gl = messi[messi.goal == 1]
pitch.scatter(miss.x, miss.y, s=miss.p_final * 900 + 15, ax=ax, color="white", edgecolors=BARCA, linewidth=1.2, alpha=0.9, label="No goal")
pitch.scatter(gl.x, gl.y, s=gl.p_final * 900 + 15, ax=ax, color=BARCA, edgecolors="white", linewidth=1.2, label="Goal")
ax.legend(loc="lower left", fontsize=8)
ax.set_title(f"Messi 2020/21 La Liga: {len(messi)} np shots, {messi.goal.sum()} goals, {messi.p_final.sum():.1f} xG (marker size = xG)", fontsize=10)
source_note(ax.figure); ax.figure.savefig(FIGURES / "04_messi_shotmap.png"); plt.show()'''),
    md("## Inside the GNN: attention on a Barça goal"),
    code('''import torch
from torch_geometric.loader import DataLoader
from barca_analytics.xg.gnn import ShotGNN
from barca_analytics.xg.graphs import build_graphs
ck = torch.load(MODELS / "gnn.pt", weights_only=False)
model = ShotGNN(ck["ctx_dim"]); model.load_state_dict(ck["states"][0]); model.eval()
ff = pd.read_parquet(PROCESSED / "freeze_frames.parquet")
cand = b[(b.goal == 1) & (b.player.str.contains("Messi"))].sort_values("p_final")
ex = cand.iloc[len(cand) // 2] if len(cand) else b[b.goal == 1].iloc[0]
g = build_graphs(ex.to_frame().T.assign(goal=1).infer_objects(), ff)[0]
batch = next(iter(DataLoader([g], batch_size=1)))
with torch.no_grad():
    logit, (ei, att) = model(batch, return_attention=True)
att = att.mean(1).numpy(); src, dst = ei.numpy()
into_shooter = pd.Series(att[dst == 0], index=src[dst == 0])
fr = ff[ff.shot_id == ex.shot_id].reset_index(drop=True)
pitch, ax = half_pitch(figsize=(7, 5.6))
for node, w in into_shooter.items():
    if 1 <= node <= len(fr):
        p = fr.iloc[node - 1]
        ax.plot([p.y, ex.y], [p.x, ex.x], color=INK_2, lw=0.5 + 6 * w / into_shooter.max(), alpha=0.6, zorder=2)
opp, mates = fr[~fr.teammate], fr[fr.teammate]
pitch.scatter(opp.x, opp.y, ax=ax, s=110, color=OPP, edgecolors="white", zorder=3, label="Defenders")
pitch.scatter(mates.x, mates.y, ax=ax, s=110, color=BARCA, alpha=0.45, edgecolors="white", zorder=3, label="Teammates")
pitch.scatter([ex.x], [ex.y], ax=ax, s=240, marker="*", color=BARCA, edgecolors="white", zorder=4, label="Shooter")
ax.legend(loc="lower left", fontsize=8)
ax.set_title(f"Last-layer attention into the shooter node (line width). Stack xG {ex.p_final:.2f}, StatsBomb {ex.statsbomb_xg:.2f}", fontsize=10)
source_note(ax.figure); ax.figure.savefig(FIGURES / "04_gnn_attention.png"); plt.show()'''),
])

# ------------------------------------------------------------------------------------------------ 05
write("05_finishing_psxg.ipynb", [
    md("""# 05 · Finishing skill (Bayesian) and goalkeeping (post-shot xG)

**Finishing model**
- `goal ~ Bernoulli(sigmoid(logit(xG) + θ_player))`, with `θ ~ N(0, σ)`, partially pooled. Fitted in PyMC with the nutpie NUTS sampler.
- θ is a player's log-odds finishing effect over chance quality. Shrinkage protects low-volume shooters from noise.

**Caveat (Davis & Robberechts 2024)**
- The xG model's training data contains the same players' other shots.
- Elite finishers therefore pull xG upwards, so θ is an **attenuated, conservative** estimate.
- For 2020/21 the xG is fully out-of-sample (the season was held out). For earlier seasons it is out-of-fold (match-level)."""),
    code(SETUP),
    code('''f21 = pd.read_csv(MODELS / "finishing_2020_21.csv"); print(json.load(open(MODELS / "finishing_diag.json")))
f21.round(3)'''),
    code('''def forest(df, title, fname, label_col="player"):
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(d) + 1.2))
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.hlines(range(len(d)), d.theta_lo90, d.theta_hi90, color="#84b9f3", lw=3)
    ax.scatter(d.theta_mean, range(len(d)), color=BARCA, zorder=3, s=40)
    ax.set_yticks(range(len(d)), [f"{short_name(p)}  ({s} shots)" for p, s in zip(d[label_col], d.shots)], fontsize=8)
    ax.set_xlabel("Finishing effect θ (log-odds over xG), posterior mean and 90% HDI"); ax.set_title(title, fontsize=11)
    ax.grid(axis="y", visible=False); source_note(fig); fig.savefig(FIGURES / fname); plt.show()
forest(f21, "Barça 2020/21 finishing skill (partial pooling)", "05_finishing_2020_21.png")'''),
    md("## Messi's La Liga career arc, 2004/05 to 2020/21"),
    code('''mc = pd.read_csv(MODELS / "finishing_messi_career.csv")
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(mc))
ax.axhline(0, color="#c2c2c2", lw=1)
ax.fill_between(x, mc.theta_lo90, mc.theta_hi90, color=BARCA, alpha=0.15, lw=0, label="90% HDI")
ax.plot(x, mc.theta_mean, color=BARCA, marker="o", label="Posterior mean θ")
ax.set_xticks(x, mc.season, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Finishing effect θ (log-odds)"); ax.set_title("Messi: finishing over expected, season by season (non-penalty, La Liga)")
ax.legend(fontsize=8, loc="upper left"); source_note(fig, y=-0.12); fig.savefig(FIGURES / "05_messi_career.png"); plt.show()
mc[["season", "shots", "goals", "xg", "theta_mean", "theta_lo90", "theta_hi90", "p_theta_pos", "goals_added_mean"]].round(2)'''),
    md("""## Post-shot xG and goals prevented
The post-shot model is trained on on-target shots from the training pool. Its features are:
- **Placement**: lateral offset, height, distance to the nearest corner.
- **The keeper's lateral gap** to the placement.
- Shot geometry and pre-shot xG.

Goals prevented = PSxG faced − goals conceded."""),
    code('''print(json.dumps(json.load(open(MODELS / "psxg_scores.json")), indent=1)[:1200])
pd.read_csv(MODELS / "psxg_goalkeepers.csv").round(2)'''),
])

# ------------------------------------------------------------------------------------------------ 06
write("06_tracking_sync.ipynb", [
    md("""# 06 · Tracking data and event-tracking synchronisation

Broadcast tracking (SkillCorner, 10 fps) only contains the players visible on TV. We synchronise it with StatsBomb events in two stages, after ETSY (Van Roy, Cascioli & Davis 2023):
1. **Orientation and clock.** For each ball event, find the best-matching ball position within ±15 s. We found that the broadcast clock **jumps by about 5 s** at replays and cuts, so a constant offset fails. The local offset is instead a rolling median of the per-event best offsets.
2. **Per-event refinement.** Within ±1.5 s, choose the frame minimising *d(ball, event location) + d(actor, ball)*."""),
    code(SETUP),
    code('''sync = pd.read_parquet(PROCESSED / "pressing_sync.parquet"); sync'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (mid, lab) in zip(axes, [(2841, "Barcelona 0-0 Real Madrid"), (3442, "Real Madrid 2-0 Barcelona")]):
    ev = pd.read_parquet(PROCESSED / f"synced_events_{mid}.parquet")
    for p, c in [(1, BARCA), (2, OPP)]:
        e = ev[ev.period == p]
        ax.plot(e.t / 60, e.clock_offset, color=c, label=f"Half {p}")
    ax.set_xlabel("Match clock within half (min)"); ax.set_ylabel("Tracking − event clock (s)"); ax.set_title(lab, fontsize=11)
    ax.legend(fontsize=8)
fig.suptitle("The broadcast clock drifts in steps: a single offset per half would mis-align most events", x=0.01, ha="left", fontsize=11)
source_note(fig, "Data: StatsBomb open data (Hudl), SkillCorner open data"); fig.savefig(FIGURES / "06_clock_offset.png"); plt.show()'''),
    code('''ev = pd.concat([pd.read_parquet(PROCESSED / f"synced_events_{m}.parquet").assign(match=m) for m in (2841, 3442)])
ball_ev = ev[ev.type.isin(["Pass", "Shot", "Carry", "Ball Receipt*"])]
print(ball_ev.groupby("match").sync_ball_dist.describe(percentiles=[.25, .5, .75, .9]).round(2))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(ball_ev.sync_ball_dist.clip(upper=10), bins=40, color=BARCA)
ax.set_xlabel("Distance from event location to tracked ball after sync (m, clipped at 10)"); ax.set_ylabel("Events")
ax.set_title("Synchronisation residuals, ball events"); source_note(fig, "Data: StatsBomb open data (Hudl), SkillCorner open data")
fig.savefig(FIGURES / "06_sync_residuals.png"); plt.show()'''),
    code('''from barca_analytics.pressing.pipeline import prepare_match
from barca_analytics.config import load_config
m = prepare_match(load_config("sources")["skillcorner"]["matches"][0])
e = m["events"]; shot = e[(e.type == "Shot")].dropna(subset=["frame"]).iloc[0]
trk = m["trk"]; fr = trk[trk.frame == int(shot.frame)]
pitch, ax = full_pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68, figsize=(10, 6.5))
for team, c in [("FC Barcelona", BARCA), ("Real Madrid", OPP)]:
    t = fr[(fr.kind == "player") & (fr.team == team)]
    pitch.scatter(t.x, t.y, ax=ax, s=120, color=c, edgecolors="white", zorder=3, label=team)
    pitch.arrows(t.x, t.y, t.x + t.vx.fillna(0), t.y + t.vy.fillna(0), ax=ax, color=c, width=1.2, headwidth=4, zorder=2)
b = fr[fr.kind == "ball"]; pitch.scatter(b.x, b.y, ax=ax, s=50, color=INK, zorder=4, label="Ball (tracked)")
pitch.scatter([shot.x_trk], [shot.y_trk], ax=ax, s=160, marker="x", color=INK, zorder=5, label="StatsBomb shot location")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8, ncol=4)
ax.set_title(f"Synced frame for {shot.player}'s shot ({int(shot.minute)}'): arrows = 1 s of velocity", fontsize=10)
source_note(ax.figure, "Data: StatsBomb open data (Hudl), SkillCorner open data"); ax.figure.savefig(FIGURES / "06_synced_frame.png"); plt.show()'''),
])

# ------------------------------------------------------------------------------------------------ 07
write("07_pressing_clasicos.ipynb", [
    md("""# 07 · Pressing in the 2019/20 Clásicos (tracking)

We compare three pressure models on the ball carrier, computed per frame and per visible defender:
- **Distance:** a defender within R m, the spirit of StatsBomb's own definition.
- **Andrienko et al. 2017:** a directional pressure oval, longest towards the goal the carrier attacks.
- **Bekkers 2025, pressing intensity:** the probability of reaching the carrier within T s, from a time-to-intercept model with velocity, reaction time and maximum speed.

Each model's parameters are **calibrated against StatsBomb's human-annotated Pressure events** in the same two matches, by maximising F1."""),
    code(SETUP),
    code('''cal = pd.read_csv(MODELS / "pressing_calibration.csv")
cal.groupby("model").head(3).round(3)'''),
    code('''val = pd.read_parquet(PROCESSED / "pressing_validation.parquet")
val[["match", "model", "n_detected", "n_statsbomb", "n_detectable", "precision", "recall", "recall_detectable", "f1"]].round(3)'''),
    md("""**Reading the validation**
- Recall against StatsBomb pressures that are *detectable* is high: the carrier is visible within ±1 s for about 93% of them.
- Precision is around 0.5. Tracking flags every defender proximity spell, while StatsBomb's annotators tag a pressure only when the defender is clearly engaging.
- The best F1 comes from a **3 m distance** rule. That suggests StatsBomb's pressure label, in practice, means "within about 3 m and engaging", tighter than the 5-yard rule of thumb."""),
    code('''tm = pd.read_parquet(PROCESSED / "pressing_team_metrics.parquet")
cols = ["match", "team", "coach", "oop_min", "pressures_per_oop_min", "onset_dist_mean", "closing_speed_mean",
        "simultaneous_pressers", "pressing_height_mean", "intensity_mean", "regain5_rate", "counterpress_rate_5s", "time_to_pressure_median"]
tm[tm.model == "distance"][cols].round(2)'''),
    code('''metrics = [("pressures_per_oop_min", "Pressures per out-of-possession min"), ("intensity_mean", "Mean pressing intensity (Bekkers)"),
           ("counterpress_rate_5s", "Counterpress within 5 s of losing the ball"), ("regain5_rate", "Regain within 5 s of a pressure")]
d = tm[tm.model == "distance"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (col, lab) in zip(axes, metrics):
    for k, (mt, g) in enumerate(d.groupby("match", sort=False)):
        for j, team in enumerate(["FC Barcelona", "Real Madrid"]):
            v = g.loc[g.team == team, col].values[0]
            ax.bar(k + (j - 0.5) * 0.36, v, width=0.34, color=BARCA if team == "FC Barcelona" else OPP,
                   label=team if k == 0 else None)
    ax.set_xticks([0, 1], ["Dec 2019\\n(Valverde)", "Mar 2020\\n(Setién)"], fontsize=8); ax.set_title(lab, fontsize=9.5)
    ax.grid(axis="x", visible=False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 1.04))
fig.suptitle("Clásico pressing from broadcast tracking (distance model, R = 3 m)", x=0.01, y=1.02, ha="left", fontsize=11)
source_note(fig, "Data: SkillCorner open data, StatsBomb open data (Hudl)"); fig.savefig(FIGURES / "07_clasico_team_pressing.png"); plt.show()'''),
    code('''pm = pd.read_parquet(PROCESSED / "pressing_player_metrics.parquet")
bp = pm[(pm.team == "FC Barcelona") & (pm.visible_oop_min >= 5)].copy()
agg = bp.groupby("name").agg(pressures=("pressures", "sum"), visible_min=("visible_oop_min", "sum"),
                             onset_dist=("onset_dist", "mean"), closing_speed=("closing_speed", "mean"), regain5=("regain5", "mean"))
agg["per_visible_min"] = agg.pressures / agg.visible_min
agg.sort_values("per_visible_min", ascending=False).round(2)'''),
    code('''ep = pd.read_parquet(PROCESSED / "pressing_episodes.parquet")
e = ep[(ep.model == "distance")].copy()
# carrier_x_att: carrier position in its own attacking frame (m, centre = 0). Convert to the presser's view:
# distance from the presser's own goal line (0 = own goal, 105 = opponent goal)
e["from_own_goal"] = 52.5 - e.carrier_x_att
e["zone"] = pd.cut(e.from_own_goal, [-1, 35, 70, 106], labels=["Own third", "Middle third", "Attacking third"])
z = e.groupby(["team", "zone"], observed=True).size().unstack("zone")
z = z.div(z.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(8, 3.4))
for j, team in enumerate(["FC Barcelona", "Real Madrid"]):
    ax.bar(np.arange(3) + (j - 0.5) * 0.36, z.loc[team].values, width=0.34, color=BARCA if j == 0 else OPP, label=team)
ax.set_xticks(range(3), z.columns); ax.set_ylabel("Share of the team's pressures"); ax.grid(axis="x", visible=False)
ax.set_title("Where pressures start, both Clásicos (presser's view)"); ax.legend(fontsize=8)
source_note(fig, "Data: SkillCorner open data"); fig.savefig(FIGURES / "07_pressure_zones.png"); plt.show()'''),
])

# ------------------------------------------------------------------------------------------------ 08
write("08_pressing_season.ipynb", [
    md("""# 08 · Pressing across the 2020/21 season (events + 360)

There is no open tracking data for 2020/21, so season-wide pressing combines two sources:
- **StatsBomb Pressure events**, with possession time taken from event timestamps.
- **360 frames**: the distance from the opponent's ball carrier to the nearest Barça player, at about 36k opponent on-ball events.

A **pressure-success model** learned across the men's 360 pool estimates how likely each pressure is to win the ball back within 5 s."""),
    code(SETUP),
    code('''mp = pd.read_parquet(PROCESSED / "season_pressing_matches.parquet")
mp.groupby("barca")[["pressures_per_opp_poss_min", "ppda", "counterpress_rate", "press_height", "regain5_after_pressure", "high_press_share"]].mean().rename(index={True: "Barcelona", False: "Opponents"}).round(3)'''),
    code('''b = mp[mp.barca].sort_values("match_date").reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
x = np.arange(len(b))
axes[0].plot(x, b.ppda.rolling(5, min_periods=1).mean(), color=BARCA, label="Barça (5-match rolling)")
axes[0].plot(x, mp[~mp.barca].sort_values("match_date").ppda.rolling(5, min_periods=1).mean().values, color=OPP, label="Opponents")
axes[0].set_ylabel("PPDA (lower = more aggressive)"); axes[0].set_title("Passes allowed per defensive action", fontsize=11)
axes[1].plot(x, b.regain5_after_pressure.rolling(5, min_periods=1).mean(), color=BARCA, label="Barça")
axes[1].plot(x, mp[~mp.barca].sort_values("match_date").regain5_after_pressure.rolling(5, min_periods=1).mean().values, color=OPP, label="Opponents")
axes[1].set_ylabel("Share of pressures"); axes[1].set_title("Ball regained within 5 s of a pressure", fontsize=11)
for ax in axes:
    ax.set_xticks(x[::4], b.opponent.iloc[::4], rotation=45, ha="right", fontsize=8); ax.legend(fontsize=8)
source_note(fig, y=-0.14); fig.savefig(FIGURES / "08_season_pressing.png"); plt.show()'''),
    code('''cd = pd.read_parquet(PROCESSED / "season_carrier_dist.parquet")
# 360/event coordinates are in the carrier's frame (opponent attacks towards x = 120 = Barça's goal)
cd["zone"] = pd.cut(cd.x, [0, 40, 80, 120], labels=["Opponent build-up third (Barça's high press)", "Middle third", "Barça's defensive third"])
z = cd.groupby("zone", observed=True).agg(events=("id", "size"), median_nearest_m=("nearest", "median"),
                                          share_within_3m=("nearest", lambda s: (s <= 3).mean()),
                                          mean_barca_within_5m=("n_within5", "mean"))
z.round(3)'''),
    code('''fig, ax = plt.subplots(figsize=(8, 3.8))
for k, (zone, g) in enumerate(cd.groupby("zone", observed=True)):
    w = np.full(len(g), 1 / len(g))  # share of all events in the zone (events beyond 15 m are not drawn)
    ax.hist(g.nearest, bins=np.arange(0, 15.5, 0.5), weights=w, histtype="step", lw=2, color=SERIES[k], label=zone)
ax.set_xlim(0, 15); ax.set_xlabel("Distance from opponent ball carrier to nearest Barça player (m, 360 frames)")
ax.set_ylabel("Share of on-ball events in zone")
ax.set_title("Space given to the opponent's ball carrier, by zone"); ax.legend(fontsize=8)
source_note(fig); fig.savefig(FIGURES / "08_carrier_distance.png"); plt.show()'''),
    code('''pl = pd.read_parquet(PROCESSED / "season_pressing_players.parquet")
pl["short"] = pl.player.map(short_name)
top = pl.head(14).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(top.short, top.pressures_p90, color=BARCA, height=0.6)
ax.set_xlabel("Pressures per 90 (event-minute proxy, ≥450 min)"); ax.set_title("Barça 2020/21: who presses most")
ax.grid(axis="y", visible=False); source_note(fig); fig.savefig(FIGURES / "08_player_pressing.png"); plt.show()'''),
    md("## Pressure-success model"),
    code('''rep = json.load(open(MODELS / "pressure_success.json")); print(json.dumps(rep, indent=1))
ps = pd.read_parquet(PROCESSED / "pressure_success_oof.parquet")
ps["barca"] = ps.team == BARCA_NAME
season_ids = set(pd.read_parquet(PROCESSED / "season_pressing_matches.parquet").match_id)
s = ps[ps.match_id.isin(season_ids)]
s.groupby("barca").agg(pressures=("id", "size"), regained=("label", "mean"), expected=("p_regain", "mean")).rename(index={True: "Barcelona", False: "Opponents"}).round(3)'''),
    md("""**Pressing over expectation.** Barça's actual regain rate compared with the model's expected rate for the same pressure situations (position, support, carrier options). The model was trained across the 360 pool with match-level out-of-fold predictions."""),
])
