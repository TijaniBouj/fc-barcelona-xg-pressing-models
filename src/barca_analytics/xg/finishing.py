"""Bayesian hierarchical finishing skill.

    goal_i ~ Bernoulli( sigmoid( logit(xG_i) + theta[player_i] ) )
    theta_p = sigma * z_p,  z_p ~ N(0, 1),  sigma ~ HalfNormal(0.3)

theta is a player's log-odds finishing effect on top of shot quality. Partial pooling shrinks low-volume shooters
towards zero, which avoids the noise of raw "goals minus xG". As Davis & Robberechts (2024) show, the xG model's
own training data contains these players' shots, so theta is a conservative (attenuated) estimate of skill;
we report it with this caveat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import logit


def fit_finishing(df: pd.DataFrame, xg_col: str = "xg", player_col: str = "player", goal_col: str = "goal",
                  min_shots: int = 15, draws: int = 1500, tune: int = 1500, chains: int = 4, seed: int = 0):
    import arviz as az
    import pymc as pm

    d = df[[player_col, xg_col, goal_col]].dropna().copy()
    counts = d[player_col].value_counts()
    d["pl"] = np.where(d[player_col].map(counts) >= min_shots, d[player_col], "Other (pooled)")
    players = sorted(d.pl.unique())
    idx = pd.Categorical(d.pl, categories=players).codes
    off = logit(d[xg_col].values)
    with pm.Model(coords={"player": players}) as model:
        sigma = pm.HalfNormal("sigma", 0.3)
        z = pm.Normal("z", 0, 1, dims="player")
        theta = pm.Deterministic("theta", sigma * z, dims="player")
        pm.Bernoulli("goal", logit_p=off + theta[idx], observed=d[goal_col].values)
        idata = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed, nuts_sampler="nutpie",
                          progressbar=False)
    th = idata.posterior["theta"].stack(s=("chain", "draw")).values  # (players, samples)
    hdi = az.hdi(idata, var_names=["theta"], hdi_prob=0.9)["theta"].values
    rows = []
    for k, p in enumerate(players):
        m = d.pl.values == p
        sims = (1 / (1 + np.exp(-(off[m][:, None] + th[k][None, :])))).sum(0)   # expected goals with skill
        rows.append(dict(player=p, shots=int(m.sum()), goals=int(d[goal_col].values[m].sum()),
                         xg=float(d[xg_col].values[m].sum()), theta_mean=float(th[k].mean()),
                         theta_lo90=float(hdi[k, 0]), theta_hi90=float(hdi[k, 1]),
                         p_theta_pos=float((th[k] > 0).mean()),
                         goals_added_mean=float((sims - d[xg_col].values[m].sum()).mean())))
    summ = pd.DataFrame(rows).sort_values("theta_mean", ascending=False).reset_index(drop=True)
    diag = dict(sigma_mean=float(idata.posterior["sigma"].mean()),
                rhat_max=float(az.rhat(idata, var_names=["theta"])["theta"].max()),
                ess_min=float(az.ess(idata, var_names=["theta"])["theta"].min()))
    return summ, diag, idata
