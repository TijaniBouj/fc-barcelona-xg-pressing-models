"""Freeze-frame -> graph conversion for the shot GNN.

Nodes: the shooter, every player in the StatsBomb shot freeze-frame, and the two goal posts.
Edges: fully connected (directed both ways), with relative-geometry edge features.

Reflection symmetry (TacticAI, Wang et al. 2024): mirroring the pitch across the goal's centre line (v -> -v) must
not change the scoring probability. Every v-like feature is stored in a known column so `reflect()` can mirror a
graph exactly; the model is trained with random reflections and predicts with *frame averaging* over the
two-element group {identity, reflection}, which makes it exactly invariant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from ..data.coords import sb_to_shot_metres
from .features import HALF_GOAL, in_triangle

SCALE = 20.0
# node feature layout
NODE_COLS = ["u", "v", "du", "dv", "d_goal", "d_shooter", "in_tri", "is_shooter", "is_team", "is_opp", "is_gk",
             "is_post"]
NODE_ODD = [NODE_COLS.index("v"), NODE_COLS.index("dv")]          # flip sign under reflection
EDGE_COLS = ["dist", "du", "dv", "same_team"]
EDGE_ODD = [EDGE_COLS.index("dv")]

CTX_CATS = {
    "body_part": ["Right Foot", "Left Foot", "Head", "Other"],
    "shot_type": ["Open Play", "Free Kick", "Corner", "Kick Off"],
    "technique": ["Normal", "Volley", "Half Volley", "Lob", "Backheel", "Overhead Kick", "Diving Header"],
    "assist_type": ["none", "ground_pass", "low_pass", "high_pass", "cross", "cutback", "through_ball",
                    "set_piece_corner", "set_piece_free_kick", "set_piece_throw_in"],
    "play_pattern": ["Regular Play", "From Counter", "From Corner", "From Free Kick", "From Throw In",
                     "From Goal Kick", "From Keeper", "From Kick Off"],
}
CTX_NUM = ["distance", "angle", "first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won",
           "redirect", "under_pressure", "rebound", "prev_by_shooter"]
CTX_NUM_SCALE = {"distance": SCALE}


def context_matrix(df: pd.DataFrame) -> np.ndarray:
    parts = []
    for c in CTX_NUM:
        parts.append(df[c].astype(float).fillna(0).values[:, None] / CTX_NUM_SCALE.get(c, 1.0))
    for c, levels in CTX_CATS.items():
        vals = df[c].astype(str).values
        parts.append(np.stack([(vals == l).astype(float) for l in levels], axis=1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def _graph(su, sv, ff: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if ff is not None and len(ff):
        pu, pv = sb_to_shot_metres(ff.x.values, ff.y.values)
        team = ff.teammate.values.astype(bool)
        gk = ff.keeper.values.astype(bool) & ~team
    else:
        pu = pv = np.zeros(0)
        team = gk = np.zeros(0, bool)
    u = np.concatenate([[su], pu, [0.0, 0.0]])
    v = np.concatenate([[sv], pv, [-HALF_GOAL, HALF_GOAL]])
    n = len(u)
    is_shooter = np.zeros(n); is_shooter[0] = 1
    is_post = np.zeros(n); is_post[-2:] = 1
    is_team = np.concatenate([[1.0], team.astype(float), [0, 0]])
    is_opp = np.concatenate([[0.0], (~team).astype(float), [0, 0]])
    is_gk = np.concatenate([[0.0], gk.astype(float), [0, 0]])
    tri = in_triangle(u, v, su, sv).astype(float); tri[0] = 0; tri[-2:] = 0
    x = np.stack([
        u / SCALE, v / SCALE, (u - su) / SCALE, (v - sv) / SCALE, np.hypot(u, v) / SCALE,
        np.hypot(u - su, v - sv) / SCALE, tri, is_shooter, is_team, is_opp, is_gk, is_post,
    ], axis=1).astype(np.float32)
    src, dst = np.where(~np.eye(n, dtype=bool))
    du, dv = u[dst] - u[src], v[dst] - v[src]
    side = is_team - is_opp  # +1 team, -1 opp, 0 post
    same = (side[src] * side[dst] > 0).astype(float)
    ea = np.stack([np.hypot(du, dv) / SCALE, du / SCALE, dv / SCALE, same], axis=1).astype(np.float32)
    return x, np.stack([src, dst]).astype(np.int64), ea


def build_graphs(df: pd.DataFrame, freeze_frames: pd.DataFrame) -> list[Data]:
    """One torch_geometric Data per shot (row order of df), with y = goal and ctx = context vector."""
    from ..data.coords import sb_to_shot_metres as _m

    su, sv = _m(df.x.values, df.y.values)
    groups = dict(tuple(freeze_frames[freeze_frames.shot_id.isin(set(df.shot_id))].groupby("shot_id", sort=False)))
    ctx = context_matrix(df)
    y = df.goal.values.astype(np.float32) if "goal" in df else np.zeros(len(df), np.float32)
    out = []
    for i, sid in enumerate(df.shot_id.values):
        x, ei, ea = _graph(su[i], sv[i], groups.get(sid))
        out.append(Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei), edge_attr=torch.from_numpy(ea),
                        y=torch.tensor([y[i]]), ctx=torch.from_numpy(ctx[i:i + 1]),
                        shooter=torch.tensor([0])))
    return out


def reflect_batch(batch):
    """Mirror a (batched) graph across the goal centre line. Context features are reflection-invariant."""
    b = batch.clone()
    b.x = b.x.clone()
    b.x[:, NODE_ODD] = -b.x[:, NODE_ODD]
    b.edge_attr = b.edge_attr.clone()
    b.edge_attr[:, EDGE_ODD] = -b.edge_attr[:, EDGE_ODD]
    return b
