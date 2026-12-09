import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from barca_analytics.pressing.pressure_models import (PressureParams, andrienko_pressure, intercept_probability,
                                                      time_to_intercept)
from barca_analytics.xg.calibration import BetaCalibrator
from barca_analytics.xg.evaluate import ece, scores
from barca_analytics.xg.gnn import ShotGNN
from barca_analytics.xg.graphs import build_graphs, reflect_batch


def _shots():
    base = dict(poss_start_x=50.0, poss_duration=10.0, technique="Normal", shot_type="Open Play",
                play_pattern="Regular Play", assist_type="none", prev_action="Pass", first_time=False,
                one_on_one=False, open_goal=False, follows_dribble=False, aerial_won=False, redirect=False,
                under_pressure=False, rebound=False, prev_by_shooter=False, goal=0)
    rows = [dict(base, shot_id="a", x=104.0, y=30.0, body_part="Right Foot"),
            dict(base, shot_id="b", x=110.0, y=45.0, body_part="Head")]
    df = pd.DataFrame(rows)
    df["distance"] = 10.0
    df["angle"] = 0.5
    ff = pd.DataFrame(dict(shot_id=["a", "a", "a", "b"], player_id=[1, 2, 3, 4],
                           position=["Goalkeeper", "Center Back", "Center Forward", "Goalkeeper"],
                           teammate=[False, False, True, False], keeper=[True, False, False, True],
                           x=[119.0, 110.0, 112.0, 118.5], y=[39.0, 33.0, 41.0, 41.0]))
    return df, ff


def test_gnn_frame_averaging_is_reflection_invariant():
    df, ff = _shots()
    graphs = build_graphs(df, ff)
    torch.manual_seed(0)
    model = ShotGNN(graphs[0].ctx.shape[1]).eval()
    batch = next(iter(DataLoader(graphs, batch_size=2)))
    with torch.no_grad():
        a = model.predict_logit_fa(batch)
        b = model.predict_logit_fa(reflect_batch(batch))
        raw_a, raw_b = model(batch), model(reflect_batch(batch))
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(raw_a, raw_b, atol=1e-5)  # the raw network is not invariant by itself


def test_reflection_is_involution():
    df, ff = _shots()
    batch = next(iter(DataLoader(build_graphs(df, ff), batch_size=2)))
    rr = reflect_batch(reflect_batch(batch))
    assert torch.equal(rr.x, batch.x) and torch.equal(rr.edge_attr, batch.edge_attr)


def test_beta_calibration_recovers_miscalibration():
    rng = np.random.default_rng(0)
    p_true = rng.beta(1, 8, 20000)
    y = rng.binomial(1, p_true)
    p_bad = np.clip(p_true * 1.8, 0, 0.99)                    # over-confident model
    cal = BetaCalibrator().fit(p_bad, y)
    assert ece(y, cal.predict(p_bad)) < ece(y, p_bad)
    s = scores(y, p_true)
    assert 0.9 < s["cal_slope"] < 1.1 and abs(s["cal_intercept"]) < 0.15


def test_pressure_models_monotone():
    P = PressureParams()
    # Andrienko: same distance, defender in front (cos=1) exerts more pressure than behind (cos=-1)
    assert andrienko_pressure(np.array([4.0]), np.array([1.0]), P)[0] > andrienko_pressure(np.array([4.0]),
                                                                                       np.array([-1.0]), P)[0]
    assert andrienko_pressure(np.array([20.0]), np.array([1.0]), P)[0] == 0
    # Bekkers: running towards the carrier increases the intercept probability
    still = intercept_probability(time_to_intercept(np.array([6.0]), np.array([0.0]), 0.0, 0.0, P), P)
    towards = intercept_probability(time_to_intercept(np.array([6.0]), np.array([0.0]), 5.0, 0.0, P), P)
    assert towards > still


def test_sync_recovers_synthetic_offset():
    """Ball moves on a known path; events are sampled with a clock shift; the per-event search must recover it."""
    from barca_analytics.pressing import sync as S

    t = np.arange(0, 600, 0.1)
    bx, by = 30 * np.sin(t / 20), 20 * np.cos(t / 13)
    ft = pd.DataFrame(dict(frame=np.arange(len(t)), period=1, t=t, ball_x=bx, ball_y=by))
    shift = 3.7
    idx = np.arange(100, len(t) - 100, 37)
    ev_t = t[idx] - shift
    # event coordinates in StatsBomb units for a team attacking +x (home), flip_y=True convention
    from barca_analytics.data.coords import centred_to_sb
    sx, sy = centred_to_sb(bx[idx], by[idx], 105, 68)
    ev = pd.DataFrame(dict(id=range(len(idx)), index=range(len(idx)), period=1, t=ev_t, type="Pass",
                           team="H", player=None, x=sx, y=sy))
    trk = pd.DataFrame(columns=["frame", "kind", "identified", "trackable_object", "x", "y"])
    players = pd.DataFrame(columns=["trackable_object", "last_name", "name"])
    out, info = S.synchronise(ev, ft, trk, players, {"H": "H", "A": "A"}, "H", {1: 1}, 105, 68)
    assert info["flip_y"] is True
    assert info["offsets"][1] == pytest.approx(shift, abs=0.11)
    assert out.sync_ball_dist.median() < 0.3
