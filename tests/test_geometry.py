import numpy as np
import pandas as pd
import pytest

from barca_analytics.data.coords import centred_to_sb, sb_to_centred, sb_to_shot_metres
from barca_analytics.xg.features import (
    HALF_GOAL, build_features, in_triangle, lane_open_probability, opening_angle, unblocked_fraction,
)


def test_shot_metres_goal_centre():
    u, v = sb_to_shot_metres(120, 40)
    assert u == pytest.approx(0) and v == pytest.approx(0)
    u, v = sb_to_shot_metres(108, 40)  # penalty spot: 12 yd
    assert u == pytest.approx(10.97, abs=0.01)


def test_opening_angle_hand_computed():
    # central, 11 m: 2 * atan(3.66 / 11)
    assert opening_angle(11.0, 0.0) == pytest.approx(2 * np.arctan(HALF_GOAL / 11.0))
    # on the goal line between the posts: pi
    assert opening_angle(1e-9, 0.0) == pytest.approx(np.pi, abs=1e-6)
    # symmetric in v
    assert opening_angle(15.0, 5.0) == pytest.approx(opening_angle(15.0, -5.0))
    # wider from the side is smaller
    assert opening_angle(15.0, 10.0) < opening_angle(15.0, 0.0)


def test_in_triangle():
    assert in_triangle(np.array([5.0]), np.array([0.0]), 11.0, 0.0)[0]
    assert not in_triangle(np.array([5.0]), np.array([5.0]), 11.0, 0.0)[0]
    assert not in_triangle(np.array([12.0]), np.array([0.0]), 11.0, 0.0)[0]


def test_unblocked_fraction():
    assert unblocked_fraction(11.0, 0.0, [], [], []) == 1.0
    # defender on the line of the centre, close to the shooter, blocks a big chunk
    f_close = unblocked_fraction(11.0, 0.0, [9.0], [0.0], [0.4])
    f_far = unblocked_fraction(11.0, 0.0, [1.0], [0.0], [0.4])
    assert f_close < f_far < 1.0
    # defender behind the shooter does not block
    assert unblocked_fraction(11.0, 0.0, [15.0], [0.0], [0.4]) == 1.0
    # defender far wide does not block
    assert unblocked_fraction(11.0, 0.0, [5.0], [10.0], [0.4]) == 1.0
    # a wall of blockers covers everything
    assert unblocked_fraction(11.0, 0.0, [2.0] * 10, np.linspace(-3.6, 3.6, 10), [0.4] * 10) == pytest.approx(0.0, abs=1e-6)


def test_lane_open_probability_monotone():
    p_empty = lane_open_probability(16.0, 0.0, [], [], 25.0)
    p_far = lane_open_probability(16.0, 0.0, [8.0], [15.0], 25.0)
    p_block = lane_open_probability(16.0, 0.0, [12.0], [0.0], 25.0)
    assert p_empty == 1.0
    assert p_block < p_far <= 1.0


def test_centred_roundtrip():
    x, y = np.array([0.0, 60.0, 120.0, 33.3]), np.array([0.0, 40.0, 80.0, 12.1])
    cx, cy = sb_to_centred(x, y, 105, 68)
    bx, by = centred_to_sb(cx, cy, 105, 68)
    assert np.allclose(bx, x) and np.allclose(by, y)
    assert cx[1] == pytest.approx(0) and cy[1] == pytest.approx(0)


def test_build_features_empty_and_gk():
    shots = pd.DataFrame(
        dict(shot_id=["a", "b"], x=[108.0, 108.0], y=[40.0, 40.0], poss_start_x=[50.0, 50.0], poss_duration=[10.0, 10.0],
             body_part=["Right Foot", "Head"], technique=["Normal", "Normal"], shot_type=["Open Play"] * 2,
             play_pattern=["Regular Play"] * 2, assist_type=["none"] * 2, prev_action=["Pass"] * 2,
             first_time=[False] * 2, one_on_one=[False] * 2, open_goal=[False] * 2, follows_dribble=[False] * 2,
             aerial_won=[False] * 2, redirect=[False] * 2, under_pressure=[False] * 2, rebound=[False] * 2,
             prev_by_shooter=[False] * 2)
    )
    ff = pd.DataFrame(dict(shot_id=["b"], player_id=[1], position=["Goalkeeper"], teammate=[False], keeper=[True],
                           x=[119.0], y=[40.0]))
    f = build_features(shots, ff)
    assert f.loc[0, "gk_missing"] == 1 and f.loc[0, "n_players_frame"] == 0
    assert f.loc[1, "gk_missing"] == 0 and f.loc[1, "gk_in_triangle"] == 1
    assert f.loc[1, "gk_dist_line"] == pytest.approx(0.9144)
    assert f.loc[1, "unblocked_frac"] < 1.0
