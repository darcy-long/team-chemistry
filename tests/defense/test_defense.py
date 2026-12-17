"""Tests for the defensive experiments (percentage-version/experiments/defense/). They use tiny made-up tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DEFENSE = Path(__file__).resolve().parents[2] / "percentage-version" / "experiments" / "defense"
sys.path.insert(0, str(DEFENSE))

from fielders import MATCH, attach_outfielder, lookup_for_season, outfielder_of  # noqa: E402
from outfielder_scores import center_by_position, play_scores, repeatability, shrunk, summarize  # noqa: E402


def test_outfielder_of_picks_the_fielder_at_that_position():
    f = pd.DataFrame({"fielder_7": [10, 10, 10], "fielder_8": [20, 20, 20], "fielder_9": [30, 30, 30]})
    loc = pd.Series([7, 8, 9])
    assert outfielder_of(loc, f).tolist() == [10, 20, 30]


def test_outfielder_of_is_blank_for_infielders_and_missing():
    f = pd.DataFrame({"fielder_7": [10, 10, 10], "fielder_8": [20, 20, 20], "fielder_9": [30, 30, 30]})
    assert outfielder_of(pd.Series([6, 3, np.nan]), f).isna().all()


def _plays(rows):
    base = dict(gid="G1", inning=1, outs_pre=0, event="S8", sc_launch_speed=90.0, sc_launch_angle=10.0, game_pk=1, at_bat_number=1)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_lookup_and_attach():
    raw = pd.DataFrame({"game_pk": [1], "at_bat_number": [1], "type": ["X"], "hit_location": [8],
                        "fielder_7": [10], "fielder_8": [20], "fielder_9": [30]})
    lookup = lookup_for_season(raw, _plays([{}]))
    chances = _plays([{}])[MATCH]
    out = attach_outfielder(chances, [lookup])
    assert out["fielder_id"].tolist() == [20] and out["position"].tolist() == ["CF"]


def test_ambiguous_match_is_left_blank():
    lookup = pd.DataFrame([{**_plays([{}])[MATCH].iloc[0].to_dict(), "fielder_id": 20.0, "position": "CF"},
                           {**_plays([{}])[MATCH].iloc[0].to_dict(), "fielder_id": 30.0, "position": "RF"}])
    out = attach_outfielder(_plays([{}])[MATCH], [lookup])
    assert out["fielder_id"].isna().all()


def test_runner_held_is_a_point_for_the_fielder_and_going_is_not():
    d = pd.DataFrame({"expected": [0.6, 0.6], "took_extra_base": [0, 1], "thrown_out": [0, 0], "pct_out": [2.0, 2.0]})
    s = play_scores(d)
    assert s["runners_held"].tolist() == pytest.approx([0.6, -0.4])


def test_thrown_out_beats_the_expected_rate():
    d = pd.DataFrame({"expected": [0.5], "took_extra_base": [1], "thrown_out": [1], "pct_out": [10.0]})
    assert play_scores(d)["thrown_out_vs_expected"].iloc[0] == pytest.approx(0.9)


def test_shrinkage_pulls_small_samples_toward_zero():
    assert shrunk(0.10, 10, 40) == pytest.approx(0.02)
    assert shrunk(0.10, 4000, 40) == pytest.approx(0.10, rel=0.02)


def test_summarize_groups_and_scales():
    d = play_scores(pd.DataFrame({"fielder_id": [1, 1], "expected": [0.5, 0.5], "took_extra_base": [0, 0],
                                  "thrown_out": [0, 0], "pct_out": [0.0, 0.0]}))
    g = summarize(d, "fielder_id", k=0)
    assert g["chances"].iloc[0] == 2 and g["runners_held_per100"].iloc[0] == pytest.approx(50.0)
    assert g["runners_held_shrunk_per100"].iloc[0] == pytest.approx(50.0)


def test_repeatability_pairs_each_fielder_with_his_next_season():
    s = pd.DataFrame({"fielder_id": [1, 1, 2, 2, 3, 3], "season": [2021, 2022] * 3, "chances": [50] * 6,
                      "runners_held_per100": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]})
    r, n = repeatability(s, "runners_held_per100")
    assert n == 3 and r == pytest.approx(1.0)


def test_repeatability_ignores_small_samples():
    s = pd.DataFrame({"fielder_id": [1, 1], "season": [2021, 2022], "chances": [10, 10], "runners_held_per100": [1.0, 1.0]})
    assert repeatability(s, "runners_held_per100")[1] == 0


def test_center_by_position_compares_within_position_only():
    d = pd.DataFrame({"position": ["CF", "CF", "RF", "RF"], "runners_held": [0.2, 0.4, -0.3, -0.1],
                      "thrown_out_vs_expected": [0.0, 0.0, 0.0, 0.0]})
    assert center_by_position(d)["runners_held"].tolist() == pytest.approx([-0.1, 0.1, -0.1, 0.1])
