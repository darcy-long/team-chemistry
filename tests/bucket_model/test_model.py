"""Tests for src/bucket_model: train/predict and the out-of-sample scoring."""

import numpy as np
import pandas as pd
import pytest

from bucket_model.experiments import best_changes
from bucket_model.model import load, predict, save, train, train_kind
from bucket_model.recipes import CHANGES, ORIGINAL, STARTS, Recipe
from bucket_model.validate import compare, cross_validate, reliability


def plays(rows):
    t = pd.DataFrame(rows, columns=["season", "outs_pre", "hittype", "throw_dist", "took_extra_base"])
    return t.assign(opportunity_type="k", gid=[f"g{i}" for i in range(len(t))], team="A")


def random_plays(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    dist = rng.uniform(100, 300, n)
    return plays({"season": rng.choice([2016, 2017, 2018], n), "outs_pre": rng.integers(0, 3, n),
                  "hittype": rng.choice(["G", "L"], n), "throw_dist": dist,
                  "took_extra_base": (rng.random(n) < (dist - 100) / 200).astype(int)})


def test_a_bucket_predicts_its_own_training_rate():
    data = plays([(1, 0, "G", 100, 1), (1, 0, "G", 100, 0), (1, 0, "G", 100, 1), (1, 1, "G", 100, 0)])
    model = train(data, {"k": Recipe(("outs_pre",), min_n=1)})
    assert predict(model, data).tolist() == pytest.approx([2 / 3, 2 / 3, 2 / 3, 0])


def test_small_and_unseen_buckets_borrow_from_the_broader_bucket_then_the_overall_rate():
    data = plays([(1, 0, "G", 100, 1)] * 3 + [(1, 0, "G", 300, 0)])          # broad bucket (0 outs, G): 3 of 4
    model = train(data, {"k": Recipe(("throw_dist",), {"throw_dist": (200,)}, min_n=2)})
    new = plays([(2, 0, "G", 300, 0),      # its bucket has one play: too small -> broad bucket
                 (2, 2, "L", 300, 0)])     # outs and hit type never seen -> overall rate
    assert predict(model, new).tolist() == pytest.approx([0.75, 0.75])
    assert predict(model, plays([(2, 0, "G", 100, 0)])).iloc[0] == 1.0


def test_equal_groups_are_cut_from_the_training_plays_only():
    data = plays([(1, 0, "G", d, 0) for d in (100, 110, 120, 130)])
    model = train_kind(data, Recipe(("throw_dist",), {"throw_dist": 2}, min_n=1))
    assert model.encoding["throw_dist"] == ("cuts", [115.0])


def test_cross_validation_never_uses_a_seasons_own_outcomes():
    data = random_plays()
    recipe = Recipe(("outs_pre", "throw_dist"), {"throw_dist": 3})
    first = cross_validate(data, recipe)
    flipped = data.copy()
    season = flipped["season"] == 2017
    flipped.loc[season, "took_extra_base"] = 1 - flipped.loc[season, "took_extra_base"]
    assert np.allclose(first[season], cross_validate(flipped, recipe)[season])


def test_a_saved_model_predicts_the_same(tmp_path):
    data = random_plays()
    model = train(data, {"k": Recipe(("hittype", "throw_dist"), {"throw_dist": 4})})
    save(model, tmp_path / "m.json")
    assert np.allclose(predict(model, data), predict(load(tmp_path / "m.json"), data))


def test_predict_needs_no_outcomes_and_refuses_unknown_play_types():
    data = random_plays()
    model = train(data, {"k": Recipe(("outs_pre",))})
    assert predict(model, data.drop(columns="took_extra_base")).notna().all()
    with pytest.raises(ValueError):
        predict(model, data.assign(opportunity_type="other"))


def test_compare_finds_a_real_improvement():
    data = random_plays()
    good = (data["throw_dist"] - 100) / 200
    result = compare(data, good, pd.Series(0.5, index=data.index))
    assert result["high"] < 0 and result["seasons_better"] == 3


def test_reliability_pairs_a_unit_with_its_next_season():
    data = plays([(season, 0, "G", 100, went) for season in (2016, 2017) for went in (1, 0)])
    data["team"] = ["A", "A", "B", "B"]
    assert reliability(data, 0.5, "team", 1)[1] == 0                  # no team appears in two seasons


def test_every_change_changes_at_least_one_play_types_recipe():
    for name, change in CHANGES.items():
        assert any(change(start) != start for start in STARTS.values()) or change(ORIGINAL) != ORIGINAL, name


def test_best_changes_are_the_lowest_that_can_be_used_together():
    changes = {"throw in 7": -0.03, "throw in 3": -0.02, "min 10 per bucket": -0.01, "add hard hit": 0.01}
    assert best_changes(ORIGINAL, changes) == ["throw in 7", "min 10 per bucket"]


def test_shrinking_pulls_a_small_bucket_toward_the_broader_one():
    data = plays([(1, 0, "G", 100, 1)] + [(1, 0, "G", 300, 0)] * 3)          # broad bucket (0 outs, G): 1 of 4
    model = train(data, {"k": Recipe(("throw_dist",), {"throw_dist": (200,)}, min_n=1, shrink=3.0)})
    one_play = predict(model, plays([(2, 0, "G", 100, 0)])).iloc[0]            # its own rate is 1.0, from one play
    assert one_play == pytest.approx((1 + 3 * 0.25) / (1 + 3))
    assert predict(model, plays([(2, 0, "G", 300, 0)])).iloc[0] == pytest.approx(0.75 * 0 + (0 + 3 * 0.25) / (3 + 3))   # 3 plays, none went


def test_tuning_options_change_one_setting_and_none_means_left_out():
    from bucket_model.experiments import tuned
    r = ORIGINAL.add("sc_launch_speed", (95,)).add("hang_time", 2)
    assert "sc_launch_speed" not in tuned(r, "exit velocity", None).columns
    assert tuned(r, "exit velocity", (90, 100)).cuts["sc_launch_speed"] == (90, 100)
    assert "hang_time_air" in tuned(r, "hang time", ("hang_time_air", 3)).columns
    assert "hang_time" not in tuned(r, "hang time", ("hang_time_air", 3)).columns
    assert tuned(r, "throw", 7).cuts["throw_dist"] == 7


def test_the_wide_zone_has_three_areas_from_the_full_zone():
    from bucket_model.data import add_derived
    zones = ["IF", "LF close", "LF far", "LC close", "LC far", "CF close", "CF far", "RC close", "RC far", "RF close", "RF far"]
    sample = pd.DataFrame({
        "zone": zones, "hittype": "F", "outs_pre": 0,
        "sc_launch_speed": 95.0, "sc_launch_angle": 25.0,
        "took_extra_base": 0, "thrown_out": 0,
    })
    wide = add_derived(sample).groupby("zone_wide")["zone"].unique()
    assert set(wide.index) == {"infield", "corner", "gap or center"}
    assert all(z.startswith(("LF", "RF")) for z in wide["corner"]) and set(wide["infield"]) == {"IF"}


def test_a_ladder_shrinks_each_level_toward_the_one_above_it(tmp_path):
    # 4 plays: (throw 100, outs 0) went 1 of 2; (100, 1) went 0 of 1; (300, 0) went 0 of 1. Overall rate 1/4.
    data = plays([(1, 0, "G", 100, 1), (1, 0, "G", 100, 0), (1, 1, "G", 100, 0), (1, 0, "G", 300, 0)]).assign(took_extra_base=[1, 0, 0, 0])
    recipe = Recipe(("outs_pre", "throw_dist"), {"throw_dist": (200,)}, min_n=1, shrink=2.0, drop_order=("outs_pre",))
    model = train(data, {"k": recipe})
    broad = (1 + 2 * 0.25) / (3 + 2)                    # throw <= 200: 3 plays, 1 went, pulled toward the overall 25%
    first = (1 + 2 * broad) / (2 + 2)                   # (throw <= 200, 0 outs): 2 plays, 1 went, pulled toward broad
    assert predict(model, plays([(2, 0, "G", 100, 0)])).iloc[0] == pytest.approx(first)
    never_seen = predict(model, plays([(2, 2, "G", 100, 0)])).iloc[0]       # outs 2 never seen: its level has no plays
    assert never_seen == pytest.approx(broad)
    save(model, tmp_path / "m.json")
    assert predict(load(tmp_path / "m.json"), plays([(2, 0, "G", 100, 0)])).iloc[0] == pytest.approx(first)


def test_a_chosen_fallback_bucket_replaces_outs_and_hit_type(tmp_path):
    data = plays([(1, 0, "G", 100, 1), (1, 0, "G", 100, 0), (1, 1, "L", 300, 0), (1, 1, "L", 300, 0)]).assign(took_extra_base=[1, 0, 0, 0])
    to_rate = Recipe(("outs_pre", "throw_dist"), {"throw_dist": (200,)}, min_n=1, shrink=2.0, fallback=())
    model = train(data, {"k": to_rate})
    one = predict(model, plays([(2, 0, "G", 100, 0)])).iloc[0]                 # bucket: 2 plays, 1 went; pulled toward the overall 25%
    assert one == pytest.approx((1 + 2 * 0.25) / (2 + 2))
    save(model, tmp_path / "m.json")
    assert predict(load(tmp_path / "m.json"), plays([(2, 0, "G", 100, 0)])).iloc[0] == pytest.approx(one)
    by_throw = Recipe(("outs_pre", "throw_dist"), {"throw_dist": (200,)}, min_n=1, shrink=2.0, fallback=("throw_dist",))
    assert predict(train(data, {"k": by_throw}), plays([(2, 1, "G", 100, 0)])).iloc[0] == pytest.approx(0.5)      # outs 1 was never seen at this throw length: its own bucket is empty, so the throw-length rate


def test_bucket_labels_name_categories_and_groups_and_mark_the_missing():
    from bucket_model.model import labels
    data = plays([(1, 0, "G", 100, 1), (1, 0, "L", 300, 0)])
    model = train_kind(data, Recipe(("hittype", "throw_dist"), {"throw_dist": (200,)}))
    new = plays([(2, 0, "G", 100, 0), (2, 0, "F", 300, 0), (2, 0, "L", float("nan"), 0)])
    got = labels(model, new)
    assert got["hittype"].tolist() == ["G", "NA", "L"]            # F was never seen in training
    assert got["throw_dist"].tolist() == ["0", "1", "NA"]


# ---- soft throw-distance edges --------------------------------------------------------------------------------------------------

def test_soft_edges_average_the_tables_with_shifted_cuts():
    data = plays([(1, 0, "G", d, int(d >= 200)) for d in range(100, 300, 5)])
    recipe = Recipe(("throw_dist",), {"throw_dist": (200,)}, min_n=1, soft=(-10.0, 10.0))
    model = train_kind(data, recipe)
    assert [part.encoding["throw_dist"][1] for part in model.parts] == [[190.0], [210.0]]      # the cuts moved by the shifts
    near = plays([(1, 0, "G", 200, 0), (1, 0, "G", 150, 0), (1, 0, "G", 250, 0)])
    own = [train_kind(data, Recipe(("throw_dist",), {"throw_dist": (c,)}, min_n=1)) for c in (190.0, 210.0)]
    from bucket_model.model import predict_kind
    expected = np.mean([predict_kind(m, near) for m in own], axis=0)
    assert predict_kind(model, near) == pytest.approx(expected)
    spread = np.abs(predict_kind(model.parts[0], near) - predict_kind(model.parts[1], near))
    assert spread[0] > spread[1] and spread[0] > spread[2]      # the tables disagree most right on the edge, so that is where they blend


def test_no_soft_edges_is_the_ordinary_model():
    data = random_plays()
    plain = Recipe(("hittype", "throw_dist"), {"throw_dist": 4}, min_n=1)
    soft = Recipe(("hittype", "throw_dist"), {"throw_dist": 4}, min_n=1, soft=(0.0,))
    assert predict(train(data, {"k": soft}), data).to_numpy() == pytest.approx(predict(train(data, {"k": plain}), data).to_numpy())


def test_a_saved_soft_model_predicts_the_same(tmp_path):
    data = random_plays()
    model = train(data, {"k": Recipe(("hittype", "throw_dist"), {"throw_dist": 4}, soft=(-5.0, 5.0))})
    save(model, tmp_path / "m.json")
    again = load(tmp_path / "m.json")
    assert again["k"].recipe.soft == (-5.0, 5.0) and len(again["k"].parts) == 2
    assert predict(again, data).to_numpy() == pytest.approx(predict(model, data).to_numpy())


def test_every_standard_recipe_uses_the_same_soft_edges():
    assert {r.soft for r in STARTS.values()} == {(-5.0, 5.0)}
