"""
The final stat: expected percentages and scores for every season, from the standard recipes in recipes.py.
"""

import numpy as np
import pandas as pd

from bucket_model import validate
from bucket_model.model import OUTCOME
from bucket_model.recipes import STARTS


def of_kind(plays, kind):
    return plays[plays["opportunity_type"] == kind]


SPEED_GROUPS = 3   # speed="adjust": runner sprint speed in this many equal groups (3 fit best; 5 made the buckets too thin)


# the three expected percentages written for every chance, each predicted from its own 0/1 column (as setup_data.py does)
RATES = {"pct_go": "took_extra_base", "pct_safe": "safe_extra_base", "pct_out": "thrown_out"}


def final_scores(plays, out_dir, speed="ignore"):
    """The stat for every season: each season's expected percentage comes from the OTHER seasons only (so no play helps
    set its own), using each play type's standard recipe. Writes three files to out_dir and returns the plays table. scores_by_play.csv has pct_go, pct_safe and pct_out for
    every chance, in both speed versions; the score itself uses the chance of going.

    speed="ignore" (the standard stat): runner speed is not in the buckets, so a fast runner is credited for going more.
    speed="adjust": sprint speed (SPEED_GROUPS equal groups) is added to every bucket, so a runner is compared with
    runners of his own speed. plays must then have a sprint_speed column (data.add_sprint_speed)."""
    if speed not in ("ignore", "adjust"):
        raise ValueError("speed must be 'ignore' or 'adjust'")
    rates = {name: pd.Series(np.nan, index=plays.index) for name in RATES}
    for kind in STARTS:
        own = of_kind(plays, kind)
        recipe = STARTS[kind].add("sprint_speed", SPEED_GROUPS) if speed == "adjust" else STARTS[kind]
        for name, outcome in RATES.items():
            rates[name][own.index] = validate.cross_validate(own, recipe, outcome)
    expected = rates["pct_go"]
    keep = ["season", "gid", "inning", "outs_pre", "opportunity_type", "runner_id", "team", "took_extra_base", "thrown_out"]
    table = plays[keep].assign(expected=expected.round(5), score=(plays[OUTCOME] - expected).round(5),
                                **{name: (100 * p).round(3) for name, p in rates.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "scores_by_play.csv", index=False)
    for unit, name in (("team", "team_seasons.csv"), ("runner_id", "runner_seasons.csv")):
        by = table.groupby([unit, "season"]).agg(chances=(OUTCOME, "size"), went=(OUTCOME, "sum"), expected=("expected", "sum"),
                                                 score=("score", "sum")).reset_index()
        by["score_per_chance"] = by["score"] / by["chances"]
        by[["expected", "score", "score_per_chance"]] = by[["expected", "score", "score_per_chance"]].round(4)
        by.sort_values([unit, "season"]).to_csv(out_dir / name, index=False)
    return table
