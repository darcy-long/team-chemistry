"""Shared baserunning opportunity helpers used by both Extra Base Attempts Above Expected and the Hustle Index."""

import pandas as pd

from data_processing.player_crosswalk import get_crosswalk
from data_processing.pull_sprint_speed import pull_all_seasons
from data_processing.team_codes import RETROSHEET_TO_STATCAST

MIN_OPPORTUNITIES = 50
BASE_BUCKETS = ["hittype", "outs_pre", "opportunity_type"]

# Retrosheet marks an out that an error cancelled with an E in the parentheses after it, e.g. 1X3(6E4) or
# 2XH(UR)(8E3)(NR): those runners are safe, so they don't count as thrown out. Several parentheticals can
# follow an out, so the whole chain is read. If one of them is a plain putout like (62), the out stands and
# the error happened somewhere else on the play: 1XH(62)(E8), BX3(E9)(95).
# Used right after the out token, as a negative lookahead.
NOT_NEGATED_BY_ERROR = r"(?!(?!(?:\([^)]*\))*\(\d+\))(?:\([^)]*\))*\([^)]*E)"

# name, hit column, column with the runner's ID before the play,
# column that holds the ID of a runner who scored from that base,
# pattern in the play text for "thrown out trying for the extra base",
# (optional) column holding who ended up on 3rd
OPPORTUNITIES = [
    ("1st_on_single", "single", "br1_pre", "run1", r"1X[3H]", "br3_post"),
    ("2nd_on_single", "single", "br2_pre", "run2", r"2XH", None),
    ("1st_on_double", "double", "br1_pre", "run1", r"1XH", None),
]


def regex_in(events, pattern):
    """Which events contain the pattern. Uses Python's re (the pyarrow string engine pandas can use cannot
    read the lookaheads these patterns need), and a missing event is False."""
    return events.astype(object).str.contains(pattern, na=False, regex=True).astype(bool)


def find_runner_opportunities(plays):
    """One row per runner baserunning chance (1st on single, 2nd on single, 1st on double),
    with took_extra_base = 1 or 0 and thrown_out = 1 or 0."""
    frames = []
    for name, hit_col, runner_col, scored_col, out_pattern, third_col in OPPORTUNITIES:
        opp = plays[(plays[hit_col] == 1) & plays[runner_col].notna()].copy()
        opp["opportunity_type"] = name
        opp["runner_id"] = opp[runner_col]

        went = (opp[runner_col] == opp[scored_col]) | regex_in(opp["event"], out_pattern)
        if third_col:
            went |= opp[runner_col] == opp[third_col]
        opp["took_extra_base"] = went.astype(int)
        opp["thrown_out"] = regex_in(opp["event"], out_pattern + NOT_NEGATED_BY_ERROR).astype(int)
        frames.append(opp)

    opps = pd.concat(frames, ignore_index=True)
    opps["team"] = opps["batteam"].map(RETROSHEET_TO_STATCAST).fillna(opps["batteam"])

    # How deep the ball was fielded (S, M, MD, D, XD), parsed from Retrosheet's loc.
    # Ground balls have no outfield depth, so they get "Infield".
    opps["depth"] = opps["loc"].str.extract(r"(XD|D|MD|M|S)", expand=False).fillna("Infield")
    # Balls hit to the gaps (78 = left-center, 89 = right-center) give runners more time
    opps["is_gap"] = opps["loc"].str.contains(r"^(?:78|89)", na=False, regex=True)
    opps["hittype"] = opps["hittype"].fillna("Unknown")
    return opps


def add_sprint_speed_decile(opps):
    """Attach each runner's sprint speed decile (0 = slowest tenth, within season).
    Retrosheet ID -> MLBAM ID (crosswalk) -> that season's sprint speed.
    Runners we can't match are dropped, since we can't tell how fast they are."""
    xwalk = get_crosswalk()
    speed = pull_all_seasons(sorted(opps["season"].unique()))

    opps = opps.merge(xwalk, left_on="runner_id", right_on="key_retro", how="left")
    print(f"Crosswalk matched {opps['key_mlbam'].notna().mean():.1%} of opportunities")

    opps = opps.merge(
        speed[["season", "player_id", "sprint_speed"]],
        left_on=["season", "key_mlbam"],
        right_on=["season", "player_id"],
        how="left",
    )
    print(f"Sprint speed matched {opps['sprint_speed'].notna().mean():.1%} of opportunities")

    opps["sprint_speed_decile"] = opps.groupby("season")["sprint_speed"].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates="drop")
    )
    return opps.dropna(subset=["sprint_speed_decile"])
