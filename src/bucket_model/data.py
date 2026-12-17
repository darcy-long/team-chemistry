"""
Conditioning: one table with a row per chance and every variable a recipe may use.

Starts from percentage-version/setup_data.py's saved chances (which already applies the src filters: six play types,
undecided plays dropped) and adds, in add_derived: hang time (hang_time, and hang_time_air for balls in the air only),
outs_group (2 outs, or 0-1 outs together), zone_wide (infield, corner or gap-or-center) and safe_extra_base. Pass
with_fielder_group=True to load_plays() to also attach who fielded the ball (needs data/raw/statcast_YYYY.parquet).
"""

import numpy as np
import pandas as pd

from data_processing.paths import PLAYS_STATCAST_DIR, PROCESSED_DIR, RAW_DIR
from data_processing.build_opportunities import add_hang_time

CHANCES = PROCESSED_DIR / "percentage_version" / "opportunities_bucketed.csv"          # blowouts left out (the standard)
CHANCES_WITH_BLOWOUTS = PROCESSED_DIR / "percentage_version" / "with_blowouts" / "opportunities_bucketed.csv"
INFIELD = (1, 2, 3, 4, 5, 6)          # Statcast hit_location: pitcher, catcher, 1B, 2B, 3B, shortstop
MATCH = ["gid", "inning", "outs_pre", "event", "sc_launch_speed", "sc_launch_angle"]


def add_derived(plays):
    """The columns recipes use that are worked out from the saved chances: hang time (all balls, and balls in the air only),
    outs as 2 vs 0-1, the wide zone (infield / corner / gap or center), and the safe-advance outcome."""
    plays = add_hang_time(plays).drop(columns="hang_bin")
    plays["hang_time_air"] = plays["hang_time"].where(plays["hittype"].isin(["L", "F", "P"]))      # balls in the air only
    plays["outs_group"] = np.where(plays["outs_pre"] >= 2, "2 outs", "0-1 outs")                    # 0 and 1 outs merged
    sector = plays["zone"].str[:2]          # the zone's field sector: LF, LC, CF, RC, RF (or IF)
    plays["zone_wide"] = np.where(plays["zone"] == "IF", "infield", np.where(sector.isin(["LF", "RF"]), "corner", "gap or center"))
    plays["safe_extra_base"] = plays["took_extra_base"] - plays["thrown_out"]
    return plays


def load_plays(with_fielder_group=False, include_blowouts=False):
    """include_blowouts=True reads the chances built with `setup_data.py --include-blowouts` (games decided by 7+ runs too)."""
    path = CHANCES_WITH_BLOWOUTS if include_blowouts else CHANCES
    if not path.exists():
        flag = " --include-blowouts" if include_blowouts else ""
        raise SystemExit(f"Missing {path}\nRun first: .venv/bin/python percentage-version/setup_data.py{flag}")
    plays = add_derived(pd.read_csv(path))
    return add_fielder_group(plays) if with_fielder_group else plays


def add_sprint_speed(plays):
    """Adds sprint_speed (ft/s, the runner's that season). Runners with no sprint speed (about 1%) are dropped, because
    we can't tell how fast they are. Used only by the speed-adjusted version of the stat."""
    from data_processing.baserunning_utils import add_sprint_speed_decile
    return add_sprint_speed_decile(plays).reset_index(drop=True)


def add_fielder_group(plays):
    """fielder_group = infielder / outfielder / NA, from the Statcast ball in play. The saved chances have no at-bat
    number, so they are matched on MATCH; a match that points at two different answers is left NA."""
    found = []
    for season in sorted(plays["season"].unique()):
        pitches = pd.read_parquet(RAW_DIR / f"statcast_{season}.parquet",
                                  columns=["game_pk", "at_bat_number", "type", "hit_location"])
        in_play = pitches[pitches["type"] == "X"].drop(columns="type")
        joined = pd.read_parquet(PLAYS_STATCAST_DIR / f"{season}.parquet", columns=[*MATCH, "game_pk", "at_bat_number"])
        found.append(joined.merge(in_play, on=["game_pk", "at_bat_number"]))
    lookup = pd.concat(found)[[*MATCH, "hit_location"]]
    lookup = lookup.astype({"sc_launch_speed": float, "sc_launch_angle": float, "inning": int, "outs_pre": int})
    two_answers = lookup.groupby(MATCH, dropna=False)["hit_location"].transform("nunique") > 1
    lookup.loc[two_answers, "hit_location"] = pd.NA
    out = plays.merge(lookup.drop_duplicates(MATCH), on=MATCH, how="left", validate="many_to_one")
    location = pd.to_numeric(out.pop("hit_location"), errors="coerce").astype(float)
    out["fielder_group"] = np.select([location.isin(INFIELD), location.notna()], ["infielder", "outfielder"], "NA")
    return out
