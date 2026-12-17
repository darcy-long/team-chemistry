"""
Build the conditioned table of Extra Base Attempts Above Expected chances from joined Retrosheet + Statcast plays.

Shared conditioning layer used by both the active bucket model (`src/bucket_model/`, `percentage-version/`)
and the archived smooth/run-value stat (`src/archive/extra_bases_smooth/`).
"""

import numpy as np
import pandas as pd

from data_processing.baserunning_utils import add_sprint_speed_decile
from data_processing.opportunities import find_all_opportunities
from data_processing.paths import PLAYS_STATCAST_DIR as PLAYS_DIR
from data_processing.pull_retrosheet import SEASONS

# All six kinds are counted by default. Pass exclude_kinds=("batter_for_3",) to drop batter_for_3.
DEFAULT_EXCLUDED_KINDS = ()

# Statcast hc_x / hc_y are pixels with home plate at (125.42, 198.27); about 2.5 feet per pixel
HOME_X, HOME_Y, FEET_PER_PIXEL = 125.42, 198.27, 2.5
BASE_FEET = 90 / np.sqrt(2)  # a base's x/y offset from home plate, in feet
# The base the runner is going to (x, y in feet, home plate at 0,0, +y toward center field)
TARGET_BASE_XY = {
    "1st_on_single": (-BASE_FEET, BASE_FEET),   # third base
    "2nd_on_single": (0.0, 0.0),                # home
    "1st_on_double": (0.0, 0.0),                # home
    "batter_for_2": (0.0, 2 * BASE_FEET),       # second base
    "batter_for_3": (-BASE_FEET, BASE_FEET),    # third base
    "3rd_on_fly": (0.0, 0.0),                   # home
}

PLAY_COLUMNS = [
    "gid", "event", "inning", "top_bot", "batteam", "batter", "single", "double", "triple",
    "br1_pre", "br2_pre", "br3_pre", "br1_post", "br2_post", "br3_post", "run_b", "run1", "run2", "run3",
    "outs_pre", "outs_post", "runs", "loc", "hittype", "sc_status", "sc_hc_x", "sc_hc_y",
    "sc_launch_speed", "sc_launch_angle", "gametype",
    "score_v", "score_h",                      # for dropping walk-offs (opportunities.drop_undecided_plays)
    "bathand", "site", "sc_hit_distance_sc",   # also used by smooth_model.py
]

OUTFIELD_ZONES = {"7": "LF", "78": "LC", "8": "CF", "89": "RC", "9": "RF"}  # 78 / 89 are the gaps

GRAVITY = 32.174        # ft/s^2
CONTACT_HEIGHT = 3.0    # ft
LOW_BALL_ANGLE = 10     # below this launch angle (ground balls, low liners) hang time isn't a useful idea


def regular_season_only(plays):
    """Drop playoff games (Retrosheet gametype: divisionseries, lcs, worldseries, wildcard, playoff)."""
    return plays[plays["gametype"] == "regular"]


def load_plays(include_postseason=True):
    frames = []
    for year in SEASONS:
        df = pd.read_parquet(PLAYS_DIR / f"{year}.parquet", columns=PLAY_COLUMNS)
        df["season"] = year
        frames.append(df)
    plays = pd.concat(frames, ignore_index=True)
    return plays if include_postseason else regular_season_only(plays)


def add_batted_ball_location(opps, n_bins=5):
    """Add throw_dist (feet from the fielded ball to the target base), a quantile bin of it
    within each opportunity type, and a left/center/right spray direction."""
    opps = opps[(opps["sc_status"] == "ok") & opps["sc_hc_x"].notna() & opps["sc_hc_y"].notna()].copy()
    x = (opps["sc_hc_x"] - HOME_X) * FEET_PER_PIXEL
    y = (HOME_Y - opps["sc_hc_y"]) * FEET_PER_PIXEL

    target = opps["opportunity_type"].map(TARGET_BASE_XY)
    opps["throw_dist"] = np.hypot(x - target.str[0], y - target.str[1])

    opps["throw_dist_bin"] = opps.groupby("opportunity_type")["throw_dist"].transform(
        lambda s: pd.qcut(s, n_bins, labels=False, duplicates="drop")
    )
    # Angle off straightaway center: negative = left field side, positive = right field side
    angle = np.degrees(np.arctan2(x, y))
    opps["spray"] = pd.cut(angle, [-180, -15, 15, 180], labels=["left", "center", "right"]).astype(str)
    return opps


def add_fielder_position(opps):
    """Add fielder_pos: who fielded the ball, from the digits at the start of Retrosheet's loc
    (7 = LF, 78 = left-center gap, 8 = CF, 89 = right-center gap, 9 = RF; 1-6 and combos
    like 56 or 34 are the infield). Plays with no loc are "Unknown"."""
    zone = opps["loc"].str.extract(r"^(\d+)", expand=False)
    opps = opps.copy()
    fallback = pd.Series(np.where(zone.notna(), "IF", "Unknown"), index=zone.index)
    opps["fielder_pos"] = zone.map(OUTFIELD_ZONES).fillna(fallback)
    return opps


def add_hang_time(opps, n_bins=4):
    """Add hang_time (seconds, rough) and hang_bin.

    Hang time is projectile physics from exit velocity and launch angle: no air drag, ball
    leaves the bat 3 ft off the ground. That overstates real hang time on long flies, but it
    keeps the right order (popups > high flies > line drives), which is all quantile bins use.
        hang_bin  -1 = low ball (launch angle under 10: ground balls, low liners; or bunts)
                  -2 = no launch data
                  0.. = quantile bins of hang time among the rest, 0 = shortest, e.g. line drives
    """
    opps = opps.copy()
    speed_fps = opps["sc_launch_speed"] * 5280 / 3600
    angle = np.radians(opps["sc_launch_angle"])
    vy = speed_fps * np.sin(angle)
    opps["hang_time"] = (vy + np.sqrt(vy ** 2 + 2 * GRAVITY * CONTACT_HEIGHT)) / GRAVITY

    has_launch = opps["sc_launch_speed"].notna() & opps["sc_launch_angle"].notna()
    high = has_launch & (opps["sc_launch_angle"] >= LOW_BALL_ANGLE)
    opps["hang_bin"] = -2
    opps.loc[has_launch & ~high, "hang_bin"] = -1
    opps.loc[high, "hang_bin"] = pd.qcut(opps.loc[high, "hang_time"], n_bins, labels=False, duplicates="drop")
    return opps


def drop_kinds(opps, kinds):
    """Leave out whole kinds of chance (e.g. ("batter_for_3",))."""
    return opps[~opps["opportunity_type"].isin(kinds)] if kinds else opps


def build_opportunities(n_bins=5, hang_bins=4, with_speed=False, include_postseason=True,
                        exclude_kinds=DEFAULT_EXCLUDED_KINDS):
    """with_speed=True also adds sprint_speed_decile and drops runners with no sprint speed."""
    opps = drop_kinds(find_all_opportunities(load_plays(include_postseason)), exclude_kinds)
    n_all = len(opps)
    opps = add_batted_ball_location(opps, n_bins=n_bins)
    print(f"{len(opps):,} of {n_all:,} opportunities have a Statcast hit location")
    opps = add_fielder_position(opps)
    opps = add_hang_time(opps, n_bins=hang_bins)
    return add_sprint_speed_decile(opps) if with_speed else opps
