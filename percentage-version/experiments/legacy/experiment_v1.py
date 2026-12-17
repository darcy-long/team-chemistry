"""
Experiment with the buckets: which variables, which cut points. Results print in the terminal.

"baseline" is what buckets.py does now (kind + outs + hit type + zone + 5 throw bins, no minimum size).
Every other setup is compared with it.

Edit EXPERIMENTS (and PER_KIND) below, then run from the repo root (after setup_data.py has been run once):

    .venv/bin/python percentage-version/experiment.py                      # EVERYTHING below (several minutes):
                          # comparison, --per-kind, infielder and outfielder results, --search, --best
    .venv/bin/python percentage-version/experiment.py --quick              # just compare every experiment
    .venv/bin/python percentage-version/experiment.py add_exit_velo        # only these (baseline is always included)
    .venv/bin/python percentage-version/experiment.py add_exit_velo -d     # plus details: edges, per kind, buckets
    .venv/bin/python percentage-version/experiment.py add_infielder --only infielder
                          # results for just the plays an infielder (or outfielder) fielded, plus went % by position.
                          # Percentages are still built from all plays; bucket sizes count only the plays shown.
    .venv/bin/python percentage-version/experiment.py --per-kind
                          # pick the best experiment for EACH kind of chance using 2015-2019 only, then check
                          # those picks on 2021-2025. Name some experiments first to choose among just those.
    .venv/bin/python percentage-version/experiment.py --search
                          # try many variables and cut points (SEARCH_MOVES) for each play type and each hit type.
                          # Takes several minutes. --search play or --search hit does just one.
    .venv/bin/python percentage-version/experiment.py --best
                          # every sensible combination for each play type (BEST_KINDS), chosen on odd years and
                          # checked on even years, and the reverse. --best --no-fielder leaves out who fielded it.
    .venv/bin/python percentage-version/experiment.py --scratch
                          # the long one: start each play type with NOTHING and build the bucket up, trying every
                          # variable and many cut points (SCRATCH_VARS). Not part of the default run.
                          # --scratch 3rd_on_fly does one play type.

Nothing here changes buckets.py or any saved data.
"""

import argparse
import sys
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE = "baseline"
MINE = "different_setup_per_play_type"                  # the name PER_KIND is reported under
PICK_SEASONS = range(2015, 2020)      # --per-kind chooses on these ...
CHECK_SEASONS = range(2021, 2026)     # ... and checks the choice on these

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import buckets_original as buckets  # noqa: E402
from data_processing.build_opportunities import add_hang_time  # noqa: E402

DATA = HERE.parents[2] / "data" / "processed" / "percentage_version" / "legacy" / "opportunities_bucketed.csv"
RAW = HERE.parents[2] / "data" / "raw"                                   # statcast_YEAR.parquet
PLAYS = HERE.parents[2] / "data" / "processed" / "shared" / "plays_statcast"   # YEAR.parquet
CONTACT_NAMES = {1: "1 weak", 2: "2 topped", 3: "3 under", 4: "4 flare/burner", 5: "5 solid", 6: "6 barrel"}


POSITIONS = {1: "P", 2: "C", 3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF"}
INFIELD = ["P", "C", "1B", "2B", "3B", "SS"]


# =====================================================================================================================
# EDIT HERE
#
# columns   what makes up a bucket. opportunity_type (the kind of chance) is always added for you.
#             as they are:  outs_pre, hittype, zone, launch_speed_angle
#                           (Statcast's contact quality: weak, topped, under, flare/burner, solid, barrel)
#             who fielded it (Statcast hit_location):
#                           fielder        P, C, 1B, 2B, 3B, SS, LF, CF, RF
#                           infielder      which infielder, with all outfielders lumped together as 'outfielder'
#                           fielder_group  just infielder or outfielder
#             numbers (need an entry in cuts):  throw_dist, sc_launch_speed, sc_launch_angle,
#                                               spray_angle, depth, fielder_dist, hang_time
#           hang_time is seconds in the air, ESTIMATED from exit velocity and launch angle with no air drag
#           (too long on deep flies). Ground balls get a value near 0. NA when there is no launch data.
# cuts      how each number is split:
#             [85, 95]   your own cut points, the same for every kind  ->  <=85, 85 to 95, >95
#             5          5 equal-sized groups, cut separately within each kind
# zones     only matters when "zone" is a column. Leave out any setting to keep the one in buckets.py:
#             INFIELD_DEPTH (feet), SPRAY_EDGES (four angles), CLOSE_RADIUS (feet)
# min_n     a bucket with fewer plays than this (in the other seasons) borrows from FALLBACK in buckets.py
# =====================================================================================================================
@dataclass
class Experiment:
    columns: list
    cuts: dict = field(default_factory=dict)
    zones: dict = field(default_factory=dict)
    min_n: int = buckets.MIN_N


BASE_COLUMNS = ["outs_pre", "hittype", "zone", "throw_dist"]
BASE_CUTS = {"throw_dist": buckets.N_THROW_BINS}

EXPERIMENTS = {
    # what buckets.py does now: everything else is compared with this one, so leave it
    BASE: Experiment(BASE_COLUMNS, BASE_CUTS),

    "add_exit_velo": Experiment(
        BASE_COLUMNS + ["sc_launch_speed"],
        {**BASE_CUTS, "sc_launch_speed": [85, 95]},
    ),
    "add_hang_time": Experiment(
        BASE_COLUMNS + ["hang_time"],
        {**BASE_CUTS, "hang_time": 4},
    ),
    "add_velo+hang": Experiment(
        BASE_COLUMNS + ["hang_time"] + ["sc_launch_speed"],
        {**BASE_CUTS, "hang_time": 3, "sc_launch_speed": [85, 95]},
    ),
    "add_contact_quality": Experiment(BASE_COLUMNS + ["launch_speed_angle"], BASE_CUTS),
    "contact_not_hittype": Experiment(["outs_pre", "launch_speed_angle", "zone", "throw_dist"], BASE_CUTS),
    "add_fielder": Experiment(BASE_COLUMNS + ["fielder"], BASE_CUTS),
    "add_infielder": Experiment(BASE_COLUMNS + ["infielder"], BASE_CUTS),
    "add_infield_or_outfield": Experiment(BASE_COLUMNS + ["fielder_group"], BASE_CUTS),
    "fielder_not_zone": Experiment(["outs_pre", "hittype", "fielder", "throw_dist"], BASE_CUTS),
    "best_combo": Experiment(BASE_COLUMNS + ["fielder_group"], {"throw_dist": 7}, min_n=5),
    "best_without_fielder": Experiment(BASE_COLUMNS, {"throw_dist": 7}, min_n=5),
    "no_outs": Experiment(["hittype", "zone", "throw_dist"], BASE_CUTS),
    "3_throw_bins": Experiment(BASE_COLUMNS, {"throw_dist": 3}),
    "close_radius_45": Experiment(BASE_COLUMNS, BASE_CUTS, zones={"CLOSE_RADIUS": 45}),
    "min_30_plays": Experiment(BASE_COLUMNS, BASE_CUTS, min_n=30),
}

# A setup of your own that uses a different experiment for each kind of chance. Reported as "different_setup_per_play_type".
# Any kind you leave out uses the baseline. Set to {} to turn it off.
PER_KIND = {
    "1st_on_single": "best_combo",
    "2nd_on_single": "best_combo",
    "1st_on_double": "best_without_fielder",
    "3rd_on_fly":    "best_without_fielder",
    "batter_for_2":  "best_combo",
    "batter_for_3":  BASE,
}

# =====================================================================================================================
# SEARCH SETTINGS (--search)
# For each play type (or hit type): start from SEARCH_START, try every single change in SEARCH_MOVES, keep the one
# that helps most, and repeat up to SEARCH_ROUNDS times. Seasons used to CHOOSE are never used to CHECK, and it is
# done both ways round (choose on 2015-2019, check on 2021-2025, then swapped).
# =====================================================================================================================
def add_var(column, cut=None):
    """A change: add a variable, or re-cut it if it is already there."""
    def move(e):
        columns = e.columns if column in e.columns else [*e.columns, column]
        return replace(e, columns=columns, cuts=e.cuts if cut is None else {**e.cuts, column: cut})
    return move


def drop_var(column):
    return lambda e: replace(e, columns=[c for c in e.columns if c != column],
                             cuts={c: v for c, v in e.cuts.items() if c != column})


def set_min(n):
    return lambda e: replace(e, min_n=n)


def set_zones(**setting):
    return lambda e: replace(e, zones={**e.zones, **setting}) if "zone" in e.columns else e


SEARCH_START = EXPERIMENTS["best_without_fielder"]
SEARCH_ROUNDS = 3
SEARCH_MIN_GAIN = 0.0002      # a change must improve log loss by at least this much to be kept
SEARCH_MIN_PLAYS = 5000       # hit types with fewer plays than this are skipped
SEARCH_MOVES = {
    **{f"{n} throw groups": add_var("throw_dist", n) for n in (3, 4, 5, 6, 8, 10)},
    **{f"min {n} plays": set_min(n) for n in (1, 10, 20, 40)},
    "add infield/outfield": add_var("fielder_group"),
    "add fielder position": add_var("fielder"),
    "add contact quality": add_var("launch_speed_angle"),
    "add exit velo (95)": add_var("sc_launch_speed", [95]),
    "add exit velo (80, 95)": add_var("sc_launch_speed", [80, 95]),
    "add launch angle (10)": add_var("sc_launch_angle", [10]),
    "add launch angle (0, 10, 25)": add_var("sc_launch_angle", [0, 10, 25]),
    **{f"add hang time ({n} groups)": add_var("hang_time", n) for n in (2, 3)},
    **{f"add depth ({n} groups)": add_var("depth", n) for n in (2, 3, 5)},
    **{f"add distance to fielder ({n} groups)": add_var("fielder_dist", n) for n in (2, 3, 5)},
    **{f"add spray angle ({n} groups)": add_var("spray_angle", n) for n in (3, 6)},
    "drop outs": drop_var("outs_pre"),
    "drop hit type": drop_var("hittype"),
    "drop zone": drop_var("zone"),
    "drop throw distance": drop_var("throw_dist"),
    **{f"close radius {n} ft": set_zones(CLOSE_RADIUS=n) for n in (45, 75)},
    **{f"infield depth {n} ft": set_zones(INFIELD_DEPTH=n) for n in (140, 190)},
}

# =====================================================================================================================
# BEST COMBINATION SETTINGS (--best)
# For each play type, EVERY combination of one choice per line below is scored.
# A choice is {column: cut} (None = use as is; {} = leave it out). ZONES inside a choice changes the zone settings.
# Left out on purpose: anything about the runner or the fielder's arm (speed, sprint, arm strength). Those are the
# skill the stat is meant to credit; putting them in the expected percentage would take the credit away.
# =====================================================================================================================
ZONES = "zones"
OFF = {}
OUTS = [OFF, {"outs_pre": None}]
HIT_TYPE = [OFF, {"hittype": None}]
THROW = [{"throw_dist": n} for n in (3, 5, 7, 9)]
WHERE = [OFF, {"zone": None}, {"zone": None, ZONES: {"CLOSE_RADIUS": 45}}, {"depth": 3},
         {"depth": 3, "spray_angle": 3}, {"depth": 5, "spray_angle": 3}]
GAP = [OFF, {"fielder_dist": 3}, {"fielder_dist": 5}]          # how far from where an outfielder stands
FIELDER = [OFF, {"fielder_group": None}]                       # infielder or outfielder
VELO = [{"sc_launch_speed": [95]}, {"sc_launch_speed": [80, 95]}]
ANGLE = [{"sc_launch_angle": [0, 10, 25]}]
HANG = [{"hang_time": 2}, {"hang_time": 3}]
BEST_MIN_N = [5, 15]


def kind_options(flight, fielder=True):
    """The lines to combine for one play type. `flight` = which ways of describing the ball off the bat to try."""
    return [OUTS, HIT_TYPE, THROW, WHERE, GAP, [OFF, *flight], FIELDER if fielder else [OFF]]


BEST_KINDS = {
    # 1st to 3rd: which side (the throw from right is long), did it get through, does the runner wait to see it drop
    "1st_on_single": kind_options([*VELO, *ANGLE, HANG[0]]),
    # scoring from 2nd: outs matter a lot (with 2 the runner goes on contact), infield or through, how hard it got there
    "2nd_on_single": kind_options([*VELO, *ANGLE, HANG[0]]),
    # scoring from 1st: how deep, down the line or in the gap, how long the fielder takes to reach it
    "1st_on_double": kind_options([*VELO, *HANG], fielder=False),
    # tag up (never 2 outs): the throw home, depth, whether the fielder is set, how long it hangs
    "3rd_on_fly": kind_options([*HANG, *ANGLE], fielder=False),
    # stretching to 2nd: mostly where it is relative to the fielders, and how fast it gets away from them
    "batter_for_2": kind_options([*VELO, *ANGLE, HANG[0]]),
    # stretching to 3rd: right side and gaps, depth; outs matter (do not make the first or third out at third)
    "batter_for_3": kind_options([*VELO, *ANGLE, HANG[0]], fielder=False),
}

# =====================================================================================================================
# FROM-SCRATCH SETTINGS (--scratch)
# Every variable the saved data can offer, each with the ways it can be cut. A number means that many equal-sized
# groups; a list means those cut points. Left out on purpose: who the runner is, the team, the season and anything
# about speed or arm strength (the skill being measured). The score is not in the saved data.
# =====================================================================================================================
def groups(*counts):
    return [(n, {}) for n in counts]


def points(*cut_lists):
    return [(c, {}) for c in cut_lists]


AS_IS = [(None, {})]
SCRATCH_VARS = {                      # column: [(cut, zone settings), ...]
    "outs_pre": AS_IS,
    "hittype": AS_IS,
    "inning": points([6], [3, 6], [8]),
    "zone": [(None, z) for z in (
        {}, {"CLOSE_RADIUS": 35}, {"CLOSE_RADIUS": 45}, {"CLOSE_RADIUS": 75},
        {"INFIELD_DEPTH": 140}, {"INFIELD_DEPTH": 190}, {"SPRAY_EDGES": [-22, -7, 7, 22]},
        {"SPRAY_EDGES": [-30, -12, 12, 30]})],
    "throw_dist": groups(2, 3, 4, 5, 6, 7, 9, 11, 14),
    "depth": groups(2, 3, 4, 5, 7) + points([160], [160, 250, 320]),
    "spray_angle": groups(2, 3, 5, 7) + points([0], [-15, 15], [-27, -9, 9, 27]),
    "fielder_dist": groups(2, 3, 4, 5, 7, 9) + points([30], [45], [30, 60, 90]),
    "sc_launch_speed": groups(3, 5) + points([95], [100], [80, 95], [75, 90, 100]),
    "sc_launch_angle": groups(3, 5) + points([10], [0, 10, 25], [-10, 10, 25, 40]),
    "hang_time": groups(2, 3, 4, 6),
    "launch_speed_angle": AS_IS,
    "fielder_group": AS_IS,
    "fielder": AS_IS,
}
SCRATCH_MIN_N = [1, 3, 5, 10, 15, 25, 40]
SCRATCH_KEEP = 25             # how many promising recipes are carried to the next round
SCRATCH_MAX_VARS = 8
SCRATCH_PATIENCE = 3          # stop after this many rounds without a new best


# =====================================================================================================================
# Building the buckets
# =====================================================================================================================
def load_plays():
    if not DATA.exists():
        sys.exit(f"Missing {DATA}\nRun first: .venv/bin/python percentage-version/setup_data.py")
    plays = add_hang_time(pd.read_csv(DATA)).drop(columns="hang_bin")  # same formula as the src pipeline
    return add_statcast_columns(plays)


def add_statcast_columns(plays):
    """Add what the saved data does not carry, from the raw Statcast ball in play ('NA' when there is none):
    launch_speed_angle, and who fielded the ball (fielder, infielder, fielder_group).
    The saved data has no at-bat number, so plays are matched on game, inning, outs, event text, exit velocity and
    launch angle."""
    key = ["gid", "inning", "outs_pre", "event", "sc_launch_speed", "sc_launch_angle"]
    wanted = ["launch_speed_angle", "hit_location"]
    found = []
    for season in sorted(plays["season"].unique()):
        pitches = pd.read_parquet(RAW / f"statcast_{season}.parquet",
                                  columns=["game_pk", "at_bat_number", "type", *wanted])
        in_play = pitches[pitches["type"] == "X"].drop(columns="type")
        season_plays = pd.read_parquet(PLAYS / f"{season}.parquet", columns=[*key, "game_pk", "at_bat_number"])
        found.append(season_plays.merge(in_play, on=["game_pk", "at_bat_number"]))
    lookup = pd.concat(found)[[*key, *wanted]]
    lookup = lookup.astype({"sc_launch_speed": float, "sc_launch_angle": float, "inning": int, "outs_pre": int})
    # a key that points at two different answers is left as NA instead of guessing
    for col in wanted:
        lookup.loc[lookup.groupby(key, dropna=False)[col].transform("nunique") > 1, col] = pd.NA
    out = plays.merge(lookup.drop_duplicates(key), on=key, how="left", validate="many_to_one")
    out["launch_speed_angle"] = out["launch_speed_angle"].map(CONTACT_NAMES).fillna("NA")
    out["fielder"] = out.pop("hit_location").map(POSITIONS).fillna("NA")
    group = np.select([out["fielder"].isin(INFIELD), out["fielder"] == "NA"], ["infielder", "NA"], "outfielder")
    out["fielder_group"] = group
    out["infielder"] = np.where(group == "infielder", out["fielder"], group)
    return out


def with_zones(plays, settings):
    """The plays with `zone` recomputed under these zone settings, using buckets.py's own zone rules."""
    unknown = set(settings) - {"INFIELD_DEPTH", "SPRAY_EDGES", "CLOSE_RADIUS"}
    if unknown:
        sys.exit(f"Unknown zone setting(s): {sorted(unknown)}")
    changes = dict(settings)
    if "SPRAY_EDGES" in changes:
        changes["SPRAY_EDGES"] = [-np.inf, *changes["SPRAY_EDGES"], np.inf]
    if "CLOSE_RADIUS" in changes:
        radius = changes.pop("CLOSE_RADIUS")
        changes["CLOSE_CUT"] = {z: radius for z in buckets.SPRAY_ZONES}
    if not changes:
        return plays
    angle = np.radians(plays["spray_angle"])
    x, y = plays["depth"] * np.sin(angle), plays["depth"] * np.cos(angle)
    with patch.multiple(buckets, **changes):          # undone on leaving the block
        zone = buckets.zone_of(x.to_numpy(), y.to_numpy())[0]
    return plays.assign(zone=zone)


def edges_for(values, kinds, cut):
    """The inner cut points for each kind: {kind: [..]}."""
    if isinstance(cut, int):
        q = np.arange(1, cut) / cut
        return {k: np.unique(v.dropna().quantile(q)) for k, v in values.groupby(kinds)}
    return {k: np.array(sorted(cut), dtype=float) for k in kinds.unique()}


def labels_for(edges):
    """Readable labels that sort in order: '1: <=85', '2: 85 to 95', '3: >95'."""
    if len(edges) == 0:
        return ["1: all"]
    text = [f"<={edges[0]:.3g}"]
    text += [f"{lo:.3g} to {hi:.3g}" for lo, hi in zip(edges[:-1], edges[1:])]
    text += [f">{edges[-1]:.3g}"]
    return [f"{i:>{len(str(len(text)))}}: {t}" for i, t in enumerate(text, 1)]


def bin_column(plays, column, cut):
    """Bin labels for one number column, plus the edges used. Missing values become 'NA'."""
    kinds = plays["opportunity_type"]
    edges = edges_for(plays[column], kinds, cut)
    out = pd.Series("NA", index=plays.index, dtype=object)
    for kind, e in edges.items():
        rows = kinds == kind
        which = np.searchsorted(e, plays.loc[rows, column], side="left")   # a value on an edge goes in the lower bin
        out[rows] = np.array(labels_for(e), dtype=object)[which]
    out[plays[column].isna()] = "NA"
    return out, edges


def build(plays, exp):
    """Returns (plays with bin columns, the bucket columns, {number column: edges per kind})."""
    columns = ["opportunity_type", *[c for c in exp.columns if c != "opportunity_type"]]
    missing = [c for c in columns if c not in plays]
    if missing:
        sys.exit(f"No such column(s): {missing}\nAvailable: {list(plays.columns)}")
    unused = set(exp.cuts) - set(columns)
    if unused:
        sys.exit(f"cuts given for {sorted(unused)} but not listed in columns")

    table = with_zones(plays, exp.zones).copy()
    bucket_cols, all_edges = [], {}
    for col in columns:
        if col in exp.cuts:
            table[f"{col}_bin"], all_edges[col] = bin_column(table, col, exp.cuts[col])
            bucket_cols.append(f"{col}_bin")
        elif pd.api.types.is_float_dtype(table[col]):
            sys.exit(f"{col} is a number: give it an entry in cuts")
        else:
            bucket_cols.append(col)
    return table, bucket_cols, all_edges


# =====================================================================================================================
# Scoring: each season is predicted from the other seasons only
# =====================================================================================================================
def score(table, bucket_cols, min_n):
    """Adds `loss` per play (log loss, lower is better) and `own_bucket` (False = had to borrow)."""
    parts = []
    for season in sorted(table["season"].unique()):
        test, train = table[table["season"] == season], table[table["season"] != season]
        scored = buckets.add_percentages(test, train=train, cols=bucket_cols, min_n=min_n)
        kind_rate = train.groupby("opportunity_type")["took_extra_base"].mean() * 100
        scored["pct_go"] = scored["pct_go"].fillna(scored["opportunity_type"].map(kind_rate))   # last resort
        parts.append(scored)
    out = pd.concat(parts)
    p = (out["pct_go"] / 100).clip(0.01, 0.99)
    y = out["took_extra_base"]
    out["loss"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    out["own_bucket"] = out["bucket_n_ok"]
    out["bucket_id"] = out.groupby(bucket_cols, dropna=False).ngroup()
    return out


def sizes(table):
    """Plays in each bucket. (The kind is part of the key because a per-kind setup mixes experiments.)"""
    return table.groupby(["opportunity_type", "bucket_id"]).size()


def summarize(table):
    n = sizes(table)
    per_play = np.repeat(n.to_numpy(), n.to_numpy())     # the size of the bucket each play sits in
    return {
        "buckets": len(n),
        "min": n.min(),
        "median": int(n.median()),
        "max": n.max(),
        "play_median": int(np.median(per_play)),
        "small": (per_play < 30).mean(),
        "borrowed": 1 - table["own_bucket"].mean(),
        "loss": table["loss"].mean(),
        "by_season": table.groupby("season")["loss"].mean(),
    }


def run(plays, exp):
    table, bucket_cols, edges = build(plays, exp)
    table = score(table, bucket_cols, exp.min_n)
    return table, bucket_cols, edges, summarize(table)


def combine(results, choice):
    """One result built from a different experiment for each kind: choice = {kind: experiment name}."""
    kinds = results[BASE][0]["opportunity_type"].unique()
    unknown = set(choice) - set(kinds)
    if unknown:
        sys.exit(f"No such kind(s) of chance: {sorted(unknown)}\nKinds: {sorted(kinds)}")
    parts = []
    for kind in kinds:
        table = results[choice.get(kind, BASE)][0]
        parts.append(table[table["opportunity_type"] == kind])
    table = pd.concat(parts)
    return table, None, None, summarize(table)


# =====================================================================================================================
# Printing
# =====================================================================================================================
def heading(text):
    print(f"\n{text}\n{'-' * len(text)}")


def describe(exp):
    """An experiment in words, e.g. 'outs_pre + zone + throw_dist (5 groups)   min 5 plays'."""
    parts = []
    for col in exp.columns:
        cut = exp.cuts.get(col)
        if cut is None:
            parts.append(col)
        elif isinstance(cut, int):
            parts.append(f"{col} ({cut} groups)")
        else:
            parts.append(f"{col} (cut at {', '.join(f'{v:g}' for v in cut)})")
    text = " + ".join(parts)
    text += f"   zones {exp.zones}" if exp.zones else ""
    return text + (f"   min {exp.min_n} plays" if exp.min_n > 1 else "")


def print_setups(names):
    heading("What each setup is (every bucket also includes the kind of chance)")
    width = max(len(n) for n in names)
    for name in names:
        if name == MINE:
            print(f"{name:<{width}}  each play type uses the experiment listed here (set in PER_KIND):")
            for kind, exp_name in PER_KIND.items():
                print(f"{'':<{width}}    {kind:<14} {exp_name}")
        else:
            note = "   <- what buckets.py does now" if name == BASE else ""
            print(f"{name:<{width}}  {describe(EXPERIMENTS[name])}{note}")


def print_per_kind_pick(plays, results, names):
    """Choose an experiment for each kind on PICK_SEASONS alone, then report it on CHECK_SEASONS."""
    early_plays = plays[plays["season"].isin(PICK_SEASONS)]
    early = {}
    for name in names:
        print(f"choosing: {name} on {PICK_SEASONS[0]}-{PICK_SEASONS[-1]} only ...", file=sys.stderr)
        early[name] = run(early_plays, EXPERIMENTS[name])[0]    # no later season is seen, even for percentages

    by_kind = pd.DataFrame({n: t.groupby("opportunity_type")["loss"].mean() for n, t in early.items()})
    choice = by_kind.idxmin(axis=1).to_dict()
    shared = min(names, key=lambda n: early[n]["loss"].mean())

    later = {n: results[n][0][results[n][0]["season"].isin(CHECK_SEASONS)] for n in names}
    picked = combine(results, choice)[0]
    picked = picked[picked["season"].isin(CHECK_SEASONS)]
    early_label = f"{PICK_SEASONS[0]}-{PICK_SEASONS[-1]}"
    late_label = f"{CHECK_SEASONS[0]}-{CHECK_SEASONS[-1]}"

    heading(f"Best experiment for each kind: chosen on {early_label}, checked on {late_label}")
    width = max(len(n) for n in names)
    print(f"{'kind':<14}  {'chosen':<{width}}  {'vs baseline ' + early_label:>21}  "
          f"{'vs baseline ' + late_label:>21}  {'seasons better':>14}")
    for kind, name in choice.items():
        rows = {n: later[n][later[n]["opportunity_type"] == kind].groupby("season")["loss"] for n in (name, BASE)}
        change_late = (later[name].loc[later[name]["opportunity_type"] == kind, "loss"].mean()
                       - later[BASE].loc[later[BASE]["opportunity_type"] == kind, "loss"].mean())
        wins = (rows[name].mean() < rows[BASE].mean() - 1e-9).sum()
        print(f"{kind:<14}  {name:<{width}}  {by_kind.loc[kind, name] - by_kind.loc[kind, BASE]:+21.4f}  "
              f"{change_late:+21.4f}  {f'{wins}/{len(CHECK_SEASONS)}':>14}")

    totals = {BASE: later[BASE], f"one shared setup ({shared})": later[shared], "chosen per kind": picked}
    if PER_KIND and set(PER_KIND.values()) <= set(results):
        mine = combine(results, PER_KIND)[0]
        totals[f"{MINE} (hand-picked)"] = mine[mine["season"].isin(CHECK_SEASONS)]
    heading(f"All kinds together on {late_label}")
    width = max(len(n) for n in totals)
    print(f"{'setup':<{width}}  {'log loss':>8}  {'vs baseline':>11}")
    for label, t in totals.items():
        change = "-" if label == BASE else f"{t['loss'].mean() - later[BASE]['loss'].mean():+.4f}"
        print(f"{label:<{width}}  {t['loss'].mean():8.4f}  {change:>11}")
    print(f"\nTrust the {late_label} columns: those seasons played no part in the choice here."
          "\n(Some experiments, and different_setup_per_play_type, were designed after looking at all seasons, so they are a bit flattered.)")


def print_comparison(results):
    base = results[BASE][3]
    width = max(len(name) for name in results)

    heading("Accuracy on held-out seasons (log loss: lower is better)")
    print(f"{'experiment':<{width}}  {'log loss':>8}  {'vs baseline':>11}  {'seasons better':>14}")
    for name, (*_, s) in results.items():
        better = (s["by_season"] < base["by_season"] - 1e-9).sum()
        vs = "-" if name == BASE else f"{s['loss'] - base['loss']:+.4f}"
        wins = "-" if name == BASE else f"{better}/{len(base['by_season'])}"
        print(f"{name:<{width}}  {s['loss']:8.4f}  {vs:>11}  {wins:>14}")

    heading("Bucket sizes (plays per bucket)")
    print(f"{'experiment':<{width}}  {'buckets':>7}  {'min':>5}  {'median':>6}  {'max':>7}  "
          f"{'typical play':>12}  {'plays in <30':>12}  {'borrowed':>8}")
    for name, (*_, s) in results.items():
        print(f"{name:<{width}}  {s['buckets']:7,}  {s['min']:5,}  {s['median']:6,}  {s['max']:7,}  "
              f"{s['play_median']:12,}  {s['small']:12.1%}  {s['borrowed']:8.1%}")
    print("\ntypical play = half of all plays are in a bucket at least this big"
          "\nborrowed     = plays that used the coarser fallback bucket instead of their own")


def print_by_kind(results):
    """Each experiment against the baseline, one kind of chance at a time."""
    base = results[BASE][0]
    kinds = sorted(base["opportunity_type"].unique())
    width = max(len("baseline (log loss)"), *map(len, results))
    season_loss = {name: r[0].groupby(["opportunity_type", "season"])["loss"].mean() for name, r in results.items()}
    overall = {name: r[0].groupby("opportunity_type")["loss"].mean() for name, r in results.items()}
    seasons = base["season"].nunique()

    heading(f"By kind of chance: change in log loss vs baseline (minus = better), and seasons better out of {seasons}")
    print(f"{'experiment':<{width}}  " + "  ".join(f"{k:>14}" for k in kinds) + "  kinds helped")
    print(f"{'baseline (log loss)':<{width}}  " + "  ".join(f"{overall[BASE][k]:14.4f}" for k in kinds))
    for name in results:
        if name == BASE:
            continue
        cells, helped = [], 0
        for k in kinds:
            change = overall[name][k] - overall[BASE][k]
            wins = (season_loss[name][k] < season_loss[BASE][k] - 1e-9).sum()
            helped += change < -0.00005                  # a change that prints as 0.0000 does not count
            cells.append(f"{f'{change:+.4f} {wins:>2}':>14}")
        print(f"{name:<{width}}  " + "  ".join(cells) + f"  {helped:>7}/{len(kinds)}")


def print_buckets(title, rows):
    heading(title)
    print(rows.to_string(index=False, formatters={"n": "{:,}".format, "went %": "{:.1f}".format,
                                                  "thrown out %": "{:.1f}".format}))


def print_details(name, table, bucket_cols, edges, exp):
    print(f"\n\n=== {name} ===")
    print(f"bucket = {' + '.join(['opportunity_type', *exp.columns])}"
          f"{f'   zones: {exp.zones}' if exp.zones else ''}   min_n: {exp.min_n}")

    for col, per_kind in edges.items():
        heading(f"Cut points: {col}")
        for kind, e in per_kind.items():
            print(f"  {kind:<14} {', '.join(f'{v:.3g}' for v in e)}")

    heading("By kind of chance")
    print(f"{'kind':<14} {'plays':>8} {'buckets':>7} {'min':>5} {'median':>6} {'max':>7} {'log loss':>8}")
    for kind, g in table.groupby("opportunity_type"):
        n = sizes(g)
        print(f"{kind:<14} {len(g):8,} {len(n):7,} {n.min():5,} {int(n.median()):6,} {n.max():7,} {g['loss'].mean():8.4f}")

    rates = buckets.bucket_table(table, bucket_cols)       # biggest first; rates use all seasons
    rates = rates[[*bucket_cols, "n", "pct_go", "pct_out"]].rename(
        columns={"pct_go": "went %", "pct_out": "thrown out %", "opportunity_type": "kind"})
    rates.columns = [c.removesuffix("_bin").removeprefix("sc_") for c in rates.columns]
    print_buckets("10 biggest buckets", rates.head(10))


def print_by_position(plays):
    heading("How often runners went, by who fielded it (%)")
    t = plays.pivot_table(index="fielder", columns="opportunity_type", values="took_extra_base", aggfunc="mean") * 100
    n = plays["fielder"].value_counts()
    t = t.reindex([f for f in POSITIONS.values() if f in t.index])
    t.insert(0, "plays", n.reindex(t.index).map("{:,}".format))
    t.index.name, t.columns.name = None, None
    print(t.to_string(float_format="{:.1f}".format, na_rep="-"))


# =====================================================================================================================
# Searching (--search)
# =====================================================================================================================
def greedy_search(plays):
    """Returns (the recipe found on these plays, the names of the changes made)."""
    recipe, loss, made = SEARCH_START, run(plays, SEARCH_START)[3]["loss"], []
    for _ in range(SEARCH_ROUNDS):
        trials = {}
        for name, move in SEARCH_MOVES.items():
            candidate = move(recipe)
            if candidate != recipe:
                trials[name] = candidate, run(plays, candidate)[3]["loss"]
        name, (candidate, new_loss) = min(trials.items(), key=lambda item: item[1][1])
        if loss - new_loss < SEARCH_MIN_GAIN:
            break
        recipe, loss, made = candidate, new_loss, [*made, name]
    return recipe, made


def check_recipe(plays, recipe, seasons):
    """Change in log loss vs SEARCH_START on `seasons`, and how many of them it wins."""
    new, old = (run(plays, e)[0] for e in (recipe, SEARCH_START))
    new, old = (t[t["season"].isin(seasons)] for t in (new, old))
    by_season = new.groupby("season")["loss"].mean() - old.groupby("season")["loss"].mean()
    return new["loss"].mean() - old["loss"].mean(), int((by_season < -1e-9).sum())


def print_search(plays, column, title):
    early, late = list(PICK_SEASONS), list(CHECK_SEASONS)
    print(f"\n\n=============== Best recipe for each {title.upper()} ===============")
    verdicts = {}
    for group, n in plays[column].value_counts().items():
        if n < SEARCH_MIN_PLAYS:
            print(f"\n{group}: only {n:,} plays, skipped")
            continue
        print(f"searching {group} ...", file=sys.stderr)
        own = plays[plays[column] == group]
        print(f"\n{group}  ({n:,} plays)")
        results = []
        for choose, test in ((early, late), (late, early)):
            recipe, made = greedy_search(own[own["season"].isin(choose)])
            change, wins = check_recipe(own, recipe, test) if made else (0.0, 0)
            results.append((change, wins, made))
            print(f"  chosen on {choose[0]}-{choose[-1]}: {', '.join(made) or 'no change helped'}")
            if made:
                print(f"    recipe: {describe(recipe)}")
                print(f"    on {test[0]}-{test[-1]}: {change:+.4f} vs start, better in {wins}/{len(test)} seasons")
        holds = all(change < 0 and wins >= 4 for change, wins, _ in results)
        verdicts[group] = holds, results, sorted(set(results[0][2]) & set(results[1][2]))

    heading(f"Summary by {title}: change in log loss vs the starting recipe (minus = better)")
    print(f"{'group':<14} {'check 2021-25':>16} {'check 2015-19':>16}  {'holds up?':<9}  changes picked both times")
    for group, (holds, results, repeated) in verdicts.items():
        cells = "".join(f"{f'{change:+.4f} {wins}/5':>17}" for change, wins, _ in results)
        print(f"{group:<14}{cells}  {'YES' if holds else 'no':<9}  {', '.join(repeated) or '-'}")


def run_search(plays, by):
    groupings = {"play": ("opportunity_type", "play type"), "hit": ("hittype", "hit type")}
    print(f"Starting recipe: {describe(SEARCH_START)}")
    for key in groupings if by == "both" else [by]:
        print_search(plays, *groupings[key])
    print("\nholds up? = beat the starting recipe in at least 4 of 5 unseen seasons, both ways round.")


def only_fielded_by(results, who):
    """The same results (percentages still built from all plays), reported on plays fielded by `who` alone."""
    out = {}
    for name, (table, bucket_cols, edges, _) in results.items():
        table = table[table["fielder_group"] == who]
        out[name] = table, bucket_cols, edges, summarize(table)
    return out


def print_results(plays, results, who=None):
    """The comparison tables, for all plays or (who) only those fielded by an infielder / outfielder."""
    if who:
        results, plays = only_fielded_by(results, who), plays[plays["fielder_group"] == who]
        print(f"\n\n=============== Only plays fielded by an {who.upper()} ===============")
        print_by_position(plays)
    print(f"\n{len(plays):,} chances{f' fielded by an {who}' if who else ''}, {plays['season'].nunique()} seasons")
    if not who:
        print_setups(list(results))
    print_comparison(results)
    print_by_kind(results)


# =====================================================================================================================
# Best combination for each play type (--best)
# =====================================================================================================================
class FastScorer:
    """The same score as score(), for ONE play type, fast enough to try thousands of recipes: each column is turned
    into numbers once, and buckets are counted with bincount."""

    def __init__(self, plays):
        self.plays = plays.reset_index(drop=True)
        self.y = self.plays["took_extra_base"].to_numpy(dtype=float)
        self.season, seasons = pd.factorize(self.plays["season"], sort=True)
        self.n_seasons = len(seasons)
        self.cache = {}
        coarse = self.bucket_codes([self.codes(c) for c in buckets.FALLBACK_COLS])
        kind_rate = self.other_seasons(np.zeros(len(self.y), dtype=int))[0]
        rate = self.other_seasons(coarse)[0]
        self.fallback = np.where(np.isnan(rate), kind_rate, rate)

    def codes(self, column, cut=None, zone_settings=None):
        key = column, str(cut), str(zone_settings)
        if key not in self.cache:
            table = with_zones(self.plays, zone_settings) if zone_settings else self.plays
            values = table[column] if cut is None else bin_column(table, column, cut)[0]
            self.cache[key] = pd.factorize(values)[0]
        return self.cache[key]

    def bucket_codes(self, parts):
        code = np.zeros(len(self.y), dtype=np.int64)
        for part in parts:
            code = code * (part.max() + 1) + part
        return pd.factorize(code)[0]

    def other_seasons(self, code):
        """For each play: went rate and number of plays in its bucket, counting the other seasons only."""
        size, cell = code.max() + 1, code * self.n_seasons + self.season
        n = np.bincount(code, minlength=size)[code] - np.bincount(cell, minlength=size * self.n_seasons)[cell]
        went = (np.bincount(code, self.y, size)[code]
                - np.bincount(cell, self.y, size * self.n_seasons)[cell])
        return np.divide(went, n, out=np.full(len(n), np.nan), where=n > 0), n

    def recipe_codes(self, exp):
        return self.bucket_codes([np.zeros(len(self.y), dtype=int)] + [
            self.codes(c, exp.cuts.get(c), exp.zones if c == "zone" else None) for c in exp.columns])

    def loss(self, exp):
        """(log loss of every play, number of buckets)."""
        code = self.recipe_codes(exp)
        rate, n = self.other_seasons(code)
        p = np.clip(np.where(n >= exp.min_n, rate, self.fallback), 0.01, 0.99)
        return -(self.y * np.log(p) + (1 - self.y) * np.log(1 - p)), code.max() + 1


def all_recipes(options):
    for *choices, min_n in product(*options, BEST_MIN_N):
        merged = {}
        for choice in choices:
            merged.update(choice)
        zones = merged.pop(ZONES, {})
        yield Experiment(list(merged), {c: v for c, v in merged.items() if v is not None}, zones, min_n)


def pick(recipes, scorers):
    """The SIMPLEST recipe (fewest buckets) that is as good as the best one, as far as the data can tell.
    Score = log loss averaged over all plays of `scorers`, each scorer predicting its own seasons from each other.
    "As good" = within one standard error of the best, play by play."""
    scored = []
    for exp in recipes:
        results = [s.loss(exp) for s in scorers]
        scored.append((np.concatenate([r[0] for r in results]).mean(), sum(r[1] for r in results), exp))
    return simplest_good(scored, scorers)


def simplest_good(scored, scorers):
    """scored = [(mean loss, number of buckets, recipe)]. See pick()."""
    scored = sorted(scored, key=lambda row: row[:2])
    best_loss = np.concatenate([s.loss(scored[0][2])[0] for s in scorers])
    close = []
    for i, (mean, n_buckets, exp) in enumerate(scored[:200]):
        diff = np.concatenate([s.loss(exp)[0] for s in scorers]) - best_loss
        if diff.mean() <= diff.std() / np.sqrt(len(diff)):
            close.append((n_buckets, mean, i))
    return scored[min(close)[2]][2]


def odd_even_gap(scorer, exp, min_plays=20):
    """Do the buckets give the same percentages in odd and even years? Returns (average gap in percentage points,
    gap expected from chance alone, share of plays checked). Only buckets with min_plays in both halves count."""
    t = pd.DataFrame({"b": scorer.recipe_codes(exp), "odd": scorer.plays["season"] % 2, "y": scorer.y})
    g = t.groupby(["b", "odd"])["y"].agg(["size", "sum"]).unstack(fill_value=0)
    n_even, n_odd = g[("size", 0)], g[("size", 1)]
    keep = (n_even >= min_plays) & (n_odd >= min_plays)
    even, odd = g[("sum", 0)][keep] / n_even[keep], g[("sum", 1)][keep] / n_odd[keep]
    n_even, n_odd = n_even[keep], n_odd[keep]
    pooled = (even * n_even + odd * n_odd) / (n_even + n_odd)
    chance = np.sqrt(2 / np.pi * pooled * (1 - pooled) * (1 / n_even + 1 / n_odd))
    weight = n_even + n_odd
    return (np.average(abs(odd - even), weights=weight) * 100, np.average(chance, weights=weight) * 100,
            weight.sum() / len(t))


def run_best(plays, use_fielder=True):
    plays = plays.reset_index(drop=True)
    benchmarks = [BASE, "best_combo" if use_fielder else "best_without_fielder"]
    finals, checks = {}, []
    print("\n\n=============== Best combination for each play type: odd vs even years ===============")
    print("odd = 2015 17 19 21 23 25    even = 2016 18 22 24")
    for kind, options in BEST_KINDS.items():
        if not use_fielder:
            options = [*options[:-1], [OFF]]
        recipes = list(all_recipes(options))
        print(f"searching {kind}: {len(recipes):,} recipes ...", file=sys.stderr)
        own = plays[plays["opportunity_type"] == kind]
        everything = FastScorer(own)
        halves = {name: FastScorer(own[own["season"] % 2 == r]) for name, r in (("odd", 1), ("even", 0))}

        print(f"\n{kind}  ({len(own):,} plays, {len(recipes):,} recipes tried)")
        # honest test: every season is scored by a recipe chosen without it
        chosen_loss = pd.Series(np.nan, index=everything.plays.index)
        for chooser, parity in (("odd", 1), ("even", 0)):
            recipe = pick(recipes, [halves[chooser]])
            rows = everything.plays["season"] % 2 != parity          # the other half
            chosen_loss[rows] = everything.loss(recipe)[0][rows]
            print(f"  chosen on {chooser:<4} years: {describe(recipe)}")
        table = everything.plays[["season", "opportunity_type"]].assign(chosen=chosen_loss)
        for name in benchmarks:
            table[name] = everything.loss(EXPERIMENTS[name])[0]
        checks.append(table)

        # the recipe to use: best on both halves together
        recipe = pick(recipes, list(halves.values()))
        finals[kind] = recipe, odd_even_gap(everything, recipe)
        print(f"  RECOMMENDED:          {describe(finals[kind][0])}")

    checks = pd.concat(checks)
    heading("Honest test: each season scored by a recipe chosen WITHOUT it (change in log loss, minus = better)")
    print(f"{'play type':<14}" + "".join(f"  {'vs ' + n:>23}  {'seasons':>7}" for n in benchmarks))
    for kind in [*BEST_KINDS, "ALL"]:
        t = checks if kind == "ALL" else checks[checks["opportunity_type"] == kind]
        line = f"{kind:<14}"
        for name in benchmarks:
            by_season = t.groupby("season")[["chosen", name]].mean()
            wins = (by_season["chosen"] < by_season[name] - 1e-9).sum()
            line += f"  {t['chosen'].mean() - t[name].mean():+23.4f}  {f'{wins}/{len(by_season)}':>7}"
        print(line)

    heading("Recommended recipes: do odd and even years give the same bucket percentages?")
    print(f"{'play type':<14}  {'average gap':>11}  {'chance alone':>12}  {'plays checked':>13}")
    for kind, (_, (gap, chance, share)) in finals.items():
        print(f"{kind:<14}  {gap:8.1f} pt  {chance:9.1f} pt  {share:13.0%}")
    print("gap close to 'chance alone' = the two halves agree. Much bigger = something real differs between years.")


# =====================================================================================================================
# From scratch (--scratch)
# A recipe here is (min_n, {column: which option of SCRATCH_VARS[column]}).
# =====================================================================================================================
def to_experiment(recipe):
    min_n, chosen = recipe
    columns, cuts, zone_settings = [], {}, {}
    for column in SCRATCH_VARS:                    # a fixed order, so recipes read the same way every time
        if column in chosen:
            cut, z = SCRATCH_VARS[column][chosen[column]]
            columns.append(column)
            zone_settings.update(z)
            if cut is not None:
                cuts[column] = cut
    return Experiment(columns, cuts, zone_settings, min_n)


def neighbours(recipe):
    """Every recipe one change away: add a variable, re-cut one, remove one, or change the minimum size."""
    min_n, chosen = recipe
    for column, options in SCRATCH_VARS.items():
        if column not in chosen and len(chosen) >= SCRATCH_MAX_VARS:
            continue
        for i in range(len(options)):
            if chosen.get(column) != i:
                yield min_n, {**chosen, column: i}
    for column in chosen:
        yield min_n, {c: i for c, i in chosen.items() if c != column}
    for n in SCRATCH_MIN_N:
        if n != min_n:
            yield n, chosen


def scratch_search(scorers):
    """Beam search from an empty recipe. Returns (chosen Experiment, number of recipes tried)."""
    seen = {}                                      # key -> (mean loss, buckets, recipe)

    def evaluate(recipe):
        key = recipe[0], tuple(sorted(recipe[1].items()))
        if key not in seen:
            exp = to_experiment(recipe)
            results = [s.loss(exp) for s in scorers]
            loss = sum(r[0].sum() for r in results) / sum(len(r[0]) for r in results)
            seen[key] = loss, sum(r[1] for r in results), recipe
        return seen[key]

    keep, best, stale = [evaluate((5, {}))], np.inf, 0
    while stale < SCRATCH_PATIENCE:
        for _, _, recipe in list(keep):
            for next_recipe in neighbours(recipe):
                evaluate(next_recipe)
        keep = sorted(seen.values(), key=lambda row: row[:2])[:SCRATCH_KEEP]
        stale = 0 if keep[0][0] < best - 1e-5 else stale + 1
        best = min(best, keep[0][0])
    scored = [(loss, n, to_experiment(recipe)) for loss, n, recipe in seen.values()]
    return simplest_good(scored, scorers), len(seen)


def alone(scorer):
    """Each variable by itself: how much it improves on knowing only the play type (best of its cuts)."""
    nothing = scorer.loss(Experiment([], min_n=5))[0].mean()
    rows = []
    for column, options in SCRATCH_VARS.items():
        loss = min(scorer.loss(to_experiment((5, {column: i})))[0].mean() for i in range(len(options)))
        rows.append((nothing - loss, column))
    return nothing, sorted(rows, reverse=True)


def without_each(scorer, exp):
    """How much worse the recipe gets when each variable is taken out."""
    full = scorer.loss(exp)[0].mean()
    rows = []
    for column in exp.columns:
        smaller = replace(exp, columns=[c for c in exp.columns if c != column])
        rows.append((scorer.loss(smaller)[0].mean() - full, column))
    return sorted(rows, reverse=True)


def run_scratch(plays, only_kind="all"):
    plays = plays.reset_index(drop=True)
    kinds = sorted(plays["opportunity_type"].unique()) if only_kind == "all" else [only_kind]
    benchmarks = [BASE, "best_combo"]
    checks, finals = [], {}
    print("=============== From scratch, one play type at a time ===============")
    print("odd = 2015 17 19 21 23 25    even = 2016 18 22 24    log loss: lower is better")
    for kind in kinds:
        own = plays[plays["opportunity_type"] == kind]
        everything = FastScorer(own)
        halves = {name: FastScorer(own[own["season"] % 2 == r]) for name, r in (("odd", 1), ("even", 0))}
        print(f"\n\n######## {kind}  ({len(own):,} plays, went {own['took_extra_base'].mean():.1%})")

        nothing, ranked = alone(everything)
        heading("1. Each variable on its own (improvement over knowing only the play type)")
        print(f"  knowing nothing else: log loss {nothing:.4f}")
        for gain, column in ranked:
            print(f"  {column:<20} {gain:+.4f}")

        heading("2. Built up from nothing, chosen on one half of the years and tested on the other")
        chosen_loss = pd.Series(np.nan, index=everything.plays.index)
        for chooser, parity in (("odd", 1), ("even", 0)):
            print(f"{kind}: searching {chooser} years ...", file=sys.stderr, flush=True)
            recipe, tried = scratch_search([halves[chooser]])
            rows = everything.plays["season"] % 2 != parity          # the other half
            chosen_loss[rows] = everything.loss(recipe)[0][rows]
            print(f"  {chosen_name(chooser)} ({tried:,} recipes): {describe(recipe)}")
        table = everything.plays[["season", "opportunity_type"]].assign(chosen=chosen_loss)
        for name in benchmarks:
            table[name] = everything.loss(EXPERIMENTS[name])[0]
        checks.append(table)

        print(f"{kind}: searching both halves ...", file=sys.stderr, flush=True)
        final, tried = scratch_search(list(halves.values()))
        finals[kind] = final
        loss, n_buckets = everything.loss(final)
        n = pd.Series(everything.recipe_codes(final)).value_counts()
        gap, chance, share = odd_even_gap(everything, final)
        heading(f"3. Recipe to use (best on both halves, {tried:,} recipes)")
        print(f"  {describe(final)}")
        print(f"  buckets {n_buckets:,}   plays per bucket: min {n.min():,}  median {int(n.median()):,}  max {n.max():,}")
        print(f"  odd vs even years: bucket percentages differ by {gap:.1f} pt, chance alone {chance:.1f} pt "
              f"({share:.0%} of plays checked)")
        print("  how much worse without each variable:")
        for cost, column in without_each(everything, final):
            print(f"    {column:<20} {cost:+.4f}")
        sys.stdout.flush()

    checks = pd.concat(checks)
    heading("Honest test: each season scored by a recipe built WITHOUT it (change in log loss, minus = better)")
    print(f"{'play type':<14}" + "".join(f"  {'vs ' + n:>16}  {'seasons':>7}" for n in benchmarks))
    for kind in [*kinds, *(["ALL"] if len(kinds) > 1 else [])]:
        t = checks if kind == "ALL" else checks[checks["opportunity_type"] == kind]
        line = f"{kind:<14}"
        for name in benchmarks:
            by_season = t.groupby("season")[["chosen", name]].mean()
            wins = (by_season["chosen"] < by_season[name] - 1e-9).sum()
            line += f"  {t['chosen'].mean() - t[name].mean():+16.4f}  {f'{wins}/{len(by_season)}':>7}"
        print(line)

    heading("Recipes to use, ready to paste into EXPERIMENTS")
    for kind, e in finals.items():
        zone_text = f", zones={e.zones}" if e.zones else ""
        print(f'    "scratch_{kind}": Experiment({e.columns}, {e.cuts}{zone_text}, min_n={e.min_n}),')


def chosen_name(half):
    return f"chosen on {half:<4} years"


def main():
    parser = argparse.ArgumentParser(description="Compare bucket setups. Edit EXPERIMENTS in this file.")
    parser.add_argument("names", nargs="*", help="experiments to run (default: all)")
    parser.add_argument("-d", "--details", action="store_true", help="cut points, per-kind sizes, biggest buckets")
    parser.add_argument("--only", choices=["infielder", "outfielder"], help="report only on plays fielded by these")
    parser.add_argument("--per-kind", action="store_true", help="choose the best experiment for each kind of chance")
    parser.add_argument("--search", nargs="?", const="both", choices=["play", "hit", "both"],
                        help="try many variables and cut points for each play type / hit type")
    parser.add_argument("--quick", action="store_true", help="only compare the experiments")
    parser.add_argument("--best", action="store_true", help="every combination per play type, odd vs even years")
    parser.add_argument("--no-fielder", action="store_true", help="with --best: do not use who fielded it")
    parser.add_argument("--scratch", nargs="?", const="all", choices=["all", *BEST_KINDS],
                        help="the long search: build each play type's bucket up from nothing")
    args = parser.parse_args()
    if args.scratch:
        if args.names or args.details or args.only or args.per_kind or args.search or args.quick or args.best:
            parser.error("--scratch runs on its own: edit SCRATCH_VARS to change it")
        run_scratch(load_plays(), args.scratch)
        return
    if args.no_fielder and not args.best:
        parser.error("--no-fielder goes with --best")
    if args.best:
        if args.names or args.details or args.only or args.per_kind or args.search or args.quick:
            parser.error("--best runs on its own: edit BEST_KINDS to change it")
        run_best(load_plays(), use_fielder=not args.no_fielder)
        return
    everything = not (args.names or args.details or args.only or args.per_kind or args.search or args.quick)
    if args.search:
        if args.names or args.details or args.only or args.per_kind or args.quick:
            parser.error("--search runs on its own: edit SEARCH_START and SEARCH_MOVES to change it")
        run_search(load_plays(), args.search)
        return

    choices = [*EXPERIMENTS, *([MINE] if PER_KIND else [])]
    unknown = [n for n in [*args.names, *PER_KIND.values()] if n not in choices]
    if unknown:
        parser.error(f"unknown experiment(s) {unknown}. Choose from: {', '.join(choices)}")
    if args.per_kind and args.only:
        parser.error("--per-kind and --only cannot be used together")
    wanted = args.names or choices
    names = list(dict.fromkeys([BASE, *[n for n in wanted if n != MINE]]))
    if MINE in wanted:                   # different_setup_per_play_type needs the experiments it is made of
        names = list(dict.fromkeys([*names, *PER_KIND.values()]))

    plays = load_plays()
    results = {}
    for name in names:
        print(f"running {name} ...", file=sys.stderr)
        results[name] = run(plays, EXPERIMENTS[name])
    if MINE in wanted:
        results[MINE] = combine(results, PER_KIND)

    if args.details:
        shown = only_fielded_by(results, args.only) if args.only else results
        for name in [n for n in args.names or names if n != MINE]:
            table, bucket_cols, edges, _ = shown[name]
            print_details(name, table, bucket_cols, edges, EXPERIMENTS[name])

    print_results(plays, results, args.only)
    if args.per_kind or everything:
        print_per_kind_pick(plays, results, names)
    if everything:
        for who in ("infielder", "outfielder"):
            print_results(plays, results, who)
        run_search(plays, "both")
        run_best(plays)


if __name__ == "__main__":
    main()
