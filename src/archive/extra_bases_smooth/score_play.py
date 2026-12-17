"""
Score one play: the odds the model gives it and what the play is worth on each scale.

This is the step-by-step version of what the stat does for every chance, so a single play (for a slide, or to
check a number) can be reproduced without running the whole stat. For the play it:
    1. finds the runner's chance(s) on that date (one game day, one runner),
    2. fits the smooth model on all the OTHER seasons and predicts the play (twice: speed-neutral, and with the
       runner's own sprint speed),
    3. turns the odds into an expected result and scores what happened on three scales:
           bases              +1 extra base, -1 thrown out, 0 held
           flat runs          +0.25 extra base, -0.70 thrown out (run_values.py FLAT_EXTRA_BASE / FLAT_OUT)
           run expectancy     the change in expected runs from the base-out state (run_values.py)
       score = what happened - what was expected, where expected = P(safe) x (value if safe) + P(out) x (value if out)

Usage (from the repo root; needs scikit-learn, so use the project's environment):
    .venv/bin/python src/extra_bases/score_play.py --runner Moreno --date 2024-07-05
    .venv/bin/python src/extra_bases/score_play.py --runner "Trea Turner" --date 2025-05-17 --kind 1st_on_single
    .venv/bin/python src/extra_bases/score_play.py --runner Kirk --date 2025-05-24 --inning 6

--runner is part of the name (not case sensitive; accents count, so write Muñoz, not Munoz).
--kind and --inning narrow it down when the runner had several chances that day.
Fitting the model takes a few seconds per kind of chance (about 20 for batter_for_2).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from archive.extra_bases_smooth import extra_bases_statcast as m
from archive.extra_bases_smooth import smooth_model as sm
from data_processing.run_expectancy import get_re_table
from data_processing.run_values import FLAT_EXTRA_BASE, FLAT_OUT, add_run_values
from data_processing.paths import GAME_CROSSWALK_PATH, RAW_DIR, REPO_ROOT as REPO


def load_chances():
    """Every chance, with the run values, the game date and teams, the runner's name and his sprint speed."""
    opps = m.build_opportunities(with_speed=True)
    games = pd.read_csv(GAME_CROSSWALK_PATH)[["gid", "game_pk", "date", "home", "away"]]
    opps = opps.merge(games, on="gid", how="left")
    opps = m.add_runner_info(opps).reset_index(drop=True)
    return add_run_values(opps, get_re_table())


def odds_for(chances, feats, chance, groups, cache):
    """P(go) and P(safe | went) for one chance: models fitted on the other seasons only."""
    kind, season = chance["opportunity_type"], chance["season"]
    key = (kind, season, groups)
    if key not in cache:
        rows = chances[chances["opportunity_type"] == kind]
        train = rows[rows["season"] != season]
        went = train[train["took_extra_base"] == 1]
        went_safe = (went["took_extra_base"] - went["thrown_out"]).astype(int)
        cache[key] = (train, went, went_safe)
    train, went, went_safe = cache[key]
    columns = sm.feature_columns(groups)
    row = feats.loc[[chance.name]]
    p_go = sm._fit_predict(feats.loc[train.index], train["took_extra_base"].astype(int), row, columns, "attempt")[0]
    p_safe_given_go = sm._fit_predict(feats.loc[went.index], went_safe, row, columns, "success")[0]
    return p_go, p_safe_given_go


def score(result_value, p_safe, p_out, value_safe, value_out):
    """What happened minus what was expected."""
    expected = p_safe * value_safe + p_out * value_out
    return result_value - expected, expected


def describe_hit(chance):
    """The Statcast text of the play and the ball's speed and angle (None if it can't be found)."""
    try:
        plays = pd.read_parquet(m.PLAYS_DIR / f"{chance['season']}.parquet",
                                columns=["gid", "inning", "top_bot", "batter", "event", "outs_pre", "at_bat_number"])
        play = plays[(plays["gid"] == chance["gid"]) & (plays["inning"] == chance["inning"])
                     & (plays["top_bot"] == chance["top_bot"]) & (plays["batter"] == chance["batter"])
                     & (plays["event"] == chance["event"]) & (plays["outs_pre"] == chance["outs_pre"])].iloc[0]
        pitches = pd.read_parquet(RAW_DIR / f"statcast_{chance['season']}.parquet",
                                  columns=["game_pk", "at_bat_number", "pitch_number", "des", "launch_speed",
                                           "launch_angle", "away_score", "home_score"])
        pitches = pitches[(pitches["game_pk"] == chance["game_pk"]) & (pitches["at_bat_number"] == play["at_bat_number"])]
        last = pitches.sort_values("pitch_number").iloc[-1]
        return (f"{last['des']}\n  Ball: {last['launch_speed']} mph, {last['launch_angle']} degrees. "
                f"Score {int(last['away_score'])}-{int(last['home_score'])} ({chance['away']}-{chance['home']})")
    except Exception:
        return None


def print_play(chances, feats, chance, cache):
    went = chance["took_extra_base"] == 1 and chance["thrown_out"] == 0
    out = chance["thrown_out"] == 1
    result = "thrown out trying" if out else ("went and was safe" if went else "held")
    half = "Top" if chance["top_bot"] == 0 else "Bot"
    print("\n" + "=" * 78)
    print(f"{chance['name']}  {chance['away']} at {chance['home']}  {chance['date']}  "
          f"{half} {chance['inning']}, {int(chance['outs_pre'])} out")
    print(f"Kind of chance: {chance['opportunity_type']}   Result: {result}   "
          f"Throw to his base: {chance['throw_dist']:.0f} ft   Sprint speed: {chance['sprint_speed']:.1f} ft/s")
    text = describe_hit(chance)
    if text:
        print(text)

    # what each outcome is worth on each scale
    values = {   # scale: (value if safe, value if out, value of what happened)
        "bases": (1.0, -1.0, -1.0 if out else (1.0 if went else 0.0)),
        f"flat runs (+{FLAT_EXTRA_BASE:g} / -{FLAT_OUT:g})": (FLAT_EXTRA_BASE, -FLAT_OUT,
                                                              -FLAT_OUT if out else (FLAT_EXTRA_BASE if went else 0.0)),
        "run expectancy": (chance["rv_safe"], chance["rv_out"], chance["rv_actual"]),
    }
    print(f"\nWhat each result is worth:  " + "   ".join(
        f"{name}: safe {v[0]:+.3f}, out {v[1]:+.3f}" for name, v in values.items()))

    for label, groups in (("Speed-neutral (a typical runner)", sm.SMOOTH_GROUPS),
                          (f"Own speed ({chance['sprint_speed']:.1f} ft/s)", sm.SMOOTH_GROUPS + ("speed",))):
        p_go, p_safe_given_go = odds_for(chances, feats, chance, groups, cache)
        p_safe, p_out = p_go * p_safe_given_go, p_go * (1 - p_safe_given_go)
        print(f"\n{label}")
        print(f"  Goes {p_go:.1%}  (safe once he goes {p_safe_given_go:.1%})")
        print(f"  Holds {1 - p_go:.1%}   Reaches the base {p_safe:.1%}   Thrown out {p_out:.1%}")
        for name, (v_safe, v_out, happened) in values.items():
            s, expected = score(happened, p_safe, p_out, v_safe, v_out)
            print(f"  {name:28s} happened {happened:+.3f}  expected {expected:+.3f}  SCORE {s:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score one baserunning play.")
    ap.add_argument("--runner", required=True, help="part of the runner's name, e.g. Moreno")
    ap.add_argument("--date", required=True, help="game date, YYYY-MM-DD")
    ap.add_argument("--kind", help="kind of chance, e.g. 1st_on_single (see the README, section 1)")
    ap.add_argument("--inning", type=int, help="inning, if he had chances in more than one")
    args = ap.parse_args()

    chances = load_chances()
    found = chances[chances["name"].str.contains(args.runner, case=False, regex=False, na=False)
                    & (chances["date"] == args.date)]
    if args.kind:
        found = found[found["opportunity_type"] == args.kind]
    if args.inning:
        found = found[found["inning"] == args.inning]
    if found.empty:
        sys.exit(f"No chance found for runner '{args.runner}' on {args.date} (runners with no sprint speed are left out).")

    feats = sm.make_features(chances)
    cache = {}
    for _, chance in found.iterrows():
        print_play(chances, feats, chances.loc[chance.name], cache)
