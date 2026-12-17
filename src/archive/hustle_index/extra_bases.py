"""
Extra Bases Taken

Baserunning indicator. Looks at every chance a runner had to take an extra base:
    - runner on 1st, single  -> stop at 2nd, or go to 3rd (or score)
    - runner on 2nd, single  -> stop at 3rd, or score
    - runner on 1st, double  -> stop at 3rd, or score
A runner counts as going for it if he took the base OR was thrown out trying,
so a team isn't punished for being aggressive.

Each chance is compared to how often runners go in the same situation (hit type,
outs, how deep the ball was, gap ball or not, runner speed decile). A team's
score is how much more often its runners went than expected. See models.py.

Input:  data/raw/retrosheet/YYYYplays.parquet  (pull_retrosheet.py)
        sprint speed + crosswalk               (pull_sprint_speed.py, player_crosswalk.py)
Output: data/processed/hustle_index/extra_bases.csv

Usage:
    python src/hustle_index/extra_bases.py                 # the settings used for the project
    python src/hustle_index/extra_bases.py --diagnostics   # also print bucket sizes first
    python src/hustle_index/extra_bases.py --no-depth --no-gap --no-sprint-speed --by-season   # try other settings
Runs with non-default settings save to extra_bases_experiment.csv, not extra_bases.csv.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from archive.extra_bases_smooth.models import aggregate_team_season, compute_residuals, compute_shrunk_expected_rate
from data_processing.baserunning_utils import (
    BASE_BUCKETS,
    MIN_OPPORTUNITIES,
    NOT_NEGATED_BY_ERROR,
    OPPORTUNITIES,
    add_sprint_speed_decile,
    find_runner_opportunities as find_opportunities,
    regex_in,
)
from data_processing.paths import HUSTLE_INDEX_PROCESSED_DIR as OUT_DIR
from data_processing.pull_retrosheet import SEASONS, pull_season

SHRINKAGE_M = 20.0


def check_bucket_sizes(opps, bucket_cols, min_size=20):
    """Print how many situations have fewer than min_size opportunities.
    More columns = more precise situations but thinner samples, so compare a few before choosing."""
    sizes = opps.groupby(bucket_cols).size()
    thin = (sizes < min_size).sum()
    print(f"{bucket_cols}")
    print(f"  {len(sizes)} situations, {thin} ({thin / len(sizes):.1%}) under {min_size} opportunities, "
          f"median size {sizes.median():.0f}, smallest {sizes.min()}\n")


def compute(use_depth=True, use_gap=True, use_sprint_speed=True, pool_seasons=True,
            bucket_cols=None, show_diagnostics=False, shrinkage_m=SHRINKAGE_M,
            min_opportunities=MIN_OPPORTUNITIES, return_opportunities=False):
    """Plays -> opportunities -> expected rate -> residuals -> one score per team-season.

    use_depth        : add ball depth (shallow ... extra deep) to the situation
    use_gap          : add gap ball (yes/no) to the situation
    use_sprint_speed : add the runner's sprint speed decile (needs the crosswalk + sprint speed
                       files; runners with no match are dropped)
    pool_seasons     : True = expected rates use all seasons together (bigger samples, but rule
                       changes like the 2023 bigger bases could shift the baseline).
                       False = each season gets its own expected rates (thinner samples).
    bucket_cols      : set the situation columns by hand; overrides the three use_ switches
    show_diagnostics : print bucket sizes for a few column choices before running
    return_opportunities : also return the per-play table (with residuals)

    The defaults are the settings used for the project's extra_bases.csv.
    """
    plays = []
    for year in SEASONS:
        df = pull_season(year)
        df["season"] = year
        plays.append(df)
    opps = find_opportunities(pd.concat(plays, ignore_index=True))

    if use_sprint_speed:
        opps = add_sprint_speed_decile(opps)

    if show_diagnostics:
        check_bucket_sizes(opps, BASE_BUCKETS)
        check_bucket_sizes(opps, BASE_BUCKETS + ["depth"])
        check_bucket_sizes(opps, BASE_BUCKETS + ["depth", "is_gap"])
        if use_sprint_speed:
            check_bucket_sizes(opps, BASE_BUCKETS + ["depth", "is_gap", "sprint_speed_decile"])
        if not pool_seasons:
            check_bucket_sizes(opps, ["season"] + BASE_BUCKETS)

    if bucket_cols is None:
        bucket_cols = BASE_BUCKETS + ["depth"] * use_depth + ["is_gap"] * use_gap \
            + ["sprint_speed_decile"] * use_sprint_speed
    print(f"Situation columns: {bucket_cols}")

    if pool_seasons:
        opps = compute_shrunk_expected_rate(opps, "took_extra_base", bucket_cols, m=shrinkage_m)
    else:
        opps = pd.concat(
            [compute_shrunk_expected_rate(g, "took_extra_base", bucket_cols, m=shrinkage_m)
             for _, g in opps.groupby("season")],
            ignore_index=True,
        )

    opps = compute_residuals(opps, "took_extra_base")
    scores = aggregate_team_season(opps, "team", "season", min_opportunities=min_opportunities)
    return (scores, opps) if return_opportunities else scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compute Extra Bases Taken.")
    ap.add_argument("--diagnostics", action="store_true", help="print bucket sizes first")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-gap", action="store_true")
    ap.add_argument("--no-sprint-speed", action="store_true")
    ap.add_argument("--by-season", action="store_true", help="separate expected rates for each season")
    args = ap.parse_args()

    scores = compute(
        use_depth=not args.no_depth,
        use_gap=not args.no_gap,
        use_sprint_speed=not args.no_sprint_speed,
        pool_seasons=not args.by_season,
        show_diagnostics=args.diagnostics,
    )

    is_default = not (args.no_depth or args.no_gap or args.no_sprint_speed or args.by_season)
    out_path = OUT_DIR / ("extra_bases.csv" if is_default else "extra_bases_experiment.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_path, index=False)
    print(f"\nDone. Saved {len(scores)} team-seasons to {out_path}")
    print(f"Seasons {scores['season'].min()}-{scores['season'].max()}, {scores['n_opportunities'].sum():,} chances in total")
    cols = ["team", "season", "raw_score", "n_opportunities"]
    print("\nBest 5 team-seasons:\n" + scores.nlargest(5, "raw_score")[cols].round(3).to_string(index=False))
    print("\nWorst 5 team-seasons:\n" + scores.nsmallest(5, "raw_score")[cols].round(3).to_string(index=False))
