"""
Compare our runner numbers to Baseball Savant's published baserunning leaderboard.

Savant's download (one row per runner, one file per season) goes in data/raw/savant/ as
base_running_YYYY.csv. We join on MLBAM id (Savant's entity_id) and compare, for each season
that both have:
    chances        our n_opportunities     vs Savant n_opp_xb
    attempts       our n_attempts          vs Savant n_att_xb
    thrown out     our n_thrown_out        vs Savant n_out
    value          our score vs Savant runner_runs (runs): correlation and rank correlation, for our
                   bases, flat runs (+0.25 / -0.70) and run expectancy (--values picks which runs versions)
and print the top of both lists side by side. If the speed-neutral hustle file exists
(extra_bases_runners_hustle.csv) it also compares the two attempt models directly: how many
attempts each model expected from a runner (Savant: est_rate_att_generic_runner x chances, the
sigmoid on runner time vs fielder time; ours: the shrunk bucket rate) and the attempts above
expected each produces.

Compare it against the speed-neutral version (the default output). Savant's stat doesn't
use the runner's own speed.

Input:  data/processed/extra_bases/extra_bases_runners.csv (postseason included; --regular-season
        uses variants/extra_bases_runners_regularseason.csv), data/raw/savant/base_running_YYYY.csv
Output: data/processed/extra_bases/savant_comparison/savant_comparison_YYYY.csv  (one row per runner in both)

Usage (from the repo root):
    python src/extra_bases/evaluation/compare_to_savant.py            # every season with a Savant file
    python src/extra_bases/evaluation/compare_to_savant.py 2025
    python src/extra_bases/evaluation/compare_to_savant.py 2025 --values flat     # or re24, or both (the default)
    python src/extra_bases/evaluation/compare_to_savant.py 2025 --min-chances 80
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_SRC = str(Path(__file__).resolve().parents[3])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data_processing.paths import EXTRA_BASES_PROCESSED_DIR as STAT_DIR, REPO_ROOT as REPO, SAVANT_DIR


def stat_dir(suffix, without_batter_for_3=False):
    """The default outputs are in extra_bases/, any other settings in extra_bases/variants/.
    The version that leaves out batter_for_3 lives in extra_bases/without_batter_for_3/."""
    root = STAT_DIR / "without_batter_for_3" if without_batter_for_3 else STAT_DIR
    return root / "variants" if suffix else root


def load_savant(year):
    path = SAVANT_DIR / f"base_running_{year}.csv"
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df.rename(columns={"entity_id": "mlbam_id", "entity_name": "savant_name"})


def rank_corr(a, b):
    """Spearman correlation (Pearson on ranks)."""
    return a.rank().corr(b.rank())


def compare(year, ours, min_chances=50):
    """Join our runner-season rows to Savant's for one season. Returns the joined table."""
    savant = load_savant(year)
    mine = ours[ours["season"] == year]
    joined = mine.merge(savant, on="mlbam_id", how="inner", suffixes=("", "_savant"))
    joined = joined.rename(columns={"n_opp_xb": "savant_chances", "n_att_xb": "savant_attempts",
                                    "n_out": "savant_thrown_out", "runner_runs": "savant_runner_runs"})
    return joined, len(mine), len(savant)


def report_attempt_models(both, suffix="", without_batter3=False):
    """Compare expected attempts and attempts above expected, ours (hustle, speed-neutral) vs Savant's."""
    path = stat_dir("_hustle" + suffix, without_batter3) / f"extra_bases_runners_hustle{suffix}.csv"
    if not path.exists():
        return
    hustle = pd.read_csv(path)
    hustle = hustle[hustle["season"] == both["season"].iloc[0]][["mlbam_id", "expected", "net_bases_above_expected"]]
    m = both[["mlbam_id", "savant_chances", "savant_attempts", "est_rate_att_generic_runner"]].merge(
        hustle, on="mlbam_id")
    sav_expected = m["est_rate_att_generic_runner"] * m["savant_chances"]
    sav_above = m["savant_attempts"] - sav_expected
    print(f"  attempt models (hustle, {len(m)} runners)")
    print(f"    expected attempts   ours {m['expected'].sum():7.0f}  Savant sigmoid {sav_expected.sum():7.0f}  "
          f"per-runner correlation {m['expected'].corr(sav_expected):.3f}")
    print(f"    attempts above expected: correlation {m['net_bases_above_expected'].corr(sav_above):.3f}, "
          f"rank correlation {rank_corr(m['net_bases_above_expected'], sav_above):.3f}")


# The versions of our score that can be compared with Savant's runner runs (all smooth odds, speed-neutral).
# Each is a file made by extra_bases_statcast.py:  flat = --runs --values flat,  re24 = --runs
VERSIONS = {
    "flat": ("Flat runs (+0.25 / -0.70)", "extra_bases_runners_runs_flat_smooth.csv"),
    "re24": ("Run expectancy", "extra_bases_runners_runs_smooth.csv"),
}


def add_run_versions(ours, which, suffix="", without_batter3=False):
    """Add a runs_<version> column to our runner table for each version in `which` (a list like ["flat", "re24"])."""
    for key in which:
        label, filename = VERSIONS[key]
        path = stat_dir("_runs", without_batter3) / filename.replace(".csv", suffix + ".csv")
        if not path.exists():
            print(f"{path.name} not found, so {label} is left out")
            continue
        runs = pd.read_csv(path)[["mlbam_id", "season", "runs_above_expected"]]
        runs = runs.rename(columns={"runs_above_expected": f"runs_{key}"})
        ours = ours.merge(runs, on=["mlbam_id", "season"], how="left")
        print(f"{label}: scores from {path.name}")
    return ours


def report(year, ours, min_chances=50, suffix="", without_batter3=False):
    joined, n_ours, n_savant = compare(year, ours, min_chances)
    print(f"\n===== {year} =====")
    print(f"Runners: ours {n_ours}, Savant {n_savant}, in both {len(joined)}")

    both = joined[joined["savant_chances"] >= min_chances]
    print(f"Runners with {min_chances}+ Savant chances in both: {len(both)}")

    print("\n  Totals for those runners")
    for label, mine, theirs in [
        ("chances", "n_opportunities", "savant_chances"),
        ("attempts", "n_attempts", "savant_attempts"),
        ("thrown out", "n_thrown_out", "savant_thrown_out"),
    ]:
        print(f"    {label:11s} ours {both[mine].sum():8.0f}  Savant {both[theirs].sum():8.0f}  "
              f"(runner-by-runner correlation {both[mine].corr(both[theirs]):.3f})")

    # which of our scores we have: bases always, plus each runs version that was loaded
    scores = {"bases": ("Bases", "net_bases_above_expected")}
    for key, (label, _) in VERSIONS.items():
        if f"runs_{key}" in both.columns and both[f"runs_{key}"].notna().all():
            scores[key] = (label, f"runs_{key}")
    savant = both["savant_runner_runs"]

    print(f"\n  How closely our scores match Savant's runner runs ({len(both)} runners)")
    print("    correlation: 1.0 = the two move together exactly")
    print("    rank correlation: 1.0 = both put the runners in the same order")
    print(f"    {'our score':28s} {'correlation':>12s} {'rank correlation':>17s}")
    for key, (label, col) in scores.items():
        shown = "Bases (a different unit)" if key == "bases" else label
        print(f"    {shown:28s} {both[col].corr(savant):12.3f} {rank_corr(both[col], savant):17.3f}")

    report_attempt_models(both, suffix, without_batter3)

    # one table row per runner: Savant's score and rank, then each of our run scores and ranks
    table = both[["name", "savant_chances", "savant_runner_runs"]].rename(
        columns={"savant_chances": "chances", "savant_runner_runs": "Savant runs"})
    runs_versions = [k for k in scores if k != "bases"]
    for key in runs_versions:                      # the run scores first ...
        table[f"{key} runs"] = both[scores[key][1]]
    table["Savant rank"] = table["Savant runs"].rank(ascending=False).astype(int)
    for key in runs_versions:                      # ... then the ranks, so each group sits together
        table[f"{key} rank"] = table[f"{key} runs"].rank(ascending=False).astype(int)
    print(f"\n  Ranks are out of the {len(table)} runners above. flat = flat runs, re24 = run expectancy.")
    print("\n  The 8 runners Savant rates highest, and where we rank them:")
    print(table.sort_values("Savant runs", ascending=False).head(8).round(2).to_string(index=False))
    for key in runs_versions:
        print(f"\n  The 8 runners our {scores[key][0]} rates highest, and where Savant ranks them:")
        print(table.sort_values(f"{key} runs", ascending=False).head(8).round(2).to_string(index=False))
    return joined


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare runner values to the Baseball Savant leaderboard.")
    ap.add_argument("years", nargs="*", type=int, help="seasons to compare (default: every Savant file we have)")
    ap.add_argument("--min-chances", type=int, default=50, help="minimum Savant chances to include a runner")
    ap.add_argument("--values", choices=["flat", "re24", "both"], default="both",
                    help="which run scores to compare: flat (+0.25 / -0.70 in every state), re24 (run expectancy "
                         "of the base-out state), or both (default)")
    ap.add_argument("--without-batter-for-3", action="store_true",
                    help="use the outputs that leave out batter_for_3 (the without_batter_for_3 folder)")
    ap.add_argument("--regular-season", action="store_true",
                    help="use the outputs that left playoff games out (the _regularseason files)")
    args = ap.parse_args()

    suffix = "_regularseason" if args.regular_season else ""
    runners_file = f"extra_bases_runners{suffix}.csv"
    ours = pd.read_csv(stat_dir(suffix, args.without_batter_for_3) / runners_file)
    which = ["flat", "re24"] if args.values == "both" else [args.values]
    ours = add_run_versions(ours, which, suffix, args.without_batter_for_3)
    available = sorted(int(p.stem.split("_")[-1]) for p in SAVANT_DIR.glob("base_running_*.csv"))
    years = args.years or available
    for year in years:
        if year not in set(ours["season"]):
            print(f"\n===== {year} =====\nNo {year} season in {runners_file} "
                  f"(our play-by-play covers {int(ours['season'].min())}-{int(ours['season'].max())}); skipping")
            continue
        joined = report(year, ours, args.min_chances, suffix, args.without_batter_for_3)
        (STAT_DIR / "savant_comparison").mkdir(exist_ok=True)
        path = STAT_DIR / "savant_comparison" / f"savant_comparison_{year}{suffix}.csv"
        joined.to_csv(path, index=False)
        print(f"\n  Saved {len(joined)} runners to {path}")
