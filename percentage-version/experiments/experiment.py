"""
The bucket experiments: tables and tests used to decide the recipes. See DECISIONS.md for what was tried and found.
Nothing here changes buckets.py, the pages or any saved data.

From the repo root (after setup_data.py has been run once):

    .venv/bin/python percentage-version/experiments/experiment.py                    # start + each change, all play types
    .venv/bin/python percentage-version/experiments/experiment.py --kind 3rd_on_fly  # every number for one play type
    .venv/bin/python percentage-version/experiments/experiment.py combos             # best 2-3 changes combined
    .venv/bin/python percentage-version/experiments/experiment.py tune               # cut points etc, one at a time, without 2025
    .venv/bin/python percentage-version/experiments/experiment.py holdout            # choose without 2025, score on 2025
    .venv/bin/python percentage-version/experiments/experiment.py final             # the final recipes on 2025, once
    .venv/bin/python percentage-version/experiments/experiment.py reliability        # do scores repeat year to year

To try an idea, edit src/bucket_model/recipes.py. The earlier exploratory scripts are in legacy/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bucket_model import experiments  # noqa: E402
from bucket_model.data import load_plays  # noqa: E402
from bucket_model.recipes import STARTS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Bucket experiments.")
    parser.add_argument("command", nargs="?", default="tables", choices=["tables", "combos", "tune", "holdout", "final", "reliability"])
    parser.add_argument("--kind", choices=list(STARTS), help="one play type (tables, combos, tune)")
    parser.add_argument("--test-season", type=int, default=2025, help="tune / holdout: the season kept out")
    args = parser.parse_args()
    if args.kind and args.command not in ("tables", "combos", "tune"):
        parser.error(f"--kind does not apply to {args.command}")

    plays = load_plays(with_fielder_group=True)
    kinds = [args.kind] if args.kind else list(STARTS)
    if args.command == "combos":
        experiments.combos(plays, kinds)
    elif args.command == "tune":
        experiments.tune(plays, kinds, args.test_season)
    elif args.command == "holdout":
        experiments.holdout(plays, list(STARTS), args.test_season)
    elif args.command == "final":
        experiments.final_check(plays, args.test_season)
    elif args.command == "reliability":
        experiments.repeatability(plays)
    else:
        print(f"{len(plays):,} chances, {plays['season'].min()}-{plays['season'].max()}. "
              "Each season is predicted from the others. Lower log loss / Brier / gap = closer to what happened.")
        experiments.starting_table(plays, kinds)
        if args.kind:
            experiments.detail(plays, args.kind)
        else:
            experiments.change_grid(plays, kinds)


if __name__ == "__main__":
    main()
