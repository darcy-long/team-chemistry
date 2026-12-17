"""
The final model: the stat for every season, a saved model, predictions, and the recipe notes.
Run from the repo root, after setup_data.py:

    .venv/bin/python percentage-version/run_model.py                # show the saved results (reruns nothing)
    .venv/bin/python percentage-version/run_model.py scores         # the stat, every season, each predicted from the others
    .venv/bin/python percentage-version/run_model.py scores --speed adjust   # same, comparing each runner with runners of his own speed
    .venv/bin/python percentage-version/run_model.py scores --blowouts include   # same, with games decided by 7+ runs left in
    .venv/bin/python percentage-version/run_model.py train --seasons 2015-2025 --model data/processed/percentage_version/final_model.json
    .venv/bin/python percentage-version/run_model.py predict --seasons 2025 --model data/processed/percentage_version/final_model.json --out preds.csv
    .venv/bin/python percentage-version/run_model.py recipes --write   # refresh RECIPES.md from recipes.py

What goes in a bucket is in src/bucket_model/recipes.py. The experiments that chose it are in percentage-version/experiments/.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from bucket_model import final, model, recipes_doc, validate  # noqa: E402
from bucket_model.data import add_sprint_speed, load_plays  # noqa: E402
from bucket_model.recipes import STARTS  # noqa: E402

OUT_DIR = HERE.parent / "data" / "processed" / "percentage_version"


def season_range(text):
    """'2025' or '2015-2024'."""
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def chosen_seasons(plays, seasons):
    rows = plays[plays["season"].isin(seasons)] if seasons else plays
    if rows.empty:
        raise SystemExit("No chances in those seasons.")
    return rows


def print_summary(table, y, p, args, out_dir):
    """What `scores` prints: what was scored, how close the percentages are, and where the files went."""
    first, last = table["season"].min(), table["season"].max()
    missing = sorted(set(range(first, last + 1)) - set(table["season"]))
    skipped = f" (no {', '.join(map(str, missing))})" if missing else ""
    print(f"""
EXTRA BASE ATTEMPTS ABOVE EXPECTED: scores finished

  Seasons           {first}-{last}{skipped}
  Chances           {len(table):,}
  Runner speed      {"adjusted" if args.speed == "adjust" else "not adjusted"}
  Blowouts          {"included" if args.blowouts == "include" else "left out"}

HOW GOOD ARE THE PERCENTAGES?  (each season predicted from the others)

  Log loss          {validate.log_loss(y, p).mean():.4f}       lower is better
  Brier score       {validate.brier(y, p).mean():.4f}       lower is better
  Calibration gap   {validate.calibration_gap(y, p) * 100:.1f} points   how far predicted is from actual

SAVED TO {out_dir.relative_to(HERE.parent)}/

  scores_by_play.csv     one row per chance
  team_seasons.csv       one row per team and season
  runner_seasons.csv     one row per runner and season
""")


def show_results():
    """What a bare `run_model.py` prints: the saved standard results and where to look. Reads files only; nothing is rerun."""
    folder = OUT_DIR / "scores"
    if not (folder / "team_seasons.csv").exists():
        raise SystemExit("No saved results yet. Run: .venv/bin/python percentage-version/run_model.py scores")
    teams = pd.read_csv(folder / "team_seasons.csv")
    latest = teams["season"].max()
    year = teams[teams["season"] == latest].sort_values("score_per_chance", ascending=False)
    print(f"""
EXTRA BASE ATTEMPTS ABOVE EXPECTED: saved results

  Seasons           {teams["season"].min()}-{latest} ({teams["season"].nunique()} seasons)
  Chances           {teams["chances"].sum():,}""")

    by_play = folder / "scores_by_play.csv"   # not in git, so a fresh copy of the repo will not have it
    if by_play.exists():
        d = pd.read_csv(by_play, usecols=["took_extra_base", "expected"])
        y, p = d["took_extra_base"], d["expected"]
        print(f"""  Log loss          {validate.log_loss(y, p).mean():.4f}   (lower is better)
  Calibration gap   {validate.calibration_gap(y, p) * 100:.1f} points (predicted vs actual)""")

    print(f"\nTEAMS IN {latest}: extra times going per 100 chances, compared with a typical runner")
    for title, rows in (("Goes most", year.head(5)), ("Goes least", year.tail(5)[::-1])):
        print(f"\n  {title}")
        for row in rows.itertuples():
            print(f"    {row.team:<5}{100 * row.score_per_chance:+.1f}")

    shown = folder.relative_to(HERE.parent)
    print(f"""
VIEW MORE
  All teams         {shown}/team_seasons.csv
  All runners       {shown}/runner_seasons.csv
  Try a play        open percentage-version/site/calculator.html

OTHER COMMANDS      scores (rerun the model), train, predict, recipes   (add --help for details)
""")


def main():
    parser = argparse.ArgumentParser(description="The final model.")
    parser.add_argument("command", nargs="?", default="results", choices=["results", "scores", "train", "predict", "recipes"],
                        help="results (default): show the saved results; scores: rerun the stat for every season; train: fit and "
                             "save a model; predict: use a saved model; recipes: print what goes in each bucket")
    parser.add_argument("--seasons", type=season_range, help="train / predict: e.g. 2025 or 2015-2024")
    parser.add_argument("--model", help="train / predict: the model file (JSON)")
    parser.add_argument("--out", help="predict: save the predictions to this CSV")
    parser.add_argument("--speed", choices=["ignore", "adjust"], default="ignore",
                        help="scores: ignore = runner speed not used, so fast runners get credit for it (the standard stat); "
                             "adjust = sprint speed in the buckets, so each runner is compared with runners of his own speed "
                             "(saved to scores_ownspeed/, the standard files are not touched)")
    parser.add_argument("--blowouts", choices=["drop", "include"], default="drop",
                        help="scores: drop = leave out low-leverage chances in games decided by 7+ runs (the standard); include = "
                             "all chances (needs `setup_data.py --include-blowouts` first; saved to scores_with_blowouts/)")
    parser.add_argument("--write", action="store_true", help="recipes: update RECIPES.md")
    args = parser.parse_args()
    if (args.speed != "ignore" or args.blowouts != "drop") and args.command != "scores":
        parser.error("--speed and --blowouts only apply to scores")
    if args.command in ("train", "predict") and not args.model:
        parser.error(f"{args.command} needs --model FILE")

    if args.command == "recipes":
        path = HERE / "RECIPES.md"
        if args.write:
            path.write_text(recipes_doc.update(path.read_text()))
            print(f"Updated the recipe lists and table in {path}")
        else:
            print("\n".join(recipes_doc.table_lines()))
            for kind in STARTS:
                print(f"\n{kind}\n" + "\n".join(recipes_doc.recipe_lines(kind)))
        return

    if args.command == "results":
        show_results()
        return

    plays = load_plays(include_blowouts=args.blowouts == "include")
    if args.command == "scores":
        out_dir = OUT_DIR / ("scores" + ("_ownspeed" if args.speed == "adjust" else "") + ("_with_blowouts" if args.blowouts == "include" else ""))
        if args.speed == "adjust":
            plays = add_sprint_speed(plays)
        table = final.final_scores(plays, out_dir, speed=args.speed)
        y, p = table["took_extra_base"], table["expected"]
        print_summary(table, y, p, args, out_dir)
    elif args.command == "train":
        rows = chosen_seasons(plays, args.seasons)
        model.save(model.train(rows, STARTS), args.model)
        print(f"Trained on {len(rows):,} chances ({rows['season'].min()}-{rows['season'].max()}), saved to {args.model}")
    else:
        rows = chosen_seasons(plays, args.seasons)
        p = model.predict(model.load(args.model), rows)
        y = rows["took_extra_base"]
        print(f"{len(rows):,} chances: log loss {validate.log_loss(y, p).mean():.4f}, Brier {validate.brier(y, p).mean():.4f}, "
              f"calibration gap {validate.calibration_gap(y, p) * 100:.1f} points")
        print("This is only a fair test if the model was not trained or chosen using these seasons.")
        if args.out:
            keep = ["season", "gid", "opportunity_type", "runner_id", "team", "took_extra_base"]
            rows[keep].assign(p_go=p).to_csv(args.out, index=False)
            print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
