---
name: extra-bases-taken
description: Work on the Extra Bases Taken baserunning stat in this repo. Use when running the pipeline or model, changing or experimenting with a play-type recipe, rebuilding the HTML site, reading runner, team or outfielder scores, or explaining how the stat is built. Not for the archived Hustle Index, DEG or smooth-model code unless the user asks for it.
---

# Extra Bases Taken

The stat: the chance a typical runner goes for the extra base given the ball that was hit. A play's score is `went (0/1) - chance`. Being thrown out counts as going, so it measures aggressiveness, not success.

**First read `TRANSFER.md` at the repo root** for background, status, known issues and next steps.

## Which model
Use the bucket model (`src/bucket_model/` + `percentage-version/`). "Percentage version" and "bucket model" are the same thing. The smooth model in `src/archive/extra_bases_smooth/` is archived: use it only when asked, and never mix its numbers with bucket numbers.

## Running it
From the repo root with `.venv/bin/python`. All commands and options: `percentage-version/README.md`. Data setup: `percentage-version/DATA.md`.
- `percentage-version/run_model.py`: show saved results (reruns nothing)
- `percentage-version/setup_data.py`, then `percentage-version/run_model.py scores`: rebuild and rescore

## How to experiment
Experiments are separate from the final model. Run `setup_data.py` once first.

1. State the baseball reason for the idea before testing it.
2. Check `percentage-version/experiments/DECISIONS.md` (especially section 5) so you do not retry a rejected idea.
3. Add the idea to `CHANGES` or the tune options in `src/bucket_model/recipes.py`. Leave `STARTS` (the final recipes) alone. Example:
   `"no zone, add gap": lambda r: r.drop("zone").add("fielder_dist", GAP),`
4. Run `percentage-version/experiments/experiment.py`:

| Command | Shows |
|---|---|
| (none) | each change against the start, all play types |
| `--kind 3rd_on_fly` | every number for one play type |
| `combos` | best 2-3 changes together |
| `tune` | cut points one at a time, without 2025 |
| `holdout` | choose without 2025, score on 2025 |
| `reliability` | whether scores repeat the next season |
| `final` | final recipes on 2025 |

5. Judge on more than log loss: Brier score, calibration gap, the seasons better, and whether rankings change. Tiny differences (about 0.0002) mean nothing.
6. Report the numbers and let the user choose. Do not adopt a recipe on your own.
7. Log the result, adopted or not, in `DECISIONS.md`.

What may go in a recipe: only things known without knowing the runner's choice. Nothing about the runner's identity or the fielder's arm. Sprint speed is left out of the standard stat; `run_model.py scores --speed adjust` is the option that adds it.

## Adopting a change
Only when the user decides to:
1. Edit `STARTS` in `src/bucket_model/recipes.py`.
2. `setup_data.py`, then `run_model.py scores`.
3. `run_model.py recipes --write` (the recipe lists in `RECIPES.md` are generated; do not hand-edit them).
4. Run all checks below.
5. Update numbers quoted by hand: `README.md`, `TRANSFER.md`, `percentage-version/experiments/DECISIONS.md`.

## Fielding side
Exploratory, not a finished stat: see `percentage-version/experiments/defense/README.md`. Report runners held and thrown out separately, and compare outfielders within position.

## Checks
- `.venv/bin/python -m pytest`
- `percentage-version/test_zones.py` and `percentage-version/test_model_js.py` (need `node`; page numbers must match Python)

## Rules
- Report only out-of-sample scores.
- 2025 has been seen before, so it is not an untouched test. Do not describe it as one. 2026 was the first untouched test.
- Standard seasons are set only in `src/data_processing/seasons.py`. Test a newer season with `percentage-version/test_new_season.py <year>` (meant to be run once per untouched season: ask the user first); do not add it to that list unless the user decides to fold it in.
- Leave 95% ranges out of write-ups.
- When giving results, state the limits: recipes and shrinkage were chosen on these seasons, location includes some outfielder play, hang time ignores air drag.
- Do not modify `src/archive/` or Hustle Index / DEG code unless asked.
- Do not commit raw or large data (see `.gitignore`).

## Where to look
- Play-type logic: `percentage-version/RECIPES.md`
- What was tried and why: `percentage-version/experiments/DECISIONS.md`
- Run options and site: `percentage-version/README.md`
- Project overview: `README.md`
