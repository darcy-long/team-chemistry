# Percentage version of Extra Bases Taken

The question: what is the chance a typical runner goes for the extra base, given the ball that was hit?
A play's score is then `went (0 or 1) - that chance`. Every chance is sorted into a **bucket** of similar plays; a bucket's
rate is pulled toward the plays in the same zone and throw distance, so small buckets are not noisy.

## Run it

From the repo root, with the project environment set up (`TRANSFER.md`, section 4). **First get the data: see [`DATA.md`](DATA.md).**

```bash
.venv/bin/python percentage-version/setup_data.py      # builds the chances, the bucket table, the final model and the pages' data
.venv/bin/python percentage-version/run_model.py scores   # the final stat, every season, each predicted from the others
```

| Command | What it does |
|---|---|
| `setup_data.py` | the chances (with zones and expected percentages), `bucket_table.csv`, `final_model.json` and `site/data.js` |
| `build_pages.py` | only remakes `site/data.js` from the saved bucket table, model and `opportunities_bucketed.csv` (run `setup_data.py` first) |
| `run_model.py` | shows the saved results and where to find them; reruns nothing |
| `run_model.py scores` | per-play, team-season and runner-season files in `data/processed/percentage_version/scores/` |
| `run_model.py scores --speed adjust` | same, with runner sprint speed in the buckets (3 groups), so each runner is compared with runners of his own speed. Default `--speed ignore` leaves speed out, so fast runners get credit for it. Saved to `scores_ownspeed/` |
| `setup_data.py --include-blowouts`, then `run_model.py scores --blowouts include` | the same stat with games decided by 7+ runs left in (default `--blowouts drop`). Built into `with_blowouts/`, saved to `scores_with_blowouts/`. The two flags combine. Standard files and pages are never touched |
| `run_model.py train --seasons 2015-2024 --model FILE` | fit the recipes on those seasons and save them |
| `run_model.py predict --seasons 2025 --model FILE --out preds.csv` | predict seasons already in the standard data with a saved model (only a fair test on seasons it was not fitted on) |
| `test_new_season.py 2026` | score a newer season with recipes fitted on the standard seasons; nothing is combined |
| `correlations.py` | prints how team offense and defense scores go with winning (r), over 2015-2025 |
| `run_model.py recipes --write` | refresh the recipe lists in `RECIPES.md` from the code |
| `.venv/bin/python -m pytest` | unit tests |
| `test_zones.py`, `test_model_js.py` | check that the pages' zone rules and percentages match the Python (need `node`) |

## What goes in a bucket

The recipes are in `src/bucket_model/recipes.py` (`STARTS`), one per play type. [`RECIPES.md`](RECIPES.md) explains each
(the decision, the baseball reasons, the recipe), and its recipe lists are written from the code. `buckets.py` holds what
they are built on (the zones and how the field is cut) and the steps `setup_data.py` calls. How the recipes were chosen
and tested is logged in [`experiments/DECISIONS.md`](experiments/DECISIONS.md).

## The HTML pages

`site/` holds three pages (`calculator.html`, `field.html`, `simulator.html`). They contain no data: they
read `site/data.js` (made by `build_pages.py` from `bucket_table.csv`, `final_model.json` and the plays), `site/zones.js`
and `site/model.js`, which sit beside them. To change what they show, edit a recipe in `recipes.py` (or the zones in
`buckets.py`) and run `setup_data.py`; then reload the page. To share them, send the whole `site/` folder (open
`calculator.html` by double-click; no server needed).

- The calculator and simulator give the same percentages as `src/bucket_model` (checked on 6,000 plays by `test_model_js.py`).
  They need an exit velocity and a launch angle, because the recipes use exit velocity and hang time.
- The field map shows observed rates by zone and throw group (not the smoothed model), using each play type's throw groups.
- If a recipe has no fixed `fallback` bucket, `build_pages.py` stops with a message (the pages need one).

## Experiments

Everything used to decide the recipes is in [`experiments/`](experiments/), kept apart from the final model:
`experiments/experiment.py` (tables, `tune`, `holdout`, `combos`, `reliability`) and `experiments/legacy/` (the original
bucket definitions and the earlier exploratory scripts, which run on their own copy of the data in
`data/processed/percentage_version/legacy/`). Experiments never change the pages or the final model.

## Where the code is

| File | Holds |
|---|---|
| `src/bucket_model/recipes.py` | **edit this**: the recipe for each play type, and the settings the experiments try |
| `src/bucket_model/model.py` | `train`, `predict`, `save`, `load` (counting, shrinkage, bucket labels) |
| `src/bucket_model/table.py` | the bucket table |
| `src/bucket_model/final.py` | the final stat for every season |
| `src/bucket_model/validate.py` | out-of-sample scoring, uncertainty ranges, reliability |
| `src/bucket_model/data.py` | loads the chances and adds the columns recipes use (hang time, outs group, wide zone) |
| `src/bucket_model/experiments.py`, `recipes_doc.py` | the experiment tables, and the recipe lists for `RECIPES.md` |
| `percentage-version/buckets.py`, `setup_data.py`, `run_model.py`, `build_pages.py` | the pipeline |

The earlier smooth model (`src/archive/extra_bases_smooth/smooth_model.py`) has its own `train` / `predict`.

## How the numbers are made

- **Out of sample:** each season is predicted from the other seasons. Cut points are learned from training plays only.
- **No runner identity or arm information** in the expected chance, so a score is relative to a typical runner. Runner speed is left out by default and can be added with `--speed adjust`.

## What these do not show (say this in any write-up)

- **Blowouts are left out.** Chances where either team led by more than 6 runs (`MAX_MARGIN` in `setup_data.py`, 6.1% of
  chances) are dropped, so the counts, go rates and scores here are without them. The recipes were first chosen with
  blowouts in; the tuning, holdout, combination and reliability experiments were rerun without them and the recipes still
  hold (numbers in `experiments/DECISIONS.md`, section 4). Most other log losses in
  `DECISIONS.md` are from before the filter. To see the stat with every
  chance in, use `--blowouts include` (see the command table above).
- **2025 is not an untouched season** (seen earlier in the project). 2026 was scored once as a test; see `experiments/DECISIONS.md`, section 7.
- **The recipes and the shrinkage amount were chosen on these seasons**, so their scores here are flattering.
- **A lower error is not proof of a better stat.** Check reliability and whether rankings change.
- **Location is where the ball was fielded**, so it includes some of the outfielder's play. **Hang time** ignores air drag.
- A stretch that works is recorded as the bigger hit, so any double counts as "went for 2", close or not.
