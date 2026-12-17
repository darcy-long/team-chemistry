# Extra Base Attempts Above Expected

**Name:** Darcy Long  |  **Date:** Fall 2026

A baserunning stat. When a runner has a chance to take an extra base, the model gives the chance a *typical* runner would go
for it, given the ball that was hit. A play's score is `went (1 or 0) - that chance`, averaged per runner or team. Being
thrown out counts as going, because the stat measures aggressiveness, not success.

## Repo setup

| Folder | What is in it |
|---|---|
| `src/bucket_model/` | the model: recipes, training, scoring and checks |
| `percentage-version/` | what runs the model and reports on it: scripts, web pages and experiments ("percentage version" means the bucket model) |
| `src/data_processing/` | downloads and joins the data |
| `src/archive/` | earlier work, not used by the current stat |
| `tests/` | tests for the code |
| `data/` | raw and processed data (large files are not in git) |

## The earlier team chemistry work

The repo is named `team-chemistry` because the project began by asking whether team chemistry could be measured, and whether
it predicts a team beating its expected win-loss record. The plan was a "Hustle Index" built from selfless, discretionary
plays, such as taking the extra base or playing hard in a blowout. Extra Base Attempts Above Expected was one of its first indicators.

On October 29, after talking with Dr. Dahbura, the project moved to Extra Base Attempts Above Expected as its own stat, for two reasons:

- **Team scores looked like style, not effort.** They reflect an organization's baserunning approach and coaching.
- **The data for other hustle plays was too coarse.** For example, there is no time to first base for every play.

That work is kept for reference in `src/archive/` (the Hustle Index, the Defensive Effort Gap and an earlier version of this
stat). See [`src/archive/README.md`](src/archive/README.md).

## Results

370,935 chances, 2015-2025 (no 2020), each season predicted from the others.

| Check | Result |
|---|---|
| Log loss (lower is better) | 0.3481 |
| 2026, fitted on 2015-2025 | 0.3362, against 0.3494 for the starting buckets |
| Runner score, one season to the next (correlation) | 0.64 |
| Team score, one season to the next (correlation) | 0.47 |

## Try it

- **No setup:** open `percentage-version/site/calculator.html`.
- **See the saved results** (after installing):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python percentage-version/run_model.py
```

To rebuild everything from the raw data or for anyone continuing the project, see [`TRANSFER.md`](TRANSFER.md), section 4.

## Where to read more

| File | What it covers |
|---|---|
| [`TRANSFER.md`](TRANSFER.md) | taking over the project: history, setup, known issues, next steps |
| [`percentage-version/README.md`](percentage-version/README.md) | every command and where the code is |
| [`percentage-version/RECIPES.md`](percentage-version/RECIPES.md) | the baseball logic for each play |
| [`percentage-version/experiments/DECISIONS.md`](percentage-version/experiments/DECISIONS.md) | what was tested and chosen |
| [`percentage-version/DATA.md`](percentage-version/DATA.md) | getting the data |
| [`percentage-version/experiments/defense/README.md`](percentage-version/experiments/defense/README.md) | the early fielding-side look |

## Data and acknowledgments

Retrosheet, Statcast (via `pybaseball`), Statcast sprint speed and the Chadwick Bureau Register. Thanks to Dr. Dahbura.

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may
> contact Retrosheet at www.retrosheet.org.

Compare: [Savant Extra Bases Taken Run Value](https://baseballsavant.mlb.com/leaderboard/baserunning).
