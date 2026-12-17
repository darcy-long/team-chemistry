# TRANSFER.md: Extra Base Attempts Above Expected

Handoff notes for whoever picks up this project next (and for an AI assistant helping them).
Scope: the **Extra Base Attempts Above Expected** stat. The earlier Hustle Index / team chemistry work and smooth model are archived in `src/archive/` (see Sections 1–2).


## 1. What this project does and why

**The stat.** **Extra Base Attempts Above Expected** is a standalone baserunning statistic. Given a ball in play with a runner who could take an extra base (six play types, e.g. runner on 1st on a single), the model gives the chance a typical runner *goes* for it. A play's score is `went (0 or 1) − that chance`. Being thrown out counts as going, because the stat measures aggressiveness, not success. Team and runner scores are averages of these play scores per season.

**How this pivoted from team chemistry (why the repo is named `team-chemistry`).** The project originally began as an attempt to measure *team chemistry* via a composite "Hustle Index" of discretionary, selfless plays (taking extra bases, playing hard in blowouts) to test whether chemistry predicts a team outperforming its expected win-loss record. On October 29, after talking with Dr. Dahbura, the project pivoted to building Extra Base Attempts Above Expected as its own baserunning stat instead, for two main reasons:
1. **Confounding with team philosophy:** Team-level extra-base scores heavily reflect an organization's baserunning philosophy and coaching style rather than season-to-season player effort or chemistry (for example, Houston is below average in 7 of 10 seasons and Colorado is above average in 8 of 10, with a team year-to-year correlation of 0.47—which looks like organizational style, not clubhouse chemistry).
2. **Missing fine-grained hustle data for other indicators:** Other hustle/chemistry indicator ideas lacked the precise tracking data needed to measure effort cleanly—for example, play-by-play **time to first base on every play** (including routine groundouts) to distinguish players who genuinely hustle out of the box from players being lazy, rather than only having season-level sprint speed averages or outcome-based play-by-play.

**Data.** Retrosheet play-by-play joined to Statcast ball-in-play data, seasons 2015–2025 (no 2020), **370,935 chances** after dropping blowouts (games with a score margin > 6 runs, 6.1% of chances).

## 2. Status

- **Current / active model:** the bucket (percentage) version in `src/bucket_model/` and `percentage-version/`. Includes optional flags in `run_model.py scores` for speed adjustment (`--speed adjust`, 3 sprint-speed groups) and keeping blowouts (`--blowouts include`).
- **Exploratory fielding side (not a finished stat):** see [`percentage-version/experiments/defense/README.md`](percentage-version/experiments/defense/README.md).
- **Archived (not used by active code):**
  - Earlier smooth gradient-boosted model with run values and Baseball Savant comparisons: `src/archive/extra_bases_smooth/` (outputs in `data/processed/extra_bases/`).
  - Earlier team chemistry / Hustle Index and Defensive Effort Gap (DEG): `src/archive/hustle_index/`, `src/data_processing/hustle_index/` (outputs in `data/processed/hustle_index/`).

## 3. Repository map

| Path | What it is |
|---|---|
| `src/bucket_model/` | the model itself (recipes, train/predict, scores, validation) |
| `percentage-version/` | what runs it and reports on it: scripts, HTML pages and experiments ("percentage version" = bucket model) |
| `src/data_processing/` | downloads and joins the data |
| `src/archive/` | earlier work, not used |
| `tests/` | pytest tests |
| `data/` | raw and processed data |

## 4. Setup and data

Python 3.10+, about 1.5 GB of disk, no API keys.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/data_processing/pull_all.py     # downloads everything; slow but resumable
```

Raw downloads and large play-level files are gitignored and rebuilt by these scripts. Small final outputs (the saved model,
bucket tables, team and runner scores, site data) are meant to be committed. Details: [`percentage-version/DATA.md`](percentage-version/DATA.md).


## 5. Reproducing the key results

```bash
.venv/bin/python percentage-version/setup_data.py          # chances, buckets, model, site data
.venv/bin/python percentage-version/run_model.py scores    # the stat, each season predicted from the others
.venv/bin/python -m pytest                                 # tests
```

You should get:

- 370,935 chances
- log loss 0.3481
- 2025, fitted on 2015-2024: 0.3392 against 0.3499 for the starting buckets
- season-to-season correlation: runners 0.64 (40+ chances), teams 0.47
- correlation with sprint speed: 0.69, or 0.27 with `--speed adjust`

**2026 test.** `.venv/bin/python percentage-version/test_new_season.py 2026` fits on 2015-2025 and scores 2026 separately
(log loss 0.3362 against 0.3494). Details: `DECISIONS.md`, section 7. To fold a season into the stat, add the year to
`src/data_processing/seasons.py`, rebuild, and update the quoted numbers.

All other commands: [`percentage-version/README.md`](percentage-version/README.md).

## 6. Design decisions (brief)

**For the nitty-gritty of every bucket and design decision (what was tried, the numbers, what was kept and why), see
[`percentage-version/experiments/DECISIONS.md`](percentage-version/experiments/DECISIONS.md).**

**Think of it from the baseball side first.** Picture the runner and the third-base coach: how many outs, where the ball
went, how long the throw is, how hard it was hit and how long it hung up. A bucket should group plays where that decision
looks the same, so a variable belongs only if it would change what a runner or coach does, not just because it lowers the error.

- Recipes per play type, with the baseball reasoning: [`percentage-version/RECIPES.md`](percentage-version/RECIPES.md) (recipe lists auto-synced from `src/bucket_model/recipes.py`).
- Archived smooth model: [`src/archive/extra_bases_smooth/README.md`](src/archive/extra_bases_smooth/README.md).

## 7. What did not work

DECISIONS.md section 5 lists what did not work.

## 8. Known issues and limits

- The score measures aggressiveness (going, including being thrown out), not success, and team scores may reflect coaching/organizational philosophy as well as runners.
- Blowouts (>6-run margin, 6.1% of chances) are dropped by default (`--blowouts include` restores them); ~1% of runners without sprint speed are dropped in `--speed adjust` only.
- Location is where the ball was fielded, so it includes some of the fielder's play; fielder positioning/shifts are not in the data; hang time ignores air drag.
- Runner speed, arm, and inning are left out of the default model on purpose.
- A successful stretch is recorded as the bigger hit, so any double counts as "went for 2", close or not.
- Raw and large intermediate data (`data/raw/`, `plays_statcast/`, play-level CSVs) are gitignored and must be built via [`percentage-version/DATA.md`](percentage-version/DATA.md).


## 9. Future steps

- **Finish the individual outfielder stat:** the prototype (`outfielder_scores.py`) exists as a prelimiary look, but a fielder's score repeats only weakly year to year (about 0.2) so could potentially be improved upon. Still open: converting to run values. Shifts and starting depth are not in the data.
- **If revisiting hustle/team chemistry later:** would require finer tracking data (e.g. play-by-play time to first base on routine groundouts) and a way to separate player effort from organizational philosophies, or an awknowldegemtn that there will be potential overlap.


## 10. Working with an AI assistant

A skill for Claude Code (`.claude/skills/extra-bases-taken/`) and Codex (`.agents/skills/extra-bases-taken/`) holds the
day-to-day rules. Keep the two copies identical.
