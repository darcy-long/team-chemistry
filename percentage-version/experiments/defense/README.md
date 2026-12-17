# Fielding side (initial look, not a finished stat)

**Build the data first.** These scripts read files that are not in git, so they do not run on a fresh clone. Run
`src/data_processing/pull_all.py`, then `percentage-version/setup_data.py` and `percentage-version/run_model.py scores`.

The same plays can be read from the defense's side. A runner who stays put, or is thrown out, is a point for the team that was
fielding. `percentage-version/experiments/defense/team_defense_scores.py` credits each play to the fielding team (the other team in the game) with
the sign flipped, so a positive score means runners went *less* often than a typical runner would against that defense. It also
reports the share of runners who went and were thrown out. It reads the finished scores, runs in about a second, and writes
per-season files to `data/processed/percentage_version/scores/` (`team_defense_seasons.csv`, and `_road.csv`).

- **Every game and road games only.** Both are shown. Road-only takes out each team's own ballpark (walls and dimensions): Boston
  is +1.7 per 100 chances in all games and +1.1 on the road, Texas +0.9 and +1.8, Pittsburgh is last either way (-1.2 and -1.6).
- **Not adjusted for runner speed**, and the score is runners held, not runs saved.
- It is a team-level look only, and it is kept separate from the baserunning stat, which stays offensive.

**Individual outfielders (first prototype).** Statcast carries the three outfielders' IDs on every ball in play (`fielder_7`,
`fielder_8`, `fielder_9`) and `hit_location` says who fielded it, so a chance can be credited to a named outfielder.
`percentage-version/experiments/defense/outfielder_scores.py` does this as a separate, read-only experiment (it uses none of the
bucket code and changes nothing in the stat): `.venv/bin/python percentage-version/experiments/defense/outfielder_scores.py`.
It scores **runners held** (runners who stayed put, against the standard expected chance, with no runner-speed adjustment) and **thrown out vs expected** (runners thrown out,
against the expected rate) separately, per outfielder-season and career, shrunk toward zero for small samples, and writes
`data/processed/percentage_version/defense/`.
First numbers (2015-2025, 88% of chances have a named outfielder, 1,022 outfielders): the career leaders in runners held with 150+
chances include Wilyer Abreu, Adolis Garcia, Ramon Laureano and Daulton Varsho, and the bottom includes Ben Revere and Coco Crisp,
which is the right direction. A fielder's score repeats weakly year to year (about 0.2), so treat it as a first look, not a
finished stat.
Results are also given **by position** (`outfielder_career_by_position.csv`), comparing left fielders with left fielders and so
on. This matters: on balls fielded in center, runners go about 1.1 more per 100 than expected, so the all-positions list is
harder on center fielders. Use the by-position tables to compare players.
Known limits: shifts and starting depth are not in the data, so positioning is credited to the player; infield-fielded balls have
no outfielder; an outfielder's score is mixed with his team's catcher and infield. No runner-speed adjustment is used by default (`--speed adjust` is an option and changes little).

## Test details

`experiments/defense/` (`team_defense_scores.py`, `outfielder_scores.py`, `fielders.py`; tests in `tests/defense/`). Read-only: they use
the finished scores and chances and Statcast's `fielder_7/8/9` + `hit_location`, and change nothing in `src/bucket_model` or the pages.
Outfielder score per chance: runners held = expected chance of going - went (standard buckets, no runner-speed adjustment; `--speed adjust` is available and gives almost the same results); thrown out vs expected = thrown out - expected thrown out
(not speed-adjusted). Averaged per outfielder and shrunk toward 0 as if he had 40 extra average chances.
Result (2015-2025): 88.2% of 370,763 chances have a named outfielder; 1,022 outfielders. Repeatability, a fielder's score against his
next season's (40+ chances both years): runners held 0.21, thrown out vs expected 0.19 (1,062 pairs). Leaders and trailers are plausible arms (Abreu, Garcia,
Laureano, Varsho; Revere, Crisp). Weak repeatability means single-season scores are noisy; positioning (shifts, depth) is credited to the player.

Added by position (LF / CF / RF from `hit_location`): each score minus that position's average, then shrunk
(`outfielder_career_by_position.csv`). Position averages of runners held per 100 before centering: LF +0.22, CF -1.14, RF +0.37, so
comparing across positions penalizes center fielders. Repeatability by position was not measured.
