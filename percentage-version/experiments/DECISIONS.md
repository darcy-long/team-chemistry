# Extra Bases Taken: main decisions

The baseball reasons for each play type are in [`../RECIPES.md`](../RECIPES.md). Log loss is the main score (lower is better).

## 1. The stat

For each chance to take an extra base, estimate how often a typical runner would go, given the ball that was hit. The play's
score is `went (1 or 0) - that chance`. Getting thrown out counts as going, so this measures aggressiveness, not success.

Runner speed, the fielder's arm, score and inning are left out of the buckets.

## 2. Current model

| setting | value |
|---|---|
| buckets | outs, hit type, field zone, throw distance, exit velocity (95 mph; not on 3rd on fly), hang time |
| throw distance groups | 3 for 2nd on single and 1st on double, 5 for 1st on single and batter for 3, 7 for 3rd on fly and batter for 2 |
| small buckets | pulled toward the same zone and throw distance, as if it had 5 more plays |
| throw distance edges | average of two tables, cuts moved -5 and +5 ft |
| blowouts | left out (more than 6 runs apart) |
| data | 370,935 chances, 2015-2025 without 2020 |
| log loss | 0.3481, each season predicted from the others |

## 3. How changes were judged

Buckets have to make sense as baseball, not only as numbers. Each variable needed a baseball reason before it was tried.
Every season is predicted from the other seasons, and tuning used 2015-2024 only. The code only reports numbers; choices were
made by hand. The lowest log loss did not automatically win: tiny gains can be luck, and a variable can lower error by
soaking up the runner's own skill.

## 4. Key decisions

Numbers in this section other than the blowout one are from before blowouts were dropped.

**Start from the original buckets.** Outs, hit type, zone and 5 throw groups scored 0.3599, against 0.5559 with no buckets.
Bucketing does almost all the work. Every later change was compared with this.

**Merge 0 and 1 outs.** It keeps the recipe simple. On 2nd on single, keeping them apart was slightly better (0.0015).
Outs do nothing on the batter plays but are kept there for consistency.

**Add exit velocity and hang time.** Where a ball is fielded does not say how it got there. How hard it was hit affects how
fast it reaches the fielder. How long it was in the air affects the fielder's time to get there and the runner's head start.
They help batter for 2 on line drives and make most other plays a bit worse. They are kept anyway. Exit velocity is left out
of 3rd on fly, since it doesn't matter once the ball is caught.

**Smooth small buckets.** Many buckets have only a few plays. Each is pulled toward the rate for the same zone and throw
distance. All six plays improved (-0.0035). A step-by-step fallback was slightly better but harder to explain.

**Keep the full zones for 1st on double.** A coarser zone helped a lot before smoothing, but afterwards the two were tied
(0.6096 coarse, 0.6105 full). A ball deep in the corner is not the same play as a shallow one.

**Soften the throw distance edges.** Looking at film of individual plays in 2025 showed a hard-edge problem: balls about a
foot apart, on either side of a cut, could get very different chances. Averaging two shifted tables fixed this and improved
every play type (0.3507 to 0.3484).

**Drop blowouts.** Runners and coaches act differently in lopsided games. This removed 6.1% of chances. The recipes were
rechecked and kept.

## 5. What didn't work

- Large searches over many variables: about 0.02 better, but hard to justify and likely fitted to these seasons.
- The first baseball-only recipes: did not beat the original buckets on their own.
- Launch angle: mixed alone, and hurt most plays.
- Hand-picked throw and exit velocity cut points: no real gain over simple ones.
- Moving the throw cuts to fix hard edges: mostly ties.
- Sprint speed in the buckets: log loss improves (0.3479 to 0.3452), but the score then repeats less for runners (0.64 to
  0.44). It is only an option (`--speed adjust`).

## 6. Limits

- Recipes and smoothing were chosen on these seasons, so their scores are a little flattering.
- 2025 was looked at more than once, so it is not a clean test.
- Location is where the ball was fielded, so it includes some of the fielder's play. Hang time ignores air drag.
- A stretch that works counts as the bigger hit (any double is "went for 2").

## 7. 2026 test

Recipes were fitted on 2015-2025 and scored once on 2026 (36,614 chances).

| model | log loss |
|---|---|
| play type rate only | 0.5519 |
| original buckets | 0.3494 |
| final recipes | 0.3362 |

Most of the gain is batter for 2 and tag-ups. 1st on double was slightly worse. Scores from 2025 carried over to 2026 (0.66
for runners, 0.49 for teams). Run it with `percentage-version/test_new_season.py 2026`.