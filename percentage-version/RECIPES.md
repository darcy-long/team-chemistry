# The six play types: the baseball logic and the recipe for each

How a bucket is built for each kind of chance.

**Filled in automatically** from `STARTS` in `src/bucket_model/recipes.py`. Do not edit these by hand, your changes would be
overwritten:
- the summary table below (between the `table` markers)
- each **Recipe** list (between the `recipe` markers)

**Written by hand.** Everything else, so update it yourself when it changes:
- the decision and the baseball reasons
- all the numbers in the text (go rates, play counts, test results)

After changing a recipe, run `.venv/bin/python percentage-version/run_model.py recipes --write` (a test fails if the
automatic parts differ from the code), then check the hand-written text for that play type.

All go rates below are over 2015-2025 without 2020. "Went" includes being thrown out trying. Every play type leaves out
runner speed, the fielder's arm, score and inning (blowouts, more than 6 runs apart, are left out entirely), so the expected
percentage is what a typical runner does. Runner speed can be added as a separate option (`run_model.py scores --speed adjust`).

<!-- table -->
| Play type | The decision | What makes up a bucket |
|---|---|---|
| 1st to 3rd (Single) | Runner on 1st, single: stop at 2nd or go to 3rd? | outs, hit type, zone, throw (5), exit velocity, hang time (air balls) |
| 2nd to Home (Single) | Runner on 2nd, single: stop at 3rd or go home? | outs, hit type, zone, throw (3), exit velocity, hang time (air balls) |
| 1st to Home (Double) | Runner on 1st, double: stop at 3rd or score? | outs, hit type, zone, throw (3), exit velocity, hang time (air balls) |
| Tag-Up from 3rd | Runner on 3rd, caught fly ball, fewer than 2 outs: tag up and score, or stay? | outs, hit type, zone, throw (7), hang time |
| Stretching a Single | Batter, bases empty, single: stop at 1st or stretch to 2nd? | outs, hit type, zone, throw (7), exit velocity, hang time (air balls) |
| Stretching a Double | Batter, bases empty, double: stop at 2nd or stretch to 3rd? | outs, hit type, zone, throw (5), exit velocity, hang time |
<!-- /table -->

## 1. Runner on 1st, single: stop at 2nd or go to 3rd?

**The decision.** The runner is running on contact or reading the ball. At second base he looks at the third-base coach,
who sees the outfielder, the throw and the cutoff. The risk is being thrown out at third, usually with the throw coming
from right field. Overall he goes 34.1% of the time (68,306 plays).

**Decision factors**
- **Outs:** he goes 27.8% of the time with 0 outs, 30.5% with 1 and 40.4% with 2. With 0 outs the rule is not to make the
  first out at third. With 2 outs he runs on contact, so he has a head start. 0 and 1 are close, so they are merged.
- **Who has to throw it:** a right fielder's throw to third is long and across the diamond; a left fielder's is short.
- **How far the throw is:** the length of the throw to third.
- **How the fielder gets to the ball:** a fielder charging a ball, set to throw, is better than one on the run.
- **How the ball gets to the fielder:** a ground ball is read right away; a line drive or fly ball makes him wait to see
  if it drops.
- **How hard the ball was hit:** a hard single gets to the outfielder quicker, but could also zip through a gap. A slow
  ball in the gap takes longer.
- **Hang time:** a ball in the air longer gives the fielder time to set up, and the runner time to read it.

**Tested:** merging 0 and 1 outs was better in 10 of 10 seasons (-0.0021). He is thrown out on only 3 to 4% of tries. Adding
exit velocity and hang time with no smoothing made the score worse (+0.0045).

**Recipe**
<!-- recipe:1st_on_single -->
- Outs: 2 outs vs 0-1 outs
- Hit type
- Zone
- Throw distance to 3rd: 5 equal groups
- Exit velocity: under or over 95 mph
- Hang time, balls in the air only: 2 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->

## 2. Runner on 2nd, single: stop at 3rd or go home?

**The decision.** The runner is moving on contact with 2 outs, and reading the ball with fewer. Rounding third he cannot
see the throw, so he trusts the third-base coach, who sees the outfielder, the throw and the cutoff. The risk is being
thrown out at the plate. Overall he goes 62.5% of the time (44,746 plays).

**Decision factors**
- **Outs:** with 2 outs he goes almost every time, 81%. With 1 out it is 53% and with 0 outs 41%, because with nobody out
  he is already in scoring position and a thrown-out runner at the plate is costly. Merging 0 and 1 is a simpler
  choice: keeping 0 | 1 | 2 apart scores 0.0015 better.
- **Who has to throw it:** a left fielder's throw home is the longest; a center fielder's is straight.
- **How far the throw is:** the length of the throw home is the biggest factor.
- **How the fielder gets to the ball:** a fielder charging a ball, set to throw, is better than one on the run, moving
  sideways or away from home.
- **How the ball gets to the fielder:** a ground ball is read right away; a line drive or fly ball makes him wait to see
  if it drops.
- **How hard the ball was hit:** a hard single gets to the outfielder quicker, but could also zip through a gap. A slow
  ball in the gap takes longer to run down.
- **Hang time:** a ball in the air longer gives the fielder time to set up, and the runner time to read it.

**Tested:** fewer throw groups (3) helped because the buckets are thin.

**Recipe**
<!-- recipe:2nd_on_single -->
- Outs: 2 outs vs 0-1 outs
- Hit type
- Zone
- Throw distance to home: 3 equal groups
- Exit velocity: under or over 95 mph
- Hang time, balls in the air only: 2 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->

## 3. Runner on 1st, double: stop at 3rd or score?

**The decision.** The runner is running on contact or reading the ball, and he trusts the third-base coach once he rounds
second. The risk is being thrown out at the plate, and the throw is a relay (outfielder, cutoff man, home). It is a long
run, so it depends on how long the ball takes to get in. Overall he goes 46% of the time (21,881 plays).

**Decision factors**
- **How long the ball takes to get in:** the throw length works backwards here. The longest throws (deep gaps, off the
  wall) have him going 64% of the time, the shortest only 28%, because a deep ball takes a long time to retrieve.
- **Where it went:** corners (the lines) are 33 to 38%, and the gaps and center field are 58%. A ball down the line is
  fielded quickly.
- **How the ball got there:** fly balls go 53%, line drives 45% and ground balls 34%. After a high fly he has seen it
  fall. On a liner he may have to freeze to see if it is caught.
- **How hard it was hit:** a hard double reaches the wall quickly, but it also carries deep into the gap, where it takes
  longer to run down. Once the distance is known, exit velocity adds little here.
- **Hang time:** a high ball lets him see it land before he commits.
- **Outs:** with 0 outs he goes 32%, with 1 out 38% and with 2 outs 60%, because with 2 outs he runs on contact.

**Tested:** harder doubles travel farther (average throw 245, 293 and 335 ft for under 85, 85-95 and 95+ mph), so the apparent
exit velocity effect is mostly distance; within a throw-length group it is flat or reversed. About 72% of doubles are hit 95+
mph, so a 95 cut is nearly one group. Hang time is mostly hit type (0.5 s ground balls, 2.5 line drives, 3.8 fly balls).

**Recipe**
<!-- recipe:1st_on_double -->
- Outs: 2 outs vs 0-1 outs
- Hit type
- Zone
- Throw distance to home: 3 equal groups
- Exit velocity: under or over 95 mph
- Hang time, balls in the air only: 2 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->

## 4. Runner on 3rd, caught fly ball, fewer than 2 outs: tag up and score, or stay?

**The decision.** The runner stands on the bag until the ball is caught, then runs. The third-base coach tells him go or
stay. It is a race between the outfielder's throw home and a 90-foot run. Overall he goes 80% of the time (14,295
plays, the smallest sample). Only 0 or 1 out can happen here: with 2 outs the catch ends the inning.

**Decision factors**
- **Depth of the catch:** the shallowest fifth go 28% of the time, the next 78%, and the deepest two fifths 99.7%. The
  real decision lives at about 260 to 290 ft (custom cut points there were tested in tuning and gave no real gain over 7 equal groups).
- **Side:** center field goes 85%, the corners 74 to 77%.
- **Hit type:** caught line drives go 88%, fly balls 78%.
- **Outs:** 77% with 0 outs, 81% with 1 out.
- **Hang time:** time for the fielder to get behind the ball and set.
- **No exit velocity:** once the ball is in the glove, how hard it was hit does not matter (it made the score worse).

**Tested:** adding exit velocity cost +0.0060. Seven throw groups were the one clear gain (-0.0078 on the original buckets).
Hang time is a tie.

**Recipe** (outs here are 0 or 1)
<!-- recipe:3rd_on_fly -->
- Outs: each count on its own
- Hit type
- Zone
- Throw distance to home: 7 equal groups
- Hang time: 2 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->

## 5. Batter, bases empty, single: stop at 1st or stretch to 2nd?

**The decision.** The batter hits a single and, as the ball gets to the outfielder, decides whether to round first and go
for second. There is no runner in front of him, so he takes the risk himself, with help from the first-base coach. The
risk is being thrown out at second. Overall he goes 23.6% of the time (177,179 plays, the largest sample).

**Decision factors**
- **Distance from second base:** the shortest fifth go 2.5%, then 6%, 10% and 21%, and the longest fifth 79%. A ball deep in
  the outfield takes time to get back. The decision lives in the top fifth.
- **Whether it got through to the outfield:** an infield single goes 3% and an outfield ball close to a fielder 7%. An
  outfield ball far from the fielders goes 44%.
- **Where it went:** center field goes only 9%, the lines 28 to 35%. The ball rolls to the corner.
- **Hit type and exit velocity together, which flip by hit type** (outfield singles): a hard line drive carries and rolls
  to the wall (11% under 85 mph up to 47% at 105 or harder); a hard ground ball is fielded quickly (19% down to 9%); a
  soft fly is a bloop in front of the fielder.
- **Hang time:** a high ball gives the fielder time to get to it.
- **Outs:** 24.0% with 0 outs, 23.1% with 1 and 23.4% with 2. They do not change what batters do here and dropping them
  scored slightly better; they are kept for consistency with the other plays.

A stretch that works is recorded as a double, so any double counts as "went for 2".

**Tested:** seven throw groups were better in 9 of 9 tuning seasons (-0.0061).

**Recipe**
<!-- recipe:batter_for_2 -->
- Outs: 2 outs vs 0-1 outs
- Hit type
- Zone
- Throw distance to 2nd: 7 equal groups
- Exit velocity: under or over 95 mph
- Hang time, balls in the air only: 3 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->

## 6. Batter, bases empty, double: stop at 2nd or stretch to 3rd?

**The decision.** The batter hits a double and, rounding second, decides whether to keep going for third. The third-base
coach sees the throw and tells him. The risk is being thrown out at third, which is the "never make the first or third out
of the inning at third" rule. It is rare: he goes only 9.3% of the time, and about 5% of the tries end in an out (44,528
plays).

**The logic.** This is the longest stretch on the field, so he only goes when the ball is deep, far from third base, and
takes a long time to come back. Triples are not about speed first. They come from where the ball goes: right-center and
the right-field corner (far from third, a long throw across the diamond), and balls that hang in the air so he is already
running.

**Decision factors**
- **How far the throw to third is:** the shortest fifth go 1.7%, then 4%, 8% and 13%, and the longest fifth 20%. Thrown out
  when they try: 17% for the shortest, 3% for the longest.
- **Which side:** left field goes 2.3%, left-center 7%, right field 12%, right-center 16% and center 18%. A ball in the
  left corner is fielded close to third base.
- **How the ball got there:** fly balls go 15.9%, line drives 7.0% and ground balls 5.2%.
- **How hard it was hit:** it goes up and then back down (fly balls: 7.6%, 16.6%, 17.9%, 11.5% for under 85, 85-95,
  95-105 and 105+ mph). A bloop falls in front of the fielder, and a very hard one comes off the wall straight back to him.
  More cut points were tested in tuning and gave no real gain over a single 95 mph cut.
- **Hang time:** the longest-hanging quarter go 16.3% and the shortest quarter 5.3%. A ball that stays up gives him a head
  start, and it also tends to carry deep.
- **Outs:** 9.5% with 0 outs, 9.4% with 1 and 8.8% with 2. The coaching rule says to be careful with 0 and 2, but the
  data shows no difference; kept for consistency.

A stretch that works is recorded as a triple, so any triple counts as "went for 3".

**Tested:** seven throw groups made the score worse (+0.0024, better in 0 of 9 tuning seasons). Batter for 2 has a sharp threshold in
its top fifth that finer groups find, while batter for 3 rises smoothly. Cut to the same sample size, batter for 2 still
benefited from 7 groups in 5 of 5 random draws (less consistently), so the shape explains the difference more than sample size.

**Recipe**
<!-- recipe:batter_for_3 -->
- Outs: 2 outs vs 0-1 outs
- Hit type
- Zone
- Throw distance to 3rd: 5 equal groups
- Exit velocity: under or over 95 mph
- Hang time: 2 equal groups
- Small buckets: pulled toward the same throw and zone, as if that group had 5 extra plays
- Soft throw edges: the chance is the average of 2 bucket tables with the throw cuts shifted -5 and +5 ft
<!-- /recipe -->
