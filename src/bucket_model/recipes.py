"""
What goes in a bucket, and what to try instead. EDIT THIS FILE to experiment.

STARTS holds each play type's final recipe: the one every table, `train` and `predict` use. CHANGES are tried one at a
time against each start.

Try your own combination by adding a line to CHANGES, for example:
    "no zone, add gap": lambda r: r.drop("zone").add("fielder_dist", GAP),

Rules for what may go in:
  - Only things known without knowing what the runner chose to do.
  - Nothing about the runner's identity or the fielder's arm, so the expected percentage is what a typical runner does.
    Runner speed is also left out of the standard stat; `run_model.py scores --speed adjust` adds it as a separate option.

Variables:
    outs_pre          outs when the ball was hit
    hittype           G ground ball, L line drive, F fly ball, P popup
    fielder_group     who fielded it: infielder or outfielder
    throw_dist        feet from where the ball was fielded to the base the runner wants
    fielder_dist      feet from where the ball was fielded to the nearest standard outfielder spot
    spray_angle       direction, degrees off center field (negative = left field)
    sc_launch_speed   exit velocity, mph
    sc_launch_angle   launch angle, degrees
    hang_time         seconds in the air, estimated without air drag
    zone              buckets.py's field zones
"""

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Recipe:
    columns: tuple                              # what makes up a bucket (the play type is handled separately)
    cuts: dict = field(default_factory=dict)    # numbers only: 3 = three equal-sized groups, (30, 60) = cut there
    min_n: int = 10                             # a bucket with fewer plays borrows from the broader bucket
    shrink: float = 0.0                         # m: pull every bucket toward the broader one as if it had m more plays
    drop_order: tuple = ()                      # with shrink: ladder of broader buckets, dropping these variables in this order
    fallback: tuple | None = None               # the one broader bucket to fall back / shrink toward: () = the play type's rate
    soft: tuple = ()                            # throw-distance edge shifts in feet, e.g. (-5, 5): one bucket table per shift, chances averaged

    def add(self, column, cut=None):
        """With this variable added, or cut differently if it is already there."""
        columns = self.columns if column in self.columns else (*self.columns, column)
        cuts = self.cuts if cut is None else {**self.cuts, column: cut}
        return replace(self, columns=columns, cuts=cuts)

    def drop(self, column):
        return replace(self, columns=tuple(c for c in self.columns if c != column),
                       cuts={c: v for c, v in self.cuts.items() if c != column})

    def describe(self):
        parts = []
        for column in self.columns:
            cut = self.cuts.get(column)
            if cut is None:
                parts.append(column)
            elif isinstance(cut, int):
                parts.append(f"{column} ({cut} equal groups)")
            else:
                parts.append(f"{column} (cut at {', '.join(f'{v:g}' for v in cut)})")
        extra = f", shrink {self.shrink:g}" if self.shrink else ""
        extra += ", ladder of broader buckets" if self.drop_order and self.shrink else ""
        extra += f", falls back to {' + '.join(self.fallback) or 'the play type rate'}" if self.fallback is not None else ""
        extra += f", soft throw edges {', '.join(f'{v:+g}' for v in self.soft)} ft" if self.soft else ""
        return " + ".join(parts) + f"   [min {self.min_n}{extra}]"


# The buckets.py setup, from before any experimenting.
ORIGINAL = Recipe(("outs_pre", "hittype", "zone", "throw_dist"), {"throw_dist": 5}, min_n=1)

# Small buckets: every bucket's rate is pulled toward the rate for the same zone and throw distance, as if that group had
# SHRINK extra plays: (went + SHRINK x group rate) / (plays + SHRINK). Chosen on 2015-2024 (see DECISIONS.md, section 4): a
# fixed fallback that keeps throw distance and zone, because those decide every play type.
SHRINK = 5.0

# Soft throw-distance edges: each play type keeps one bucket table per shift (the throw cuts moved this many feet) and its chance
# is the average of the tables. A ball a foot either side of a cut then gets nearly the same chance. Chosen on 2015-2024 and
# checked once on 2025 (DECISIONS.md, section 4): two tables at -5 and +5 feet.
SOFT = (-5.0, 5.0)

SIDES = (-15, 15)          # left / center / right: thirds of the 90 degree field
GAP = (30, 60)             # near a fielder / a few steps / a long run
HARD_HIT = (95,)           # Statcast's "hard hit" line

# Worked out one play type at a time, from baseball first (see the notes beside each).
# 1st on single: outs only as "2 outs" or "0-1 outs" (with 2 outs the runner is already moving on contact, so the go
# rate jumps from about 28-30% to 40%; 0 and 1 outs are close). Exit velocity and hang time are in because a harder or
# lower hit reaches the outfielder sooner; the simple cuts (95 mph, 2 equal groups) held up in tuning.
FIRST_ON_SINGLE = Recipe(("outs_group", "hittype", "zone", "throw_dist", "sc_launch_speed", "hang_time_air"),
                         {"throw_dist": 5, "sc_launch_speed": HARD_HIT, "hang_time_air": 2}, min_n=1, shrink=SHRINK,
                           fallback=("throw_dist", "zone"), soft=SOFT)

# 2nd on single: outs as "2 outs" or "0-1 outs", the same split as 1st on single. Merging is a choice, not a clear win:
# the runner goes 41% of the time with 0 outs and 53% with 1 (81% with 2), and keeping 0 | 1 | 2 apart scores 0.0015
# better (0.4619 against 0.4634). Chosen for the simpler recipe; the change "outs 0 | 1 | 2" tests the other way.
# Exit velocity and hang time are in by baseball (how fast the ball gets to the outfielder, and whether he had to read
# it); 3 throw groups helped because the buckets are thin.
SECOND_ON_SINGLE = Recipe(("outs_group", "hittype", "zone", "throw_dist", "sc_launch_speed", "hang_time_air"),
                          {"throw_dist": 3, "sc_launch_speed": HARD_HIT, "hang_time_air": 2}, min_n=1, shrink=SHRINK,
                            fallback=("throw_dist", "zone"), soft=SOFT)

# 1st on double: the same recipe, with the throw home. Outs 0-1 | 2 (go rates 32%, 38%, 60%). Longer throws mean MORE
# going here, not less: a ball in the gap or off the wall takes long to retrieve. Only 21,881 plays, so the extra
# variables leave many buckets with a few plays and the unsmoothed score is worse than the original (see the table).
FIRST_ON_DOUBLE = Recipe(("outs_group", "hittype", "zone", "throw_dist", "sc_launch_speed", "hang_time_air"),
                         {"throw_dist": 3, "sc_launch_speed": HARD_HIT, "hang_time_air": 2}, min_n=1, shrink=SHRINK,
                           fallback=("throw_dist", "zone"), soft=SOFT)

# 3rd on fly: only 0 or 1 out exists here (2 outs ends the inning on the catch), so outs stay as they are. Everything
# is decided by how deep the catch was, so throw distance is the main variable (7 equal groups: the shallowest fifth go
# 28% of the time, the deepest two fifths 99.7%; hand-picked cuts around 260-290 ft gave no real gain in tuning). No exit
# velocity: once the ball is in the glove how hard it was hit does not matter (it scored worse). Hang time is the one
# extra, as the time the fielder had to get behind the ball.
THIRD_ON_FLY = Recipe(("outs_pre", "hittype", "zone", "throw_dist", "hang_time"),
                      {"throw_dist": 7, "hang_time": 2}, min_n=1, shrink=SHRINK,
                        fallback=("throw_dist", "zone"), soft=SOFT)

# Batter for 2: outs are in only for consistency with the other plays. They do not change what batters do here (24%,
# 23% and 23% go with 0, 1 and 2 outs), and dropping them scored slightly better. Exit velocity matters most on this
# play, and the effect flips by hit type (hard line drives carry to the wall, hard ground balls are fielded fast); the
# single 95 mph cut held up in tuning. The top fifth of throw distances is where the decision is made, so throw distance
# has 7 groups (tuned on 2015-2024: -0.0061 against 5 groups, better in all 9 seasons; 5 groups for batter for 3).
BATTER_FOR_2 = Recipe(("outs_group", "hittype", "zone", "throw_dist", "sc_launch_speed", "hang_time_air"),
                      {"throw_dist": 7, "sc_launch_speed": HARD_HIT, "hang_time_air": 3}, min_n=1, shrink=SHRINK,
                        fallback=("throw_dist", "zone"), soft=SOFT)

# Batter for 3: the same recipe as batter for 2, for consistency. Outs barely change what batters do here (9.5%, 9.4% and
# 8.8% go with 0, 1 and 2 outs). Exit velocity rises and then falls (a very hard ball comes off the wall straight back
# to the fielder); the single 95 mph cut held up in tuning, and hang time is in because a ball that stays up gives the
# batter a head start.
BATTER_FOR_3 = Recipe(("outs_group", "hittype", "zone", "throw_dist", "sc_launch_speed", "hang_time"),
                      {"throw_dist": 5, "sc_launch_speed": HARD_HIT, "hang_time": 2}, min_n=1, shrink=SHRINK,
                        fallback=("throw_dist", "zone"), soft=SOFT)

# Tuning pass 1 (2015-2024 only, one setting at a time, `experiments/experiment.py tune`): hang time applies to balls in the air
# only for the plays that use it (ground balls hang about half a second, so it tells nothing; -0.003 to -0.005 on the
# single and double plays and -0.005 on batter for 2). Throw groups: 3 for 2nd on single and 1st on double (their
# buckets are thin: -0.003 and -0.006), 7 for 3rd on fly (-0.004) and batter for 2 (-0.006), 5 elsewhere (no gain).

# 1st on double, tuning pass 2: the zone was made coarser (infield / corner / gap or center) because the full 11 zones left a
# typical bucket with about 7 plays; that scored -0.0146 against the full zones when small buckets were not smoothed. Once the
# fixed fallback (throw distance + zone, shrink 5) was added the full zones were a tie again (+0.0009 on 2015-2024, 2 of 9
# seasons better), and the full zones were put back by choice (Phase 8): a deep ball in the far corner is not the same
# play as a shallow one in the same corner. The coarse zone is still tried as a CHANGES entry below.

# The final recipe for each play type. Change one line to move one play type.
STARTS = {
    "1st_on_single": FIRST_ON_SINGLE,
    "2nd_on_single": SECOND_ON_SINGLE,
    "1st_on_double": FIRST_ON_DOUBLE,
    "3rd_on_fly": THIRD_ON_FLY,
    "batter_for_2": BATTER_FOR_2,
    "batter_for_3": BATTER_FOR_3,
}

# name -> function from a Recipe to a Recipe
CHANGES = {
    "drop outs": lambda r: r.drop("outs_pre").drop("outs_group"),
    "outs 0 | 1 | 2": lambda r: r.drop("outs_group").add("outs_pre"),
    "outs 0-1 | 2": lambda r: r.drop("outs_pre").add("outs_group"),
    "drop hit type": lambda r: r.drop("hittype"),
    "drop zone": lambda r: r.drop("zone"),
    "drop throw": lambda r: r.drop("throw_dist"),
    "throw in 3": lambda r: r.add("throw_dist", 3),
    "throw in 7": lambda r: r.add("throw_dist", 7),
    "zone -> field side": lambda r: r.drop("zone").add("spray_angle", SIDES),
    "zone -> infield/outfield": lambda r: r.drop("zone").add("fielder_group"),
    "zone -> fielder gap": lambda r: r.drop("zone").add("fielder_dist", GAP),
    "zone -> corner / gap / infield": lambda r: r.drop("zone").add("zone_wide"),
    "add hard hit": lambda r: r.add("sc_launch_speed", HARD_HIT),
    "add launch angle": lambda r: r.add("sc_launch_angle", (10, 25)),
    "add hang time": lambda r: r.add("hang_time", 3),
    "min 10 per bucket": lambda r: replace(r, min_n=10),
    "no soft edges": lambda r: replace(r, soft=()),
    "soft edges -10, 0, +10": lambda r: replace(r, soft=(-10.0, 0.0, 10.0)),
    "soft edges -15, -5, +5, +15": lambda r: replace(r, soft=(-15.0, -5.0, 5.0, 15.0)),
    "shrink 5": lambda r: replace(r, shrink=5.0),
    "shrink 10": lambda r: replace(r, shrink=10.0),
    "shrink 20": lambda r: replace(r, shrink=20.0),
}


# For RECIPES.md (generated from STARTS by `run_model.py recipes --write`, so the notes cannot drift from the code).
DISPLAY_NAMES = {
    "1st_on_single": "1st to 3rd (Single)",
    "2nd_on_single": "2nd to Home (Single)",
    "1st_on_double": "1st to Home (Double)",
    "3rd_on_fly": "Tag-Up from 3rd",
    "batter_for_2": "Stretching a Single",
    "batter_for_3": "Stretching a Double",
}
QUESTIONS = {
    "1st_on_single": "Runner on 1st, single: stop at 2nd or go to 3rd?",
    "2nd_on_single": "Runner on 2nd, single: stop at 3rd or go home?",
    "1st_on_double": "Runner on 1st, double: stop at 3rd or score?",
    "3rd_on_fly": "Runner on 3rd, caught fly ball, fewer than 2 outs: tag up and score, or stay?",
    "batter_for_2": "Batter, bases empty, single: stop at 1st or stretch to 2nd?",
    "batter_for_3": "Batter, bases empty, double: stop at 2nd or stretch to 3rd?",
}
TARGET_BASE = {"1st_on_single": "3rd", "2nd_on_single": "home", "1st_on_double": "home", "3rd_on_fly": "home",
               "batter_for_2": "2nd", "batter_for_3": "3rd"}
PLACEHOLDER_CUTS = ()      # cut points still to tune (empty once finalized)


# For `experiments/experiment.py holdout`: the recipes to choose between, written before looking at the test season. Each is a
# function of the play type (finer throw groups only where a close race makes distance matter most).
def _finer_throw(kind, r):
    return r.add("throw_dist", 7) if kind in ("3rd_on_fly", "batter_for_2") else r


def _ball(r):
    return r.add("sc_launch_speed", HARD_HIT).add("hang_time", 2)


CANDIDATES = {
    "original": lambda kind: ORIGINAL,
    "min 10": lambda kind: replace(ORIGINAL, min_n=10),
    "min 10 + finer throw": lambda kind: _finer_throw(kind, replace(ORIGINAL, min_n=10)),
    "shrink 10": lambda kind: replace(ORIGINAL, shrink=10.0),
    "shrink 10 + finer throw": lambda kind: _finer_throw(kind, replace(ORIGINAL, shrink=10.0)),
    "min 10 + finer throw + exit velo + hang time": lambda kind: _ball(_finer_throw(kind, replace(ORIGINAL, min_n=10))),
    "shrink 10 + finer throw + exit velo + hang time": lambda kind: _ball(_finer_throw(kind, replace(ORIGINAL, shrink=10.0))),
}


# For `experiments/experiment.py tune`: what to try for each setting, one at a time against the standard recipe. Edit to add more.
# A number is that many equal groups; a tuple is the cut points themselves.
THROW_OPTIONS = {"3 groups": 3, "4 groups": 4, "5 groups": 5, "7 groups": 7, "10 groups": 10}
# Cut points in feet for the plays where the decision sits in a narrow range of throw distances.
CUSTOM_THROW = {
    "3rd_on_fly": (250, 265, 280, 295, 320),            # about 28% go under 260 ft and 99.7% go past 320
    "batter_for_2": (110, 145, 170, 205, 250),          # the top fifth (205 ft and out) is where the decision is
    "batter_for_3": (210, 260, 300, 340, 380),
}
EXIT_VELOCITY_OPTIONS = {"left out": None, "95": (95,), "90": (90,), "100": (100,), "85, 95": (85, 95),
                         "85, 95, 105": (85, 95, 105), "90, 100": (90, 100)}
HANG_TIME_OPTIONS = {"left out": None, "2 groups": ("hang_time", 2), "3 groups": ("hang_time", 3),
                     "air balls only, 2 groups": ("hang_time_air", 2), "air balls only, 3 groups": ("hang_time_air", 3)}
