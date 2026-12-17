"""
The tables printed by percentage-version/experiments/experiment.py. Numbers only: no verdicts and nothing is picked.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from bucket_model import validate
from bucket_model.model import OUTCOME, predict_kind, train_kind
from bucket_model.recipes import (ORIGINAL, CANDIDATES, CHANGES, CUSTOM_THROW, EXIT_VELOCITY_OPTIONS, HANG_TIME_OPTIONS, STARTS,
                                  THROW_OPTIONS, Recipe)


def of_kind(plays, kind):
    return plays[plays["opportunity_type"] == kind]


def measure(own, recipe):
    """(out-of-sample predictions, numbers about them) for one play type."""
    p = validate.cross_validate(own, recipe)
    y = own[OUTCOME].to_numpy(dtype=float)
    n = train_kind(own, recipe).fine.n                 # all seasons: only used to describe the bucket sizes
    return p, {"log loss": validate.log_loss(y, p).mean(), "Brier": validate.brier(y, p).mean(),
               "gap": validate.calibration_gap(y, p) * 100, "buckets": len(n),
               "min": n.min(), "median": int(np.median(n)), "max": n.max()}


def sizes(m):
    return f"{m['buckets']:>7,} {m['min']:>5,} {m['median']:>6,} {m['max']:>6,}"


def starting_table(plays, kinds):
    print("\nSTART")
    for kind in kinds:
        print(f"  {kind:<14} {STARTS[kind].describe()}")
    print(f"\n  {'':<14} {'plays':>7} {'went':>6} {'log loss':>9} {'Brier':>7} {'gap':>6} "
          f"{'buckets':>7} {'min':>5} {'median':>6} {'max':>6}")
    for kind in kinds:
        own = of_kind(plays, kind)
        m = measure(own, STARTS[kind])[1]
        print(f"  {kind:<14} {len(own):>7,} {own[OUTCOME].mean():>6.1%} {m['log loss']:>9.4f} {m['Brier']:>7.4f} "
              f"{m['gap']:>6.1f} {sizes(m)}")


def change_grid(plays, kinds):
    """Rows = changes, columns = play types."""
    print("\nONE CHANGE AT A TIME: change in log loss from the start (minus = lower error)\n")
    cells = {name: [] for name in CHANGES}
    for kind in kinds:
        own = of_kind(plays, kind)
        start = validate.cross_validate(own, STARTS[kind])
        for name, change in CHANGES.items():
            recipe = change(STARTS[kind])
            if recipe == STARTS[kind]:
                cells[name].append("same")
            else:
                r = validate.compare(own, validate.cross_validate(own, recipe), start)
                cells[name].append(f"{r['change']:+.4f}")
    print(f"  {'':<26}" + "".join(f"{kind:>15}" for kind in kinds))
    for name, row in cells.items():
        print(f"  {name:<26}" + "".join(f"{cell:>15}" for cell in row))


def detail(plays, kind):
    """Every number for one play type."""
    own = of_kind(plays, kind)
    start, m = measure(own, STARTS[kind])
    odd = own["season"] % 2 == 1
    print(f"\n{kind}: each change against the start\n")
    print(f"  {'':<26}{'change':>8} {'95% range':^18} {'seasons':>7} {'odd yrs':>8} {'even yrs':>8} "
          f"{'Brier':>7} {'gap':>5} {'buckets':>7} {'min':>5} {'median':>6} {'max':>6}")
    print(f"  {'start':<26}{'':>8} {'':18} {'':>7} {'':>8} {'':>8} {m['Brier']:>7.4f} {m['gap']:>5.1f} {sizes(m)}")
    for name, change in CHANGES.items():
        recipe = change(STARTS[kind])
        if recipe == STARTS[kind]:
            continue
        p, m = measure(own, recipe)
        r = validate.compare(own, p, start)
        halves = [validate.compare(own[rows], p[rows], start[rows])["change"] for rows in (odd, ~odd)]
        better = f"{r['seasons_better']}/{r['seasons']}"
        print(f"  {name:<26}{r['change']:>+8.4f} [{r['low']:+.4f}, {r['high']:+.4f}] {better:>7} "
              f"{halves[0]:>+8.4f} {halves[1]:>+8.4f} {m['Brier']:>7.4f} {m['gap']:>5.1f} {sizes(m)}")


def contents(recipe):
    """What a recipe holds, ignoring the order of its columns."""
    return frozenset(recipe.columns), tuple(sorted(recipe.cuts.items())), recipe.min_n


def apply(start, names):
    for name in names:
        start = CHANGES[name](start)
    return start


def compatible(start, a, b):
    """False when two changes overwrite each other, like 3 and 7 throw groups: then the order would matter, or the
    pair would be no different from one of them alone."""
    both = contents(apply(start, (a, b)))
    return both == contents(apply(start, (b, a))) and both not in (contents(apply(start, (a,))),
                                                                   contents(apply(start, (b,))))


def best_changes(start, changes, how_many=3):
    """changes = {name: change in log loss}. The names of the lowest ones that lower error and can be used together."""
    best = []
    for name in sorted(changes, key=changes.get):
        if changes[name] < 0 and len(best) < how_many and all(compatible(start, name, other) for other in best):
            best.append(name)
    return best


def combos(plays, kinds):
    """For each play type: its 3 best single changes, then those in pairs and all together."""
    print("\nCOMBINATIONS of each play type's best single changes (change = log loss from the start, minus = lower)")
    for kind in kinds:
        own, start = of_kind(plays, kind), STARTS[kind]
        p_start, m_start = measure(own, start)
        singles = {}
        for name, change in CHANGES.items():
            if change(start) != start:
                singles[name] = validate.compare(own, validate.cross_validate(own, change(start)), p_start)["change"]
        best = best_changes(start, singles)
        labels = {name: chr(ord("A") + i) for i, name in enumerate(best)}
        print(f"\n{kind}")
        if not best:
            print("  no single change lowers error")
            continue
        print("  " + "   ".join(f"{letter} = {name}" for name, letter in labels.items()))
        print(f"  {'':<8}{'log loss':>9} {'change':>8} {'seasons':>7} {'odd yrs':>8} {'even yrs':>8} "
              f"{'buckets':>7} {'min':>5} {'median':>6} {'max':>6}")
        print(f"  {'start':<8}{m_start['log loss']:>9.4f} {'':>8} {'':>7} {'':>8} {'':>8} {sizes(m_start)}")
        odd = own["season"] % 2 == 1
        for size in range(1, len(best) + 1):
            for used in combinations(best, size):
                p, m = measure(own, apply(start, used))
                r = validate.compare(own, p, p_start)
                halves = [validate.compare(own[rows], p[rows], p_start[rows])["change"] for rows in (odd, ~odd)]
                better = f"{r['seasons_better']}/{r['seasons']}"
                print(f"  {'+'.join(labels[n] for n in used):<8}{m['log loss']:>9.4f} {r['change']:>+8.4f} "
                      f"{better:>7} {halves[0]:>+8.4f} {halves[1]:>+8.4f} {sizes(m)}")
    print("\nThe best changes were picked using these same seasons, so these numbers are somewhat optimistic.")


def holdout(plays, kinds, test_season):
    """Choose each play type's recipe from the other seasons only, then score it once on the test season.
    The rule is fixed: the candidate with the lowest log loss on the other seasons (each predicted from the rest)."""
    train, test = plays[plays["season"] != test_season], plays[plays["season"] == test_season]
    names = list(CANDIDATES)
    print(f"\nHOLDOUT: choose on {train['season'].min()}-{train['season'].max()} (without {test_season}), "
          f"then score on {test_season}, which the choice never saw")
    cv = {}
    for kind in kinds:
        own = of_kind(train, kind)
        for name in names:
            y = own[OUTCOME].to_numpy(dtype=float)
            cv[kind, name] = validate.log_loss(y, validate.cross_validate(own, CANDIDATES[name](kind))).mean()
    chosen = {kind: min(names, key=lambda n: cv[kind, n]) for kind in kinds}

    def table(title, values, mark):
        print(f"\n{title}\n\n  {'':<50}" + "".join(f"{kind:>15}" for kind in kinds))
        for name in names:
            print(f"  {name:<50}" + "".join(f"{values[kind, name]:>14.4f}{mark(kind, name)}" for kind in kinds))

    table(f"Log loss on the other seasons, each predicted from the rest (* = lowest, so the one chosen)", cv,
          lambda kind, name: "*" if chosen[kind] == name else " ")
    scored, preds = {}, {}
    for kind in kinds:
        own_train, own_test = of_kind(train, kind), of_kind(test, kind)
        y = own_test[OUTCOME].to_numpy(dtype=float)
        for name in names:
            p = predict_kind(train_kind(own_train, CANDIDATES[name](kind)), own_test)
            preds[kind, name] = pd.Series(p, index=own_test.index)
            scored[kind, name] = validate.log_loss(y, p).mean()
    table(f"Log loss on {test_season} (* = the one chosen above)", scored, lambda kind, name: "*" if chosen[kind] == name else " ")
    gaps = {(kind, name): validate.calibration_gap(of_kind(test, kind)[OUTCOME], preds[kind, name]) * 100
            for kind in kinds for name in names}
    table(f"Calibration gap on {test_season}, in percentage points (lower = predicted chances match what happened)",
          gaps, lambda kind, name: "*" if chosen[kind] == name else " ")

    pick = pd.concat([preds[kind, chosen[kind]] for kind in kinds])
    base = pd.concat([preds[kind, "original"] for kind in kinds])
    rows = test.loc[pick.index]
    y = rows[OUTCOME].to_numpy(dtype=float)
    print(f"\nAll play types on {test_season} ({len(rows):,} chances)")
    print(f"  {'':<14}{'log loss':>9} {'Brier':>7} {'gap':>6}")
    for label, p in (("original", base), ("chosen", pick)):
        print(f"  {label:<14}{validate.log_loss(y, p).mean():>9.4f} {validate.brier(y, p).mean():>7.4f} "
              f"{validate.calibration_gap(y, p) * 100:>6.1f}")
    r = validate.compare(rows, pick, base)
    print(f"  chosen vs original: {r['change']:+.4f}  [{r['low']:+.4f}, {r['high']:+.4f}]  (minus = lower error)")
    print(f"\n  Predicted vs actual on {test_season}: plays sorted by predicted chance into 10 equal groups")
    print(f"  {'':<8}{'original':^24}{'chosen':^24}\n  {'group':<8}{'predicted':>10}{'went':>9}{'':>5}{'predicted':>10}{'went':>9}")
    groups = {}
    for label, p in (("original", base), ("chosen", pick)):
        t = pd.DataFrame({"y": y, "p": p.to_numpy()})
        t["g"] = pd.qcut(t["p"].rank(method="first"), 10, labels=False)
        groups[label] = t.groupby("g")[["p", "y"]].mean() * 100
    for g in range(10):
        a, b = groups["original"].loc[g], groups["chosen"].loc[g]
        print(f"  {g + 1:<8}{a['p']:>9.1f}%{a['y']:>8.1f}%{'':>5}{b['p']:>9.1f}%{b['y']:>8.1f}%")
    print("\n  chosen: " + "; ".join(f"{kind}: {chosen[kind]}" for kind in kinds))
    print(f"\n{test_season} was not used to choose among these, but it was seen earlier in this project, when the "
          "candidates were thought up and in every earlier comparison. A season nobody has looked at is the real test.")


def tuned(recipe, setting, option):
    """The recipe with one setting changed: setting is "throw", "exit velocity" or "hang time"."""
    if setting == "throw":
        return recipe.add("throw_dist", option)
    if setting == "exit velocity":
        return recipe.drop("sc_launch_speed") if option is None else recipe.add("sc_launch_speed", option)
    recipe = recipe.drop("hang_time").drop("hang_time_air")
    return recipe if option is None else recipe.add(*option)


def tune(plays, kinds, test_season):
    """Each setting tried one at a time against the standard recipe, using only the seasons before the test season is
    left out. Nothing is chosen for you and the test season is not touched."""
    train = plays[plays["season"] != test_season]
    print(f"\nTUNING on {train['season'].min()}-{train['season'].max()} without {test_season} (each season predicted from "
          f"the others; change is against the current standard, minus = lower error)")
    for kind in kinds:
        own, start = of_kind(train, kind), STARTS[kind]
        p_start, m_start = measure(own, start)
        print(f"\n{kind}   current: {start.describe()}   log loss {m_start['log loss']:.4f}")
        tables = {"throw": {**THROW_OPTIONS, **({"custom cuts " + ", ".join(map(str, CUSTOM_THROW[kind])): CUSTOM_THROW[kind]}
                                                 if kind in CUSTOM_THROW else {})},
                  "exit velocity": EXIT_VELOCITY_OPTIONS, "hang time": HANG_TIME_OPTIONS}
        for setting, options in tables.items():
            print(f"\n  {setting}\n  {'':<34}{'log loss':>9}{'change':>9}  {'95% range':^18}{'seasons':>8}{'Brier':>8}{'gap':>5}"
                  f"{'buckets':>8}{'median':>7}")
            for name, option in options.items():
                recipe = tuned(start, setting, option)
                if recipe == start:
                    p, m, label = p_start, m_start, f"{name} (current)"
                else:
                    p, m = measure(own, recipe)
                    label = name
                r = validate.compare(own, p, p_start)
                print(f"  {label:<34}{m['log loss']:>9.4f}{r['change']:>+9.4f}  [{r['low']:+.4f},{r['high']:+.4f}]"
                      f"{r['seasons_better']:>5}/{r['seasons']:<2}{m['Brier']:>8.4f}{m['gap']:>5.1f}{m['buckets']:>8,}{m['median']:>7}")


def final_check(plays, test_season):
    """The standard recipes, fitted on every season but the test season, scored on the test season against the original
    buckets (also fitted without it). Run it once: looking again after changing the recipes is no longer a fair test."""
    train, test = plays[plays["season"] != test_season], plays[plays["season"] == test_season]
    print(f"\nFINAL CHECK: recipes fitted on {train['season'].min()}-{train['season'].max()} without {test_season}, scored on "
          f"{test_season} ({len(test):,} chances)\n")
    print(f"  {'':<16}{'original LL':>12}{'final LL':>10}{'change':>9}  {'95% range':^18}{'orig Br':>8}{'final Br':>9}{'orig gap':>9}{'final gap':>10}")
    preds = {"original": pd.Series(np.nan, index=test.index), "final": pd.Series(np.nan, index=test.index)}
    for kind in STARTS:
        own_train, own_test = of_kind(train, kind), of_kind(test, kind)
        for name, recipe in (("original", ORIGINAL), ("final", STARTS[kind])):
            preds[name][own_test.index] = predict_kind(train_kind(own_train, recipe), own_test)

    def line(label, rows):
        y = test.loc[rows, OUTCOME].to_numpy(dtype=float)
        a, b = preds["original"][rows], preds["final"][rows]
        r = validate.compare(test[rows], b, a)
        print(f"  {label:<16}{validate.log_loss(y, a).mean():>12.4f}{validate.log_loss(y, b).mean():>10.4f}{r['change']:>+9.4f}  "
              f"[{r['low']:+.4f},{r['high']:+.4f}]{validate.brier(y, a).mean():>8.4f}{validate.brier(y, b).mean():>9.4f}"
              f"{validate.calibration_gap(y, a) * 100:>9.1f}{validate.calibration_gap(y, b) * 100:>10.1f}")
    for kind in STARTS:
        line(kind, test["opportunity_type"] == kind)
    line("ALL PLAYS", test.index == test.index)
    y = test[OUTCOME].to_numpy(dtype=float)
    groups = {}
    for name in preds:
        t = pd.DataFrame({"y": y, "p": preds[name].to_numpy()})
        t["g"] = pd.qcut(t["p"].rank(method="first"), 10, labels=False)
        groups[name] = t.groupby("g")[["p", "y"]].mean() * 100
    print(f"\n  Predicted vs actual, plays sorted by predicted chance into 10 equal groups\n  {'group':<8}{'original: predicted':>20}{'went':>8}{'final: predicted':>20}{'went':>8}")
    for g in range(10):
        a, b = groups["original"].loc[g], groups["final"].loc[g]
        print(f"  {g + 1:<8}{a['p']:>19.1f}%{a['y']:>7.1f}%{b['p']:>19.1f}%{b['y']:>7.1f}%")
    print(f"\n{test_season} was held out of every choice made by the tuning, but it was seen earlier in this project (when the "
          "candidates were thought up). A season nobody has looked at is the real test.")


def repeatability(plays):
    print("\nDOES THE SCORE REPEAT? Correlation of (went - expected) with the next season\n")
    print(f"  {'expected percentage from':<28} {'teams':>7} {'pairs':>6}   {'runners':>7} {'pairs':>6}")
    for label, recipes in {"nothing (play type rate)": None, "start": STARTS}.items():
        p = pd.Series(np.nan, index=plays.index)
        for kind in plays["opportunity_type"].unique():
            own = of_kind(plays, kind)
            p[own.index] = validate.cross_validate(own, recipes[kind] if recipes else Recipe((), min_n=1))
        team, team_pairs = validate.reliability(plays, p, "team", 1)
        runner, runner_pairs = validate.reliability(plays, p, "runner_id", 40)
        print(f"  {label:<28} {team:7.2f} {team_pairs:6}   {runner:7.2f} {runner_pairs:6}")
    print("\n  runners need 40+ chances in both seasons")
