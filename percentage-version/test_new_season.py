"""TEST A NEW SEASON: recipes fitted on the standard seasons (data_processing/seasons.py) only, scored on a newer one.
Nothing is combined: the new season lives in data/holdout_<year>/ and the standard data, model, scores and pages are not
written to. From the repo root (after setup_data.py):
    .venv/bin/python percentage-version/test_new_season.py 2026

The first run downloads that season's Retrosheet and Statcast files into data/holdout_<year>/. Retrosheet posts a season after
it ends. A test is only a test once: do not change recipes because of these numbers and then report them as a test."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "percentage-version"))

from bucket_model import validate  # noqa: E402
from bucket_model.data import add_derived, load_plays  # noqa: E402
from bucket_model.final import SPEED_GROUPS  # noqa: E402
from bucket_model.model import OUTCOME, predict_kind, train_kind  # noqa: E402
from bucket_model.recipes import ORIGINAL, STARTS, Recipe  # noqa: E402
from data_processing import build_opportunities as bo, game_crosswalk as gc, play_pitch_join as ppj  # noqa: E402
from data_processing import player_crosswalk, pull_retrosheet, pull_sprint_speed, pull_statcast  # noqa: E402
from data_processing.baserunning_utils import add_sprint_speed_decile  # noqa: E402
from data_processing.seasons import SEASONS  # noqa: E402


def new_chances(year, hold):
    """The new season's chances, built with the same steps as setup_data.py."""
    import buckets
    from setup_data import drop_blowouts
    pull_retrosheet.RAW_DIR = pull_statcast.RAW_DIR = gc.RAW_DIR = ppj.RAW_DIR = hold
    hold.mkdir(parents=True, exist_ok=True)
    try:
        pull_retrosheet.pull_season(year)                             # first: if it is not posted, the season is not ready
    except requests.HTTPError as err:
        raise SystemExit(f"Retrosheet has no {year} play-by-play yet ({err}). Try again later.")
    player_crosswalk.CACHE_PATH = hold / "register_crosswalk.parquet"    # a current register, so 2026 rookies are known
    pull_statcast.pull_season(year)
    joined_path = hold / "plays_statcast" / f"{year}.parquet"
    if not joined_path.exists():
        ret, sc, matched = gc.match_season(year)
        print(f"games: {len(matched):,} matched of {len(ret):,} Retrosheet / {len(sc):,} Statcast")
        ppj.get_game_crosswalk = lambda: matched
        joined = ppj.join_season(year)
        print("plate appearances matched:", f"{(joined.loc[joined['pa'] == 1, 'sc_status'] == 'ok').mean():.2%}")
        joined_path.parent.mkdir(exist_ok=True)
        joined.to_parquet(joined_path, index=False)
    bo.SEASONS, bo.PLAYS_DIR = [year], hold / "plays_statcast"
    return add_derived(buckets.assign_buckets(drop_blowouts(bo.build_opportunities())).reset_index(drop=True))


def predict(train, test, recipes, outcome=OUTCOME):
    p = pd.Series(np.nan, index=test.index)
    for kind, recipe in recipes.items():
        own = test[test["opportunity_type"] == kind]
        p[own.index] = predict_kind(train_kind(train[train["opportunity_type"] == kind], recipe, outcome), own)
    return p


def speed_report(year, hold, train, scored, min_chances=75):
    """How much a runner's score goes with his sprint speed, with and without speed in the buckets. Speed buckets are fitted
    on the standard seasons only; scored already carries every column the recipes use."""
    standard_dir = pull_sprint_speed.CACHE_DIR
    fitted = add_sprint_speed_decile(train)
    pull_sprint_speed.CACHE_DIR = hold / "sprint_speed"
    new = add_sprint_speed_decile(scored).reset_index(drop=True)
    pull_sprint_speed.CACHE_DIR = standard_dir
    speed = {kind: recipe.add("sprint_speed", SPEED_GROUPS) for kind, recipe in STARTS.items()}
    new["score_speed"] = new[OUTCOME] - predict(fitted, new, speed)
    r = new.groupby("runner_id").agg(chances=("score", "size"), main=("score", "mean"), adjusted=("score_speed", "mean"),
                                     speed=("sprint_speed", "first"))
    r = r[r["chances"] >= min_chances]
    print(f"\nRunner score vs sprint speed in {year} ({len(r)} runners with {min_chances}+ chances)")
    print(f"   standard model        r = {r['main'].corr(r['speed']):.2f}")
    print(f"   speed-adjusted model  r = {r['adjusted'].corr(r['speed']):.2f}")


def main():
    ap = argparse.ArgumentParser(description="Score a new season with recipes fitted on the standard seasons.")
    ap.add_argument("year", type=int)
    year = ap.parse_args().year
    if year in SEASONS:
        raise SystemExit(f"{year} is one of the standard seasons, so it is not a new one.")
    hold = ROOT / f"data/holdout_{year}"
    train = load_plays()
    assert year not in set(train["season"]), f"the standard data already holds {year}: rebuild it without before testing"
    test = new_chances(year, hold)
    y = test[OUTCOME].to_numpy(dtype=float)
    print(f"\nfitted on {len(train):,} chances ({train['season'].min()}-{train['season'].max()}), scored on {len(test):,} from {year}")

    models = {"play type rate only": {k: Recipe((), min_n=1) for k in STARTS}, "original buckets": {k: ORIGINAL for k in STARTS},
              "final recipes": STARTS}
    preds = {name: predict(train, test, r) for name, r in models.items()}
    print(f"\n{'':<22}{'log loss':>9}{'Brier':>8}{'gap pts':>8}")
    for name, p in preds.items():
        print(f"{name:<22}{validate.log_loss(y, p).mean():>9.4f}{validate.brier(y, p).mean():>8.4f}{100 * validate.calibration_gap(y, p):>8.1f}")
    c = validate.compare(test, preds["final recipes"], preds["original buckets"])
    print(f"final - original: {c['change']:+.4f} log loss (negative = final recipes better)")

    p = preds["final recipes"]
    print(f"\n{'play type':<16}{'chances':>8}{'went':>8}{'expected':>10}{'original LL':>13}{'final LL':>10}")
    for kind in STARTS:
        m = (test["opportunity_type"] == kind).to_numpy()
        print(f"{kind:<16}{m.sum():>8,}{y[m].mean():>8.1%}{p[m].mean():>10.1%}"
              f"{validate.log_loss(y[m], preds['original buckets'][m]).mean():>13.4f}{validate.log_loss(y[m], p[m]).mean():>10.4f}")
    print(f"{'ALL':<16}{len(test):>8,}{y.mean():>8.1%}{p.mean():>10.1%}")

    scored = test.assign(expected=p, score=y - p, pct_go=100 * p,
                         pct_safe=100 * predict(train, test, STARTS, "safe_extra_base"),
                         pct_out=100 * predict(train, test, STARTS, "thrown_out"))
    out = hold / "results"
    out.mkdir(exist_ok=True)
    cols = ["season", "gid", "inning", "outs_pre", "opportunity_type", "runner_id", "team", "took_extra_base", "thrown_out",
            "expected", "score", "pct_go", "pct_safe", "pct_out"]
    scored[cols].to_csv(out / "scores_by_play.csv", index=False)
    past = ROOT / "data/processed/percentage_version/scores"
    print(f"\nDo {max(SEASONS)} scores carry over to {year}? correlation of score per chance")
    player_crosswalk.NAMES_CACHE_PATH = hold / "register_names.parquet"      # current names, so new players have one
    names = player_crosswalk.get_names().set_index("key_retro")["name"]
    for unit, name, need in (("team", "team_seasons.csv", 1), ("runner_id", "runner_seasons.csv", 40)):
        # the same columns as the standard files (bucket_model/final.py); runners also get their name
        g = scored.groupby([unit, "season"]).agg(chances=(OUTCOME, "size"), went=(OUTCOME, "sum"), expected=("expected", "sum"),
                                                 score=("score", "sum")).reset_index()
        g["score_per_chance"] = g["score"] / g["chances"]
        g[["expected", "score", "score_per_chance"]] = g[["expected", "score", "score_per_chance"]].round(4)
        if unit == "runner_id":
            g.insert(1, "name", g[unit].map(names))
        g.to_csv(out / name, index=False)
        prev = pd.read_csv(past / name)
        prev = prev[(prev["season"] == max(SEASONS)) & (prev["chances"] >= need)]
        m = g[g["chances"] >= need].merge(prev, on=unit, suffixes=("", "_before"))
        print(f"   {unit:<10} r = {m['score_per_chance'].corr(m['score_per_chance_before']):.2f}  ({len(m)} in both seasons)")
    speed_report(year, hold, train, scored)
    teams = scored.groupby("team")["score"].mean().mul(100).sort_values(ascending=False)
    print("\nteam score per 100, top 5:\n" + teams.head().round(2).to_string() + "\nbottom 5:\n" + teams.tail().round(2).to_string())


if __name__ == "__main__":
    main()
