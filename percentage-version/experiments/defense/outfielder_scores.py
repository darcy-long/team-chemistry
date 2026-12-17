"""EXPERIMENT: an initial outfielder score, from the fielder's side of the Extra Base Attempts Above Expected chances. Run from the repo root:
    .venv/bin/python percentage-version/experiments/defense/outfielder_scores.py [--speed ignore|adjust] [--min-chances 150]

Separate from the stat: it only READS the finished scores and chances and the raw Statcast fielder IDs, and writes to
data/processed/percentage_version/defense/. Nothing in src/bucket_model, the final model or the pages is used or changed.

Per chance (only balls fielded by a named outfielder, hit_location 7/8/9):
    runners_held = expected chance of going - went     positive = the runner stayed put more than a typical runner would
    thrown_out_vs_expected      = thrown out - expected thrown out    positive = more runners thrown out than expected
They are reported separately and not added together. Results are
given for all outfield positions together and also by position (LF, CF, RF), each compared with the same position's average. Each is averaged per outfielder, then shrunk toward 0 as if he had
SHRINK extra average chances: score = mean x n / (n + SHRINK).
--speed ignore (default) uses the standard expected chances, with no runner-speed adjustment, for both scores. --speed adjust
swaps in the speed-adjusted expected chance of going (run_model.py scores --speed adjust first); expected thrown out stays the
standard one (the chances file has one version), so only runners held changes. The two versions give almost the same results.
Limits: shifts and starting depth are not in the data, so positioning is credited to the player; infield-fielded balls have
no outfielder; an outfielder's score is mixed with his team's catcher and infield."""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from data_processing.paths import PLAYS_STATCAST_DIR, RAW_DIR  # noqa: E402
from fielders import attach_outfielder, lookup_for_season  # noqa: E402

PV = ROOT / "data/processed/percentage_version"
OUT = PV / "defense"
SHRINK = 40.0
KEY = ["season", "gid", "opportunity_type", "runner_id", "inning", "outs_pre"]


def shrunk(mean, n, k=SHRINK):
    return mean * n / (n + k)


def play_scores(d):
    """Per-chance fielder scores. d needs expected (chance of going), pct_out (expected thrown out, in %), took_extra_base, thrown_out."""
    return d.assign(runners_held=d["expected"] - d["took_extra_base"], thrown_out_vs_expected=d["thrown_out"] - d["pct_out"] / 100)


def summarize(d, by, k=SHRINK):
    g = d.groupby(by).agg(chances=("runners_held", "size"), runners_held=("runners_held", "mean"), thrown_out_vs_expected=("thrown_out_vs_expected", "mean")).reset_index()
    for c in ("runners_held", "thrown_out_vs_expected"):
        g[c + "_per100"] = 100 * g[c]
        g[c + "_shrunk_per100"] = 100 * shrunk(g[c], g["chances"], k)
    return g.drop(columns=["runners_held", "thrown_out_vs_expected"])


def center_by_position(d):
    """Subtract the league average at the same position from each chance's two scores, so 0 = an average left fielder for
    balls in left, an average center fielder for balls in center, and so on."""
    cols = ["runners_held", "thrown_out_vs_expected"]
    return d.assign(**(d[cols] - d.groupby("position")[cols].transform("mean")))


def repeatability(seasons, column, min_chances=40):
    """Correlation of a fielder's score with his own next season, for fielders with min_chances in both."""
    g = seasons[seasons["chances"] >= min_chances][["fielder_id", "season", column]]
    nxt = g.assign(season=g["season"] - 1)
    pairs = g.merge(nxt, on=["fielder_id", "season"], suffixes=("", "_next"))
    return pairs[column].corr(pairs[column + "_next"]), len(pairs)


def load_chances(speed):
    chances = pd.read_csv(PV / "opportunities_bucketed.csv")
    scores = pd.read_csv(PV / ("scores_ownspeed" if speed == "adjust" else "scores") / "scores_by_play.csv")[[*KEY, "expected"]]
    chances = chances[~chances.duplicated(KEY, keep=False)]      # the same key twice is ambiguous: dropped from both
    scores = scores[~scores.duplicated(KEY, keep=False)]
    return chances.merge(scores, on=KEY, how="inner", validate="one_to_one")


def with_fielders(chances):
    lookups = []
    for season in sorted(chances["season"].unique()):
        raw = pd.read_parquet(RAW_DIR / f"statcast_{season}.parquet",
                              columns=["game_pk", "at_bat_number", "type", "hit_location", "fielder_7", "fielder_8", "fielder_9"])
        plays = pd.read_parquet(PLAYS_STATCAST_DIR / f"{season}.parquet", columns=["gid", "inning", "outs_pre", "event",
                                "sc_launch_speed", "sc_launch_angle", "game_pk", "at_bat_number"])
        lookups.append(lookup_for_season(raw, plays))
    return attach_outfielder(chances, lookups)


def names():
    x = pd.read_parquet(RAW_DIR / "register_crosswalk.parquet")[["key_mlbam", "key_retro"]]
    n = pd.read_parquet(RAW_DIR / "register_names.parquet")
    return x.merge(n, on="key_retro").drop_duplicates("key_mlbam").set_index("key_mlbam")["name"]


def main():
    ap = argparse.ArgumentParser(description="Initial outfielder scores (experiment).")
    ap.add_argument("--speed", choices=["ignore", "adjust"], default="ignore")
    ap.add_argument("--min-chances", type=int, default=150, help="career chances needed to be listed in the printed leaderboards")
    args = ap.parse_args()

    chances = load_chances(args.speed)
    d = with_fielders(chances)
    print(f"{len(chances):,} chances; {d['fielder_id'].notna().mean():.1%} have a named outfielder")
    d = play_scores(d.dropna(subset=["fielder_id"]).assign(fielder_id=lambda x: x["fielder_id"].astype(int)))
    OUT.mkdir(parents=True, exist_ok=True)
    seasons, career = summarize(d, ["fielder_id", "season"]), summarize(d, "fielder_id")
    nm = names()
    for t in (seasons, career):
        t.insert(1, "name", t["fielder_id"].map(nm))
    by_pos = center_by_position(d)
    pos_seasons, pos_career = summarize(by_pos, ["position", "fielder_id", "season"]), summarize(by_pos, ["position", "fielder_id"])
    for t in (pos_seasons, pos_career):
        t.insert(2, "name", t["fielder_id"].map(nm))
    pos_seasons.to_csv(OUT / "outfielder_seasons_by_position.csv", index=False)
    pos_career.to_csv(OUT / "outfielder_career_by_position.csv", index=False)
    seasons.to_csv(OUT / "outfielder_seasons.csv", index=False)
    career.to_csv(OUT / "outfielder_career.csv", index=False)
    print(f"{len(career):,} outfielders, {len(seasons):,} outfielder-seasons; wrote {OUT.relative_to(ROOT)}/")

    print("\nDoes the score repeat? correlation with the same fielder's next season (40+ chances both years)")
    for c in ("runners_held_per100", "thrown_out_vs_expected_per100"):
        r, n = repeatability(seasons, c)
        print(f"   {c:<20} r = {r:.2f}  ({n} pairs)")

    big = career[career["chances"] >= args.min_chances].sort_values("runners_held_shrunk_per100", ascending=False)
    cols = ["name", "chances", "runners_held_per100", "runners_held_shrunk_per100", "thrown_out_vs_expected_per100"]
    print(f"\nCAREER RUNNERS HELD ({len(big)} outfielders with {args.min_chances}+ chances; positive = runners stayed put). Top 10:")
    print(big[cols].head(10).round(2).to_string(index=False))
    print("Bottom 10:")
    print(big[cols].tail(10).round(2).to_string(index=False))

    print(f"\n\nBY POSITION (compared only with the same position; {args.min_chances}+ chances at that position; 0 = average there)")
    avg = d.groupby("position")[["runners_held", "thrown_out_vs_expected"]].mean() * 100
    print("position averages before centering, per 100:\n" + avg.round(2).to_string())
    for pos in ("LF", "CF", "RF"):
        p = pos_career[(pos_career["position"] == pos) & (pos_career["chances"] >= args.min_chances)]
        for column, title in (("runners_held_shrunk_per100", "runners held"), ("thrown_out_vs_expected_shrunk_per100", "thrown out vs expected")):
            s = p.sort_values(column, ascending=False)[["name", "chances", column]]
            print(f"\n{pos}, {title} ({len(s)} fielders). Top 8:\n" + s.head(8).round(2).to_string(index=False))
            print(f"{pos} bottom 5:\n" + s.tail(5).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
