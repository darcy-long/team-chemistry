"""
Does the fielder's arm strength help predict whether a runner goes? (Exploration, not part of the stat.)

Input:  Baseball Savant's arm strength leaderboard (one row per fielder, all seasons 2021-2026 together, no season
        column), saved by hand as ~/Downloads/arm_strength.csv. Its columns: arm_of / arm_inf (average speed in mph of
        the fielder's throws as an outfielder / infielder), arm_lf / arm_cf / arm_rf (the same by position, only for
        fielders with enough throws there), max_arm_strength (his hardest throw), and the number of throws.
        data/raw/statcast_YYYY.parquet (who fielded the ball: Statcast's fielder_2..fielder_9 at hit_location)
        data/processed/shared/plays_statcast/YYYY.parquet (the chances, from the stat)

What it does:
    1. finds who fielded the ball on each chance (2021-2025, the seasons the leaderboard covers) and his arm
    2. fits the smooth model with and without the arm features, on the same chances, each season predicted by a model
       fitted on the other four, and compares how well they predict what the runners did
    3. scores the runners both ways and compares each with Savant's runner runs

Outputs (data/processed/extra_bases/arm_strength/): chances_with_fielder_arm.parquet, model_comparison.csv,
    runner_agreement.csv, play_examples.csv, summary.txt

Usage (needs scikit-learn, from the repo root):
    .venv/bin/python src/experiments/arm_strength_test.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from archive.extra_bases_smooth import extra_bases_statcast as m
from archive.extra_bases_smooth import smooth_model as sm
from data_processing.paths import EXTRA_BASES_PROCESSED_DIR, REPO_ROOT as REPO

ARM_FILE = Path.home() / "Downloads" / "arm_strength.csv"
OUT_DIR = EXTRA_BASES_PROCESSED_DIR / "arm_strength"
SEASONS = [2021, 2022, 2023, 2024, 2025]
KEY = ["gid", "inning", "top_bot", "batter", "event", "outs_pre"]
ARM_FEATURES = ["fielder_arm", "fielder_max_arm"]


def load_arms():
    arms = pd.read_csv(ARM_FILE, encoding="utf-8-sig")
    return arms[["player_id", "fielder_name", "arm_of", "arm_inf", "arm_overall", "max_arm_strength",
                 "total_throws"]].rename(columns={"player_id": "fielder_id"})


def fielders_for_season(year):
    """One row per (game_pk, at_bat_number): the id of the player who fielded the ball (Statcast's fielder_N for
    N = hit_location, on the last pitch of the plate appearance)."""
    cols = ["game_pk", "at_bat_number", "pitch_number", "hit_location"] + [f"fielder_{n}" for n in range(2, 10)]
    sc = pd.read_parquet(m.REPO / "data" / "raw" / f"statcast_{year}.parquet", columns=cols)
    last = sc.sort_values(["game_pk", "at_bat_number", "pitch_number"]).groupby(["game_pk", "at_bat_number"]).tail(1)
    pos = last["hit_location"].to_numpy(dtype=float)
    fielder = np.full(len(last), np.nan)
    for n in range(2, 10):
        fielder = np.where(pos == n, last[f"fielder_{n}"].to_numpy(dtype=float), fielder)
    out = last[["game_pk", "at_bat_number"]].copy()
    out["fielder_id"], out["hit_location"] = fielder, pos
    return out


def chances_with_fielders():
    opps = m.build_opportunities()
    opps = opps[opps["season"].isin(SEASONS)].reset_index(drop=True)
    ids = []
    for year in SEASONS:
        plays = pd.read_parquet(m.PLAYS_DIR / f"{year}.parquet", columns=KEY + ["game_pk", "at_bat_number"])
        ids.append(plays.drop_duplicates(KEY))
    opps = opps.merge(pd.concat(ids), on=KEY, how="left")
    fielders = pd.concat([fielders_for_season(y) for y in SEASONS])
    opps = opps.merge(fielders, on=["game_pk", "at_bat_number"], how="left")
    opps = opps.merge(load_arms(), on="fielder_id", how="left")
    outfield = opps["hit_location"].isin([7, 8, 9])
    # the arm of the position group he fielded this ball at (outfield or infield; his overall arm if he has too few
    # throws there), and his hardest throw. Fielders with fewer than about 50 throws are not on the leaderboard: no value.
    group_arm = np.where(outfield, opps["arm_of"], opps["arm_inf"])
    opps["fielder_arm"] = np.where(np.isnan(group_arm), opps["arm_overall"], group_arm)
    opps["fielder_max_arm"] = opps["max_arm_strength"]
    return opps


def flat_scores(opps, p_safe, p_out):
    """Savant-like flat scores (+0.25 for an extra base, -0.70 for a thrown out) from the given odds."""
    actual = np.where(opps["thrown_out"] == 1, -0.70, np.where(opps["took_extra_base"] == 1, 0.25, 0.0))
    return actual - (p_safe * 0.25 - p_out * 0.70)


def evaluate(chances):
    sm.FEATURE_GROUPS["arm"] = ARM_FEATURES
    k = chances.reset_index(drop=True)
    feats = sm.make_features(k)
    for col in ARM_FEATURES:
        feats[col] = k[col].to_numpy(dtype=float)
    odds = {
        "without arm": sm.smooth_odds(k, groups=sm.SMOOTH_GROUPS, features=feats),
        "with arm": sm.smooth_odds(k, groups=sm.SMOOTH_GROUPS + ("arm",), features=feats),
    }
    return k, odds


def loss_table(k, odds):
    known = k["fielder_arm"].notna()
    rows = []
    groups = {"all chances": np.ones(len(k), bool), "fielder's arm known": known.to_numpy(), "arm not known": ~known.to_numpy()}
    kinds = {"all kinds": np.ones(len(k), bool)}
    kinds.update({kind: (k["opportunity_type"] == kind).to_numpy() for kind in sorted(k["opportunity_type"].unique())})
    for gname, gmask in groups.items():
        for kname, kmask in kinds.items():
            mask = gmask & kmask
            sub = k[mask]
            row = {"chances": gname, "kind": kname, "n": int(mask.sum())}
            for label, o in odds.items():
                row[label] = sm.three_way_log_loss(sub, o.loc[mask, "p_safe"], o.loc[mask, "p_out"])
            row["improvement"] = row["without arm"] - row["with arm"]
            row["improvement_pct"] = row["improvement"] / row["without arm"] * 100
            rows.append(row)
    return pd.DataFrame(rows)


def runner_agreement(k, odds):
    """Runner-season flat totals with each set of odds against Savant's runner_runs."""
    k = m.add_runner_info(k)
    savant = pd.concat([pd.read_csv(f, encoding="utf-8-sig").assign(season=int(f.stem[-4:]))
                        for f in sorted((REPO / "data" / "extra_bases_statcast").glob("base_running_*.csv"))])
    savant = savant[(savant["n_opp_xb"] >= 50) & savant["season"].isin(SEASONS)]
    rows = []
    for label, o in odds.items():
        d = k.assign(score=flat_scores(k, o["p_safe"].to_numpy(), o["p_out"].to_numpy()))
        g = d.groupby(["mlbam_id", "season"]).agg(total=("score", "sum"), n=("score", "size")).reset_index()
        x = g.merge(savant, left_on=["mlbam_id", "season"], right_on=["entity_id", "season"])
        x = x[x["n"] >= 50]
        rows.append({"odds": label, "runner_seasons": len(x), "correlation": x["total"].corr(x["runner_runs"]),
                     "rank_correlation": x["total"].rank().corr(x["runner_runs"].rank())})
        g.assign(odds=label).to_parquet(OUT_DIR / f"runner_season_totals_{label.replace(' ', '_')}.parquet", index=False)
    return pd.DataFrame(rows)


def observed_go_rates(k):
    """Among runner chances the outfielder fielded, how often runners went by the size of the fielder's arm, compared
    within the same kind and throw-distance bin (so a long throw is not mistaken for a weak arm)."""
    d = k[(~k["opportunity_type"].str.startswith("batter")) & k["hit_location"].isin([7, 8, 9]) & k["fielder_arm"].notna()].copy()
    d["arm_third"] = pd.qcut(d["fielder_arm"], 3, labels=["weak arm", "middle", "strong arm"])
    g = d.groupby(["opportunity_type", "throw_dist_bin", "arm_third"], observed=True)["took_extra_base"].agg(["mean", "size"]).reset_index()
    wide = g.pivot_table(index=["opportunity_type", "throw_dist_bin"], columns="arm_third", values="mean", observed=True)
    size = g.pivot_table(index=["opportunity_type", "throw_dist_bin"], columns="arm_third", values="size", observed=True)
    w = size.min(axis=1)
    out = d.groupby(["opportunity_type", "arm_third"], observed=True)["took_extra_base"].agg(["mean", "size"]).unstack()
    diff = ((wide["strong arm"] - wide["weak arm"]) * w).groupby(level=0).sum() / w.groupby(level=0).sum()
    return out, diff


def examples(k, odds):
    keys = {"Moreno (1st to 3rd, 2024-07-05)": (745398, "S7/G56.1-3"), "Amaya (scored from 1st, 2024-05-05)": (746883, "D8/L89D+.2-H;1-H")}
    rows = []
    for name, (game, event) in keys.items():
        i = k.index[(k["game_pk"] == game) & (k["event"] == event)][0]
        row = {"play": name, "fielder": k.loc[i, "fielder_name"], "fielder_arm_mph": k.loc[i, "fielder_arm"]}
        for label, o in odds.items():
            row[f"go % ({label})"] = o.loc[i, "p_attempt"] * 100
            row[f"safe once he goes % ({label})"] = o.loc[i, "p_success"] * 100
            row[f"flat score ({label})"] = flat_scores(k.loc[[i]], o.loc[[i], "p_safe"].to_numpy(), o.loc[[i], "p_out"].to_numpy())[0]
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chances = chances_with_fielders()
    chances.to_parquet(OUT_DIR / "chances_with_fielder_arm.parquet", index=False)
    known = chances["fielder_arm"].notna()
    lines = [f"{len(chances):,} chances in {SEASONS[0]}-{SEASONS[-1]}; fielder known for {chances['fielder_id'].notna().mean():.1%}; "
             f"his arm known for {known.mean():.1%} (the leaderboard lists {load_arms()['fielder_id'].nunique()} fielders)"]
    k, odds = evaluate(chances)
    table = loss_table(k, odds)
    table.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    agree = runner_agreement(k, odds)
    agree.to_csv(OUT_DIR / "runner_agreement.csv", index=False)
    ex = examples(k, odds)
    ex.to_csv(OUT_DIR / "play_examples.csv", index=False)
    by_arm, diff = observed_go_rates(k)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    lines += ["", "Three-way log loss (lower is better), each season predicted from the other four:",
              table.round(4).to_string(index=False), "", "Runner-seasons against Savant (flat scores):", agree.round(4).to_string(index=False),
              "", "Two plays:", ex.round(3).to_string(index=False),
              "", "Observed: go rate by the outfielder's arm (thirds), runner chances:", by_arm.round(3).to_string(),
              "", "Strong-arm minus weak-arm go rate, same kind and throw distance:", diff.round(4).to_string()]
    (OUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
