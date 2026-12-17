"""
Scoring, always out of sample, and always through model.train_kind / predict_kind.

    cross_validate   each season predicted by a model trained on the other seasons
    compare          how different two sets of predictions are, with an uncertainty range
    reliability      does a team's or runner's score this season say anything about next season?
"""

import numpy as np
import pandas as pd

from bucket_model.model import OUTCOME, predict_kind, train_kind

CLIP = 0.01           # predictions are scored inside 1%..99%, so one sure-and-wrong bucket is not an infinite penalty


def cross_validate(plays, recipe, outcome=OUTCOME):
    """Out-of-sample chance of going for one play type's plays. Cut points are re-learned in every fold."""
    p = pd.Series(np.nan, index=plays.index)
    for season in sorted(plays["season"].unique()):
        test = plays["season"] == season
        p[test] = predict_kind(train_kind(plays[~test], recipe, outcome), plays[test])
    return p


def log_loss(y, p):
    """Per play. Lower is better."""
    p = np.clip(p, CLIP, 1 - CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(y, p):
    """Per play: squared miss. A second opinion that does not depend on CLIP."""
    return (y - p) ** 2


def calibration_gap(y, p, groups=10):
    """Average |predicted - actual| over equal-sized groups of plays ordered by prediction."""
    t = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    t["g"] = pd.qcut(t["p"].rank(method="first"), groups, labels=False)
    means = t.groupby("g")[["y", "p"]].mean()
    return float((means["y"] - means["p"]).abs().mean())


def compare(plays, p_new, p_old, score=log_loss):
    """Change in score going from p_old to p_new (negative = better).
    Returns change, low, high (a 95% range) and seasons_better / seasons.
    The range treats each GAME as one piece of evidence, because plays in a game are not independent. It describes
    sampling noise only: it does not allow for having tried several recipes."""
    y = plays[OUTCOME].to_numpy(dtype=float)
    diff = pd.Series(score(y, np.asarray(p_new)) - score(y, np.asarray(p_old)), index=plays.index)
    change = diff.mean()
    by_game = (diff - change).groupby(plays["gid"]).sum()
    games = len(by_game)
    error = np.sqrt((by_game ** 2).sum() * games / (games - 1)) / len(diff)
    by_season = diff.groupby(plays["season"]).mean()
    return {"change": change, "low": change - 1.96 * error, "high": change + 1.96 * error,
            "seasons_better": int((by_season < -1e-12).sum()), "seasons": len(by_season)}


def reliability(plays, p, unit, min_chances):
    """Score = went - expected, averaged per unit-season. Returns (correlation with the same unit's next season,
    number of pairs). p must be out of sample. 2019 and 2021 are not paired (2020 is not in the data)."""
    t = plays[[unit, "season"]].assign(r=plays[OUTCOME] - p)
    g = t.groupby([unit, "season"])["r"].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= min_chances]
    following = g.assign(season=g["season"] - 1)
    pairs = g.merge(following, on=[unit, "season"], suffixes=("", "_next"))
    return pairs["mean"].corr(pairs["mean_next"]), len(pairs)
