"""
A smooth model for the odds of each result of a chance, as an alternative to the buckets.

The bucket model (extra_bases_statcast.py) gives every chance in a situation the same odds. This model
instead predicts the odds from the chance's own details, so two chances in the same bucket can differ:
where the ball was and how far the throw is, how hard and how high it was hit, who else is on base, and so on.
The buckets are not changed or replaced: this is a separate module, and nothing here runs unless asked for.

Two models for each kind of chance, the way Savant describes theirs:
    P(attempt)            did the runner go for the extra base (thrown out counts as going)
    P(safe | attempt)     given that he went, did he make it
and the odds the scorer needs follow from them:
    p_safe = P(attempt) x P(safe | attempt)        p_out = P(attempt) x (1 - P(safe | attempt))
(held = 1 - P(attempt)). These are the same p_safe and p_out the bucket version computes.

Each model is a gradient-boosted tree model (scikit-learn's HistGradientBoostingClassifier). A longer throw
can only make going and being safe more likely, so throw distance is constrained to push the odds up, never
down. Features come in groups (FEATURE_GROUPS) so each can be tested on its own. By default the runner's own speed
and identity are not used: the stat stays speed-neutral. The opt-in "speed" group adds his sprint speed that season
(ft/s), so each runner is compared with runners of his own speed (more speed can only make going and being safe
more likely).

Every prediction is out of sample: each season's odds come from a model fitted on the other seasons only
(like extra_bases_statcast.leave_one_season_out_expected), so a play never helps set its own odds.

Needs scikit-learn, which is imported only when a model is fitted (so the rest of the project runs without it).
In this repo it is installed in .venv: run  .venv/bin/python ...

Training and predicting are separate:
    model = train(opps_train, groups)           fit both models for each kind of chance
    save(model, path) ; model = load(path)      keep it for later (needs joblib, which comes with scikit-learn)
    odds = predict(model, any_opps)             p_attempt, p_success, p_safe, p_out for any chances

Public pieces:
    make_features(opps, vocabulary)             the feature table (one row per chance)
    smooth_odds(opps, groups)                   out-of-sample p_attempt, p_success, p_safe, p_out
    bucket_odds(opps, bucket_cols)              the same four columns from buckets, for comparison
    three_way_log_loss(opps, p_safe, p_out)     how well odds fit what happened (lower is better)
"""

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data_processing.build_opportunities import FEET_PER_PIXEL, HOME_X, HOME_Y

# scikit-learn prints this warning once per model fit (about 120 per run) about how it passes its settings to the
# worker threads. It does not change any result, so it is silenced.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning)

# Features, in groups that are added one at a time when comparing. "base" is roughly what the buckets use.
FEATURE_GROUPS = {
    "base": ["throw_dist", "outs_pre", "hittype"],
    "location": ["hc_x_ft", "hc_y_ft", "angle", "home_dist", "fielder_pos"],
    "batted_ball": ["launch_speed", "launch_angle", "hang_time", "hit_distance"],
    "context": ["on1", "on2", "on3", "bat_left", "season"],
    "park": ["park"],
    "speed": ["sprint_speed"],   # opt-in (needs build_opportunities(with_speed=True)); not in SMOOTH_GROUPS
}
SMOOTH_GROUPS = ("base", "location", "batted_ball", "context")   # the best set in evaluate_smooth.py (park added nothing)
CATEGORICAL = ["hittype", "fielder_pos", "park"]
MONOTONIC_UP = ["throw_dist", "sprint_speed"]   # a longer throw / a faster runner never makes going / being safe less likely


def _float(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def make_features(opps, vocabulary=None):
    """One row per chance: every feature in FEATURE_GROUPS (categories as integer codes).
    vocabulary = {column: list of categories} fixes which code each category gets: pass the one a model was trained
    with (train and predict do this). Without it the codes come from the categories in opps itself.
    A category that is not in the vocabulary becomes missing. opps comes from extra_bases_statcast.build_opportunities (it needs throw_dist, hang_time, fielder_pos)."""
    f = _raw_features(opps)
    vocabulary = vocabulary or _vocabulary(f)
    for col in CATEGORICAL:
        codes = pd.Index(vocabulary[col]).get_indexer(f[col]).astype("float64")   # -1 = not in it
        f[col] = np.where(codes < 0, np.nan, codes)
    return f


def _vocabulary(raw):
    return {col: list(pd.Categorical(raw[col]).categories) for col in CATEGORICAL}


def category_vocabulary(opps):
    """Which categories exist in these chances, for each categorical feature. Uses no outcomes."""
    return _vocabulary(_raw_features(opps))


def _raw_features(opps):
    """The features before categories are turned into codes."""
    x = (_float(opps["sc_hc_x"]) - HOME_X) * FEET_PER_PIXEL
    y = (HOME_Y - _float(opps["sc_hc_y"])) * FEET_PER_PIXEL
    f = pd.DataFrame(index=opps.index)
    f["throw_dist"] = _float(opps["throw_dist"])
    f["outs_pre"] = opps["outs_pre"].to_numpy(dtype="float64")
    f["hittype"] = opps["hittype"].fillna("Unknown").to_numpy()
    f["hc_x_ft"], f["hc_y_ft"] = x, y
    f["angle"] = np.degrees(np.arctan2(x, y))        # off straightaway center; negative = left field side
    f["home_dist"] = np.hypot(x, y)
    f["fielder_pos"] = opps["fielder_pos"].fillna("Unknown").to_numpy()
    f["launch_speed"] = _float(opps["sc_launch_speed"])
    f["launch_angle"] = _float(opps["sc_launch_angle"])
    f["hang_time"] = _float(opps["hang_time"])
    f["hit_distance"] = _float(opps["sc_hit_distance_sc"])
    for base in (1, 2, 3):
        f[f"on{base}"] = opps[f"br{base}_pre"].notna().to_numpy(dtype="float64")
    f["bat_left"] = (opps["bathand"] == "L").to_numpy(dtype="float64")
    f["season"] = opps["season"].to_numpy(dtype="float64")
    f["park"] = opps["site"].fillna("Unknown").to_numpy()
    f["sprint_speed"] = _float(opps["sprint_speed"]) if "sprint_speed" in opps.columns else np.nan
    return f


def feature_columns(groups):
    return [c for g in groups for c in FEATURE_GROUPS[g]]


def _model(columns, stage):
    from sklearn.ensemble import HistGradientBoostingClassifier
    small = stage == "success"   # far fewer thrown outs than attempts: fewer, smaller trees
    return HistGradientBoostingClassifier(
        max_iter=60 if small else 150, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=60 if small else 100, l2_regularization=1.0,
        categorical_features=[c in CATEGORICAL for c in columns],
        monotonic_cst={c: 1 for c in MONOTONIC_UP if c in columns}, random_state=0)


def _fit(X, y, columns, stage):
    """A fitted model, or just the number when every training result is the same (nothing to learn)."""
    if y.nunique() < 2:
        return float(y.iloc[0]) if len(y) else 0.5
    return _model(columns, stage).fit(X[columns], y)


def _predict(model, X, columns):
    if isinstance(model, float):
        return np.full(len(X), model)
    return model.predict_proba(X[columns])[:, 1]


def _fit_pair(features, opps, rows, columns):
    """The attempt model and the safe-given-attempt model, fitted on these rows."""
    attempt = opps.loc[rows, "took_extra_base"].astype(int)
    safe = (opps.loc[rows, "took_extra_base"] - opps.loc[rows, "thrown_out"]).astype(int)
    went = attempt.index[attempt == 1]
    return (_fit(features.loc[rows], attempt, columns, "attempt"),
            _fit(features.loc[went], safe.loc[went], columns, "success"))


def _with_totals(out):
    out["p_safe"] = out["p_attempt"] * out["p_success"]
    out["p_out"] = out["p_attempt"] * (1 - out["p_success"])
    return out


@dataclass
class SmoothModel:
    """Everything needed to predict later: the features used, the category codes, and the models by kind."""
    columns: list
    vocabulary: dict
    models: dict          # kind of chance -> (attempt model, safe-given-attempt model)


def train(opps, groups=SMOOTH_GROUPS, vocabulary=None):
    """Fit the two models for each kind of chance on these chances."""
    vocabulary = vocabulary or category_vocabulary(opps)
    features, columns = make_features(opps, vocabulary), feature_columns(groups)
    models = {kind: _fit_pair(features, opps, rows, columns)
              for kind, rows in opps.groupby("opportunity_type").groups.items()}
    return SmoothModel(columns, vocabulary, models)


def predict(model, opps):
    """p_attempt, p_success, p_safe, p_out for any chances (same index as opps). Needs no outcomes."""
    unknown = set(opps["opportunity_type"]) - set(model.models)
    if unknown:
        raise ValueError(f"the model was not trained on these kinds of chance: {sorted(unknown)}")
    features = make_features(opps, model.vocabulary)
    out = pd.DataFrame(index=opps.index, columns=["p_attempt", "p_success"], dtype="float64")
    for kind, rows in opps.groupby("opportunity_type").groups.items():
        attempt, success = model.models[kind]
        out.loc[rows, "p_attempt"] = _predict(attempt, features.loc[rows], model.columns)
        out.loc[rows, "p_success"] = _predict(success, features.loc[rows], model.columns)
    return _with_totals(out)


def save(model, path):
    import joblib
    joblib.dump(model, path)


def load(path):
    """Only load model files you made yourself: loading one can run code."""
    import joblib
    return joblib.load(path)


def smooth_odds(opps, groups=("base",), features=None, verbose=False):
    """Out-of-sample odds from the smooth model, one row per chance (same index as opps):
    p_attempt, p_success (given an attempt), p_safe, p_out. Fitted separately for each kind of chance,
    each season predicted by a model fitted on the other seasons."""
    f = make_features(opps) if features is None else features
    columns = feature_columns(groups)
    out = pd.DataFrame(index=opps.index, columns=["p_attempt", "p_success"], dtype="float64")
    for kind, rows in opps.groupby("opportunity_type").groups.items():
        if verbose:
            print(f"  {kind}: seasons ", end="", flush=True)
        for season in sorted(opps.loc[rows, "season"].unique()):
            test = rows[(opps.loc[rows, "season"] == season).to_numpy()]
            train_rows = rows[(opps.loc[rows, "season"] != season).to_numpy()]
            attempt, success = _fit_pair(f, opps, train_rows, columns)
            out.loc[test, "p_attempt"] = _predict(attempt, f.loc[test], columns)
            out.loc[test, "p_success"] = _predict(success, f.loc[test], columns)
            if verbose:
                print(season, end=" ", flush=True)
        if verbose:
            print("done")
    return _with_totals(out)


def bucket_odds(opps, bucket_cols):
    """The bucket model's odds, out of sample the same way: a chance's odds are the rates of its bucket in the
    other seasons (a bucket never seen there falls back to its kind's rate). Same four columns as smooth_odds."""
    attempt = opps["took_extra_base"].astype(int)
    safe = (opps["took_extra_base"] - opps["thrown_out"]).astype(int)
    out = pd.DataFrame(index=opps.index, columns=["p_attempt", "p_success"], dtype="float64")
    for season in sorted(opps["season"].unique()):
        train = opps[opps["season"] != season]
        test = opps[opps["season"] == season]
        went = train[attempt.loc[train.index] == 1]
        for col, y_all, fit_rows in (("p_attempt", attempt, train), ("p_success", safe, went)):
            y = y_all.loc[fit_rows.index]
            by_bucket = y.groupby([fit_rows[c] for c in bucket_cols]).mean().rename("p")
            by_kind = y.groupby(fit_rows["opportunity_type"]).mean()
            p = test[bucket_cols].merge(by_bucket.reset_index(), on=bucket_cols, how="left")["p"].to_numpy()
            fallback = test["opportunity_type"].map(by_kind).to_numpy()
            out.loc[test.index, col] = np.where(np.isnan(p), fallback, p)
    out["p_safe"] = out["p_attempt"] * out["p_success"]
    out["p_out"] = out["p_attempt"] * (1 - out["p_success"])
    return out


def three_way_log_loss(opps, p_safe, p_out):
    """Mean of -log(probability given to what happened: safe, thrown out, or held) for each chance.
    Lower is better. A model that gave every chance the same odds would score the entropy of the three results."""
    p_safe, p_out = np.asarray(p_safe, dtype=float), np.asarray(p_out, dtype=float)
    went_out = opps["thrown_out"].to_numpy() == 1
    went_safe = (opps["took_extra_base"].to_numpy() == 1) & ~went_out
    p = np.where(went_out, p_out, np.where(went_safe, p_safe, 1 - p_safe - p_out))
    return float(-np.log(np.clip(p, 1e-6, 1)).mean())
