"""
The bucket model: train and predict.

    model = train(train_plays, {kind: Recipe, ...})
    p = predict(model, any_plays)          # chance (0 to 1) that the runner goes for it
    save(model, path) ; model = load(path)

Everything the model knows comes from the training plays: the cut points of equal-sized groups, which categories
exist, and each bucket's counts. predict() never looks at outcomes.

With recipe.soft = (-5, 5) the throw-distance cuts are also moved by each amount (in feet) to make one bucket table per
shift, and the chance is the average of the tables. The model's own tables and encoding (used to label buckets and describe
their sizes) are the unshifted ones; only predict_kind uses the shifted tables.

A bucket with fewer than recipe.min_n training plays uses the broader bucket (FALLBACK) instead, and if that has
none, the play type's overall rate. With recipe.shrink = m > 0, every bucket is also pulled toward the broader bucket
as if it had m extra plays at that rate: (went + m * broader rate) / (plays + m).

With recipe.drop_order as well, the broader rate is itself shrunk toward a still broader bucket, and so on: a ladder from
the full bucket down (dropping the variables in drop_order, first one first) to the play type's overall rate.
"""

import json
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from bucket_model.recipes import Recipe

FALLBACK = ("outs_pre", "hittype")
OUTCOME = "took_extra_base"


@dataclass
class Table:
    """Counts for one set of columns."""
    columns: tuple
    keys: np.ndarray        # sorted bucket numbers seen in training
    n: np.ndarray           # plays in each
    went: np.ndarray        # of those, how many went

    def look_up(self, keys):
        """(plays, went) of each key's bucket; zeros for a bucket never seen."""
        i = np.clip(np.searchsorted(self.keys, keys), 0, len(self.keys) - 1)
        seen = self.keys[i] == keys
        return np.where(seen, self.n[i], 0), np.where(seen, self.went[i], 0)


@dataclass
class KindModel:
    recipe: Recipe
    encoding: dict          # column -> ("cuts", edges) or ("categories", list)
    fine: Table
    broad: Table
    rate: float             # the play type's overall rate
    ladder: tuple = ()      # Tables from the full bucket to the broadest, when the recipe has a drop_order and shrink
    parts: tuple = ()       # with recipe.soft: one KindModel per shift of the throw cuts; the chance is their average


def _learn_encoding(plays, column, cut):
    """How this column will be turned into numbers, decided from the training plays only."""
    if cut is None:
        return "categories", sorted(plays[column].dropna().unique().tolist())
    if isinstance(cut, int):
        values = plays[column].dropna()
        return "cuts", np.unique(np.quantile(values, np.arange(1, cut) / cut)).tolist()
    return "cuts", sorted(float(v) for v in cut)


def _codes(values, encoding):
    """(code of each play, number of possible codes). The last code means missing or never seen."""
    how, what = encoding
    if how == "categories":
        codes = pd.Index(what).get_indexer(values)
        return np.where(codes < 0, len(what), codes), len(what) + 1
    numbers = values.to_numpy(dtype=float)
    codes = np.searchsorted(what, numbers, side="left")        # a value on a cut goes in the lower group
    return np.where(np.isnan(numbers), len(what) + 1, codes), len(what) + 2


def _keys(plays, columns, encoding):
    """One number per play naming its bucket."""
    keys = np.zeros(len(plays), dtype=np.int64)
    for column in columns:
        codes, size = _codes(plays[column], encoding[column])
        keys = keys * size + codes
    return keys


def _count(plays, columns, encoding, outcome=OUTCOME):
    keys, inverse = np.unique(_keys(plays, columns, encoding), return_inverse=True)
    return Table(tuple(columns), keys, np.bincount(inverse),
                 np.bincount(inverse, weights=plays[outcome].to_numpy(dtype=float)))


def ladder_levels(recipe):
    """The column sets from the full bucket to the broadest: drop_order says which variable goes first."""
    remaining = list(recipe.columns)
    levels = [tuple(remaining)]
    for column in recipe.drop_order:
        if column in remaining and len(remaining) > 1:
            remaining.remove(column)
            levels.append(tuple(remaining))
    return levels


def train_kind(plays, recipe, outcome=OUTCOME):
    """Fit one play type's buckets. outcome is the 0/1 column being predicted (went, by default)."""
    if recipe.soft:
        base = train_kind(plays, replace(recipe, soft=()), outcome)
        edges = base.encoding["throw_dist"][1]
        parts = tuple(train_kind(plays, replace(recipe, soft=(), cuts={**recipe.cuts, "throw_dist": tuple(float(e) + shift for e in edges)}),
                                 outcome) for shift in recipe.soft)
        return replace(base, recipe=recipe, parts=parts)
    fallback = FALLBACK if recipe.fallback is None else recipe.fallback
    columns = dict.fromkeys([*recipe.columns, *fallback])
    encoding = {c: _learn_encoding(plays, c, recipe.cuts.get(c) if c in recipe.columns else None) for c in columns}
    ladder = tuple(_count(plays, level, encoding, outcome) for level in ladder_levels(recipe)) if recipe.shrink and recipe.drop_order else ()
    return KindModel(recipe, encoding, _count(plays, recipe.columns, encoding, outcome), _count(plays, fallback, encoding, outcome),
                     float(plays[outcome].mean()), ladder)


def labels(model, plays):
    """Each play's bucket as readable labels, one column per variable in the recipe: the category (a hit type, a zone), or
    the number of the group for a number (0 = the lowest), or "NA" when missing or never seen in training."""
    out = {}
    for column in model.recipe.columns:
        codes, size = _codes(plays[column], model.encoding[column])
        how, what = model.encoding[column]
        missing = codes >= len(what) if how == "categories" else codes > len(what)       # the last code means missing or unseen
        names = np.array(what, dtype=object)[np.minimum(codes, len(what) - 1)] if how == "categories" else codes
        out[column] = pd.Series(np.where(missing, "NA", names), index=plays.index).astype(str)
    return pd.DataFrame(out)


def predict_kind(model, plays):
    """Chance of going for each play, from a KindModel."""
    if model.parts:
        return np.mean([predict_kind(part, plays) for part in model.parts], axis=0)
    n, went = model.fine.look_up(_keys(plays, model.fine.columns, model.encoding))
    broad_n, broad_went = model.broad.look_up(_keys(plays, model.broad.columns, model.encoding))
    fallback = np.where(broad_n > 0, broad_went / np.maximum(broad_n, 1), model.rate)
    m = model.recipe.shrink
    if model.ladder:
        estimate = np.full(len(plays), model.rate)
        for level in reversed(model.ladder):                  # from the broadest bucket up to the full one
            n, went = level.look_up(_keys(plays, level.columns, model.encoding))
            estimate = (went + m * estimate) / np.maximum(n + m, 1e-9)
        return estimate
    own = (went + m * fallback) / np.maximum(n + m, 1e-9) if m else went / np.maximum(n, 1)
    return np.where(n >= model.recipe.min_n, own, fallback)


def train(plays, recipes, outcome=OUTCOME):
    """Fit every play type in recipes ({kind: Recipe}). Returns {kind: KindModel}."""
    return {kind: train_kind(plays[plays["opportunity_type"] == kind], recipe, outcome) for kind, recipe in recipes.items()}


def predict(model, plays):
    """Chance of going for every play (a Series on plays' index)."""
    unknown = set(plays["opportunity_type"]) - set(model)
    if unknown:
        raise ValueError(f"the model was not trained on: {sorted(unknown)}")
    out = pd.Series(np.nan, index=plays.index, name="p_go")
    for kind, rows in plays.groupby("opportunity_type").groups.items():
        out.loc[rows] = predict_kind(model[kind], plays.loc[rows])
    return out


def _table_dict(t):
    return {"columns": list(t.columns), "keys": t.keys.tolist(), "n": t.n.tolist(), "went": t.went.tolist()}


def _kind_dict(m):
    r = m.recipe
    return {"recipe": {"columns": list(r.columns), "cuts": r.cuts, "min_n": r.min_n, "shrink": r.shrink, "drop_order": list(r.drop_order),
                       "fallback": None if r.fallback is None else list(r.fallback), "soft": list(r.soft)},
            "encoding": m.encoding, "fine": _table_dict(m.fine), "broad": _table_dict(m.broad), "rate": m.rate,
            "ladder": [_table_dict(t) for t in m.ladder], "parts": [_kind_dict(p) for p in m.parts]}


def _table_from(t):
    return Table(tuple(t["columns"]), np.array(t["keys"], dtype=np.int64), np.array(t["n"]), np.array(t["went"]))


def _kind_from(d):
    r = d["recipe"]
    cuts = {c: v if isinstance(v, int) else tuple(v) for c, v in r["cuts"].items()}
    recipe = Recipe(tuple(r["columns"]), cuts, r["min_n"], r.get("shrink", 0.0), tuple(r.get("drop_order", ())),
                    None if r.get("fallback") is None else tuple(r["fallback"]), tuple(r.get("soft", ())))
    return KindModel(recipe, {c: tuple(e) for c, e in d["encoding"].items()}, _table_from(d["fine"]), _table_from(d["broad"]), d["rate"],
                     tuple(_table_from(t) for t in d.get("ladder", ())), tuple(_kind_from(p) for p in d.get("parts", ())))


def save(model, path):
    """As JSON, so the file can be read by eye and loading it cannot run anything."""
    with open(path, "w") as f:
        json.dump({kind: _kind_dict(m) for kind, m in model.items()}, f)


def load(path):
    with open(path) as f:
        return {kind: _kind_from(d) for kind, d in json.load(f).items()}
