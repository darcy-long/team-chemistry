"""
The bucket table: one row per bucket that has plays, for every play type, with its plays and how many went, were safe and
were thrown out. It is what the HTML pages read (percentage-version/build_pages.py), together with the recipes.

Columns hold each variable's bucket: a category (a hit type, a zone) or the number of the group (0 = the lowest, as cut
from the training plays), "NA" if missing, and blank for a variable that play type's recipe does not use.
"""

import pandas as pd

from bucket_model.model import labels, train_kind
from bucket_model.recipes import STARTS

COLUMNS = ["outs_group", "outs_pre", "hittype", "zone", "zone_wide", "throw_dist", "sc_launch_speed", "sc_launch_angle",
           "hang_time_air", "hang_time"]
COUNTS = ["n", "went", "safe", "out"]


def bucket_table(plays, recipes=STARTS, models=None):
    """models = {kind: KindModel} to use for the cut points; by default each is fitted on all of plays."""
    frames = []
    for kind, recipe in recipes.items():
        own = plays[plays["opportunity_type"] == kind]
        model = models[kind] if models else train_kind(own, recipe)
        grouped = labels(model, own).assign(went=own["took_extra_base"], safe=own["safe_extra_base"], out=own["thrown_out"])
        t = grouped.groupby(list(recipe.columns)).agg(n=("went", "size"), went=("went", "sum"), safe=("safe", "sum"),
                                                      out=("out", "sum")).reset_index()
        frames.append(t.assign(opportunity_type=kind))
    table = pd.concat(frames, ignore_index=True)
    for column in COLUMNS:
        table[column] = table[column].fillna("") if column in table else ""
    for name, count in (("pct_go", "went"), ("pct_safe", "safe"), ("pct_out", "out")):
        table[name] = table[count] / table["n"] * 100
    return table[["opportunity_type", *COLUMNS, *COUNTS, "pct_go", "pct_safe", "pct_out"]].sort_values(
        ["opportunity_type", "n"], ascending=[True, False])


def soft_tables(plays, recipes=STARTS, models=None):
    """The same table for each shifted copy of a soft recipe: one row per bucket per shift (column "shift", in feet), so the pages can
    average the shifted buckets the way the model does. Empty if no recipe has soft edges."""
    frames = []
    for kind, recipe in recipes.items():
        own = plays[plays["opportunity_type"] == kind]
        model = models[kind] if models else train_kind(own, recipe)
        for shift, part in zip(recipe.soft, model.parts):
            grouped = labels(part, own).assign(went=own["took_extra_base"], safe=own["safe_extra_base"], out=own["thrown_out"])
            t = grouped.groupby(list(recipe.columns)).agg(n=("went", "size"), went=("went", "sum"), safe=("safe", "sum"),
                                                          out=("out", "sum")).reset_index()
            frames.append(t.assign(opportunity_type=kind, shift=float(shift)))
    if not frames:
        return pd.DataFrame(columns=["opportunity_type", "shift", *COLUMNS, *COUNTS])
    table = pd.concat(frames, ignore_index=True)
    for column in COLUMNS:
        table[column] = table[column].fillna("") if column in table else ""
    return table[["opportunity_type", "shift", *COLUMNS, *COUNTS]]
