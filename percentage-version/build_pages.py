"""
Make site/data.js, the one file of numbers that the three pages in site/ read. Run it after setup_data.py:

    .venv/bin/python percentage-version/build_pages.py

It reads (nothing is typed in here except the plain-English titles):
    data/processed/percentage_version/bucket_table.csv        every bucket's plays, went, safe and out
    data/processed/percentage_version/final_model.json        each play type's recipe and the cut points fitted from the data
    data/processed/percentage_version/opportunities_bucketed.csv   the plays, for the field map's observed rates
    buckets.py                                                 the zone lines and standard outfielders

The pages (calculator, field, simulator) are plain files that load data.js, zones.js and model.js, so changing a
recipe (src/bucket_model/recipes.py) or buckets.py and re-running setup_data.py changes all three. To share them, send the
site/ folder. The percentage a page shows is the same as src/bucket_model's, checked by test_model_js.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
import buckets  # noqa: E402
from data_processing.build_opportunities import CONTACT_HEIGHT, GRAVITY  # noqa: E402

PROCESSED = REPO / "data" / "processed" / "percentage_version"
TABLE = PROCESSED / "bucket_table.csv"
SOFT_TABLE = PROCESSED / "soft_bucket_tables.csv"
CHANCES = PROCESSED / "opportunities_bucketed.csv"
SITE = HERE / "site"

BASE_FEET = 90 / np.sqrt(2)
# Where the runner is heading, in feet with home at (0, 0) and +y toward center field (same as src's TARGET_BASE_XY)
TARGET = {
    "1st_on_single": (-BASE_FEET, BASE_FEET, "third base"),
    "2nd_on_single": (0.0, 0.0, "home"),
    "1st_on_double": (0.0, 0.0, "home"),
    "3rd_on_fly": (0.0, 0.0, "home"),
    "batter_for_2": (0.0, 2 * BASE_FEET, "second base"),
    "batter_for_3": (-BASE_FEET, BASE_FEET, "third base"),
}
SHORT = {
    "1st_on_single": "1st to 3rd (Single)",
    "1st_on_double": "1st to Home (Double)",
    "2nd_on_single": "2nd to Home (Single)",
    "3rd_on_fly": "Tag-Up from 3rd",
    "batter_for_2": "Stretching a Single",
    "batter_for_3": "Stretching a Double",
}
TITLES = {
    "1st_on_single": "1st to 3rd (Single)",
    "1st_on_double": "1st to Home (Double)",
    "2nd_on_single": "2nd to Home (Single)",
    "3rd_on_fly": "Tag-Up from 3rd",
    "batter_for_2": "Stretching a Single",
    "batter_for_3": "Stretching a Double",
}
ZONE_ORDER = ["IF"] + [f"{z} {w}" for z in buckets.SPRAY_ZONES for w in ("close", "far")]
HITS = ("G", "L", "F", "P", "Bunt")


def final_model():
    if not buckets.FINAL_MODEL.exists():
        sys.exit(f"Missing {buckets.FINAL_MODEL}\nRun first: .venv/bin/python percentage-version/setup_data.py")
    return json.loads(buckets.FINAL_MODEL.read_text())


def params(model):
    """Everything the pages need to find a zone and a throw bin from a spot on the field (see zones.js)."""
    kinds = {k: {"tx": TARGET[k][0], "ty": TARGET[k][1], "base": TARGET[k][2], "short": SHORT[k], "title": TITLES[k],
                 "throw": [float(e) for e in model[k]["encoding"]["throw_dist"][1]]} for k in TARGET}
    return {"infieldDepth": buckets.INFIELD_DEPTH, "sprayUppers": [float(e) for e in buckets.SPRAY_EDGES[1:-1]],
            "sprayZones": buckets.SPRAY_ZONES, "spots": [list(map(float, p)) for p in buckets.STANDARD_OUTFIELDERS],
            "closeCut": buckets.CLOSE_CUT, "kinds": kinds, "zoneOrder": ZONE_ORDER}


def model_data(model):
    """Each play type's recipe, cut points and bucket counts, for model.js (the same estimate as src/bucket_model)."""
    table = pd.read_csv(TABLE, keep_default_na=False, na_values=[""], dtype=str)
    for column in ("n", "went", "safe", "out"):
        table[column] = table[column].astype(int)
    soft = pd.read_csv(SOFT_TABLE, keep_default_na=False, na_values=[""], dtype=str) if SOFT_TABLE.exists() else None
    if soft is not None:
        for column in ("shift", "n", "went", "safe", "out"):
            soft[column] = soft[column].astype(float if column == "shift" else int)
    counts = ["n", "went", "safe", "out"]
    key = lambda frame, cols: frame[cols].astype(str).agg("|".join, axis=1) if cols else pd.Series("", index=frame.index)
    kinds = {}
    for kind, m in model.items():
        recipe, own = m["recipe"], table[table["opportunity_type"] == kind]
        if recipe["fallback"] is None:
            sys.exit(f"{kind}: the pages need a recipe with a fixed fallback bucket (recipe.fallback)")
        cut_of = lambda enc: {c: [float(v) for v in enc[c][1]] for c in recipe["columns"] if enc[c][0] == "cuts"}
        fine = own.groupby(key(own, recipe["columns"]))[counts].sum()
        fb = own.groupby(key(own, recipe["fallback"]))[counts].sum()
        parts = []
        for shift, part in zip(recipe.get("soft", []), m.get("parts", [])):       # one bucket table per shift of the throw edges
            if soft is None:
                sys.exit(f"{kind}: soft edges need {SOFT_TABLE.name}. Run setup_data.py first.")
            rows = soft[(soft["opportunity_type"] == kind) & (soft["shift"] == float(shift))]
            pf, pb = rows.groupby(key(rows, recipe["columns"]))[counts].sum(), rows.groupby(key(rows, recipe["fallback"]))[counts].sum()
            parts.append({"shift": float(shift), "cuts": cut_of(part["encoding"]),
                          "fine": {k: [int(v) for v in row] for k, row in pf.iterrows()},
                          "fb": {k: [int(v) for v in row] for k, row in pb.iterrows()}})
        kinds[kind] = {"columns": recipe["columns"], "fallback": recipe["fallback"], "shrink": recipe["shrink"], "cuts": cut_of(m["encoding"]),
                       "rate": [int(v) for v in own[counts].sum()],
                       "fine": {k: [int(v) for v in row] for k, row in fine.iterrows()},
                       "fb": {k: [int(v) for v in row] for k, row in fb.iterrows()}, "parts": parts}
    return {"gravity": GRAVITY, "contactHeight": CONTACT_HEIGHT, "kinds": kinds}


def _cut_labels(cuts, unit, names=None):
    """Readable labels for searchsorted bins, e.g. ['Short (≤2.0s)', 'Medium (2.0–2.7s)', 'Long (>2.7s)']."""
    fmt = (lambda v: f"{v:.1f}{unit}") if unit == "s" else (lambda v: f"{v:g} {unit}")
    ranges = [f"≤{fmt(cuts[0])}"] + [f"{cuts[i]:.1f}–{fmt(cuts[i + 1])}" if unit == "s" else f"{cuts[i]:g}–{fmt(cuts[i + 1])}"
                                     for i in range(len(cuts) - 1)] + [f">{fmt(cuts[-1])}"]
    if names and len(names) == len(ranges):
        return [f"{name} ({rng})" for name, rng in zip(names, ranges)]
    return ranges


def field_data(model, d):
    """Per kind: compact leaf rows [outs, hit_idx, ev_bin, hang_bin, zone_idx, throw_bin, n, went, safe, out]
    plus EV / hang-time labels from the model's cuts. field.html sums matching rows on the fly so every combination
    of outs, hit type, exit velocity and hang time works without blowing up data.js."""
    hit_map = {h: i for i, h in enumerate(HITS)}
    zone_map = {z: i for i, z in enumerate(ZONE_ORDER)}
    out_data = {}
    for kind in TARGET:
        k = d[(d["opportunity_type"] == kind) & (d["zone"] != "NA") & d["throw_dist"].notna()].copy()
        enc, cols = model[kind]["encoding"], model[kind]["recipe"]["columns"]
        throw_cuts = np.array(enc["throw_dist"][1], dtype=float)
        ev_cuts = [float(v) for v in enc["sc_launch_speed"][1]] if "sc_launch_speed" in enc else [95.0]
        hang_col = "hang_time_air" if "hang_time_air" in enc else "hang_time"
        hang_cuts = [float(v) for v in enc[hang_col][1]]

        ev_vals = pd.to_numeric(k["sc_launch_speed"], errors="coerce").to_numpy(dtype=float)
        hang_vals = pd.to_numeric(k[hang_col], errors="coerce").to_numpy(dtype=float)
        k["outs_i"] = k["outs_pre"].astype(int)
        k["hit_i"] = k["hittype"].map(hit_map).fillna(-1).astype(int)
        k["ev_i"] = np.where(np.isnan(ev_vals), -1, np.searchsorted(ev_cuts, ev_vals, side="left"))
        k["hang_i"] = np.where(np.isnan(hang_vals), -1, np.searchsorted(hang_cuts, hang_vals, side="left"))
        k["zone_i"] = k["zone"].map(zone_map).astype(int)
        k["throw_i"] = np.searchsorted(throw_cuts, k["throw_dist"].to_numpy(dtype=float), side="left")
        k["went_i"] = k["took_extra_base"].astype(int)
        k["safe_i"] = k["safe_extra_base"].astype(int)
        k["out_i"] = k["thrown_out"].astype(int)

        grp = k.groupby(["outs_i", "hit_i", "ev_i", "hang_i", "zone_i", "throw_i"], as_index=False).agg(
            n=("went_i", "size"), went=("went_i", "sum"), safe=("safe_i", "sum"), out=("out_i", "sum")
        )
        hang_names = ["Short", "Long"] if len(hang_cuts) == 1 else (["Short", "Medium", "Long"] if len(hang_cuts) == 2 else None)
        out_data[kind] = {
            "evLabels": _cut_labels(ev_cuts, "mph"),
            "evInModel": "sc_launch_speed" in cols,
            "hangLabels": _cut_labels(hang_cuts, "s", hang_names),
            "hangAirOnly": hang_col == "hang_time_air",
            "rows": grp[["outs_i", "hit_i", "ev_i", "hang_i", "zone_i", "throw_i", "n", "went", "safe", "out"]].values.tolist(),
        }
    return out_data


def page_data():
    from bucket_model.data import add_derived
    model = final_model()
    d = add_derived(pd.read_csv(CHANCES))
    return {"params": params(model), "model": model_data(model), "field": field_data(model, d)}


def main():
    SITE.mkdir(exist_ok=True)
    text = ("// Written by percentage-version/build_pages.py from bucket_table.csv, final_model.json and buckets.py. Do not edit: re-run it.\n"
            f"const PAGE_DATA = {json.dumps(page_data(), separators=(',', ':'))};\n")
    (SITE / "data.js").write_text(text)
    print(f"Wrote {SITE / 'data.js'} ({len(text) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
