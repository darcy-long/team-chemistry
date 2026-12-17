"""
Geometry and bucket definitions for the percentage version of Extra Bases Taken.

What goes in a bucket for each play type is in src/bucket_model/recipes.py (STARTS): outs, hit type, zone, throw distance,
exit velocity and hang time, with small buckets pulled toward the same zone and throw distance. The explanation of each is
in RECIPES.md. This file holds what the recipes are built on:

    zones           where the ball was fielded, from Statcast hit coordinates (below); the page's click maps to these
    throw distance  feet from the fielded ball to the base the runner is heading for (already on the chances; the cut points
                    into groups come from the data, per play type, and are saved in the final model file)
    the steps       assign_buckets, add_percentages, bucket_table: used by setup_data.py, and backed by src/bucket_model

Zones
-----
Statcast gives hc_x / hc_y in pixels. src converts them to feet with home plate at (0, 0) and +y toward center field. From
that this file derives, for every play:
    spray_angle   degrees off straightaway center (negative = left field side)
    depth         feet from home plate
    fielder_dist  feet from the ball to the nearest of three standard outfield spots (STANDARD_OUTFIELDERS)
The zone is made from those, so a zone can be found for any spot you click on a field, which is how the pages use it:
    IF                         depth under INFIELD_DEPTH
    LF, LC, CF, RC, RF         the rest, split by spray angle (SPRAY_EDGES)
    "<zone> close" / "far"     outfield zones only: fielder_dist under / over CLOSE_CUT
The spray edges and the infield depth are where Retrosheet's own fielder codes split in the Statcast coordinates (a tree fitted
to them puts the lines at about -24, -9, +9, +25 degrees, rounded here to -27, -9, +9, +27 so the five sectors are equal 18
degree wedges). Plays fielded at 160-200 ft go like outfield plays, so the infield line is 160 ft, where the infield dirt ends.
The standard outfielder spots are assumptions (no fielder tracking in our data): shifts, depth and handedness are ignored.
The original definitions, from before the recipes were tuned, are kept in experiments/legacy/buckets_original.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from bucket_model import model as bucket_model  # noqa: E402
from bucket_model import table as bucket_tables  # noqa: E402
from bucket_model import validate  # noqa: E402
from bucket_model.data import add_derived  # noqa: E402
from bucket_model.recipes import STARTS  # noqa: E402

INF = np.inf
FINAL_MODEL = REPO / "data" / "processed" / "percentage_version" / "final_model.json"

# ZONES --------------------------------------------------------------------------------------------------------
INFIELD_DEPTH = 160                                  # feet from home plate: shallower than this is "IF" (the dirt ends ~155-160 ft)
SPRAY_EDGES = [-INF, -27, -9, 9, 27, INF]           # degrees off center: LF | LC | CF | RC | RF (five 18 degree wedges across the 90 degree field)
SPRAY_ZONES = ["LF", "LC", "CF", "RC", "RF"]
STANDARD_OUTFIELDERS = [(-140, 250), (0, 300), (140, 250)]   # (x, y) feet from home, +y toward center: LF, CF, RF
CLOSE_RADIUS = 60                                    # feet from the nearest outfielder: under = close, a routine ball to a fielder
CLOSE_CUT = {z: CLOSE_RADIUS for z in SPRAY_ZONES}  # the same radius in every sector, so close is a circle around each fielder
# (60 ft is roughly how far an outfielder can run and still arrive set. It scored best of 40-80 ft on held-out seasons.
# Earlier each sector had its own cut (50-70 ft, about its median distance); that gave odd shapes and scored a little worse.)


def zone_of(x, y):
    """Zone for spots in feet from home plate (+y toward center field): IF, or LF/LC/CF/RC/RF with close/far.
    x and y are numpy arrays (or floats). The map and the calculator (HTML) use these same rules."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    depth = np.hypot(x, y)
    angle = np.degrees(np.arctan2(x, y))
    spray = pd.cut(angle, SPRAY_EDGES, labels=SPRAY_ZONES).astype(object)
    spots = np.array(STANDARD_OUTFIELDERS, dtype=float)
    fdist = np.hypot(x[..., None] - spots[:, 0], y[..., None] - spots[:, 1]).min(axis=-1)
    cut = pd.Series(spray).map(CLOSE_CUT).to_numpy(dtype=float)
    zone = np.where(fdist < cut, pd.Series(spray) + " close", pd.Series(spray) + " far")
    zone = np.where(depth < INFIELD_DEPTH, "IF", zone)
    return np.where(np.isnan(depth) | pd.isna(spray), "NA", zone), angle, depth, fdist


def add_coordinates(opps):
    """spray_angle (degrees), depth (feet from home), fielder_dist and zone from the Statcast hit location. All are
    the same for every kind of chance. (src's throw_dist is the base-dependent one and is already on opps.)"""
    from data_processing.build_opportunities import FEET_PER_PIXEL, HOME_X, HOME_Y   # src/ is on sys.path via setup_data.py
    opps = opps.copy()
    x = (pd.to_numeric(opps["sc_hc_x"], errors="coerce") - HOME_X) * FEET_PER_PIXEL
    y = (HOME_Y - pd.to_numeric(opps["sc_hc_y"], errors="coerce")) * FEET_PER_PIXEL
    opps["zone"], opps["spray_angle"], opps["depth"], opps["fielder_dist"] = zone_of(x.to_numpy(), y.to_numpy())
    return opps

def load_throw_edges(path=None):
    """Each play type's throw-distance cut points (feet), from the final model file written by setup_data.py. None if it
    has not been made yet."""
    path = path or FINAL_MODEL
    if not Path(path).exists():
        return None
    return {kind: [-INF] + list(m["encoding"]["throw_dist"][1]) + [INF] for kind, m in json.loads(Path(path).read_text()).items()}


THROW_DIST_EDGES = load_throw_edges()



def prepare(opps):
    """Zone, spray angle, depth and fielder distance from the hit location, and the hit type tidied (bunts grouped)."""
    opps = add_coordinates(opps)
    opps["hittype"] = opps["hittype"].fillna("Unknown").replace({"BG": "Bunt", "BL": "Bunt", "BP": "Bunt"})
    return opps


def assign_buckets(opps):
    """prepare() plus the columns the recipes use: hang time, outs as 2 vs 0-1, the wide zone, safe-advance outcome."""
    return add_derived(prepare(opps))


def add_percentages(opps):
    """pct_go / pct_safe / pct_out for every play: the expected percentages from its play type's recipe, each season
    predicted from the OTHER seasons only (a play never helps set its own percentage)."""
    opps = opps.copy()
    for column, outcome in (("pct_go", "took_extra_base"), ("pct_safe", "safe_extra_base"), ("pct_out", "thrown_out")):
        p = pd.Series(np.nan, index=opps.index)
        for kind, recipe in STARTS.items():
            own = opps[opps["opportunity_type"] == kind]
            p[own.index] = validate.cross_validate(own, recipe, outcome)
        opps[column] = p * 100
    return opps


def soft_tables(opps, models=None):
    """One table per shifted copy of the soft throw edges (see src/bucket_model/table.py)."""
    return bucket_tables.soft_tables(opps, STARTS, models)


def bucket_table(opps, models=None):
    """One row per bucket with its plays and percentages (all seasons). See bucket_model/table.py."""
    return bucket_tables.bucket_table(opps, STARTS, models)


def final_models(opps):
    """The models fitted on every season, for the pages and for scoring new seasons."""
    return bucket_model.train(opps, STARTS)
