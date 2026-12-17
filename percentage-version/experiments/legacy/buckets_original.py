"""
Bucket definitions for the percentage version of Extra Bases Taken.

Everything you will want to tune is in the EDGES / ZONES sections at the top. The rest turns those into bucket
labels and into the percentage chance that a runner goes for the extra base in each bucket (thrown out trying counts as going).

A bucket is one combination of (BUCKET_COLS):
    opportunity_type   which decision it is (1st_on_single, 2nd_on_single, 1st_on_double, 3rd_on_fly,
                       batter_for_2, batter_for_3). Always part of the bucket: "go from 1st on a single" and
                       "stretch a single into a double" are different questions.
    outs_pre           0 / 1 / 2
    hittype            Retrosheet's ground_ball / line_drive / fly_ball / popup (bunts grouped)
    zone               where the ball was fielded: see "Zones" below
    throw_dist_bin     T1 to T5 (N_THROW_BINS of them): shortest to longest throw to the base the runner is heading for
    launch_speed_bin, launch_angle_bin   exit velocity, launch angle. Defined (EDGES) but not in BUCKET_COLS now:
                       with the zones in, they split the plays too thin. Add them back to test.

Zones
-----
Statcast gives hc_x / hc_y in pixels. src converts them to feet with home plate at (0, 0) and +y toward center
field. From that this file derives, for every play:
    spray_angle   degrees off straightaway center (negative = left field side)
    depth         feet from home plate
    fielder_dist  feet from the ball to the nearest of three standard outfield spots (STANDARD_OUTFIELDERS)
The zone is made from those, so a zone can be found for any spot you click on a field, which is how the map and
the calculator use it:
    IF                         depth under INFIELD_DEPTH
    LF, LC, CF, RC, RF         the rest, split by spray angle (SPRAY_EDGES)
    "<zone> close" / "far"     outfield zones only: fielder_dist under / over that zone's cut (CLOSE_CUT)
The spray edges and the infield depth are where Retrosheet's own fielder codes split in the Statcast coordinates
(a tree fitted to them puts the lines at about -24, -9, +9, +25 degrees, rounded here to -27, -9, +9, +27 so the five sectors are equal 18 degree wedges; the tree put the infield line at 200 ft, but plays fielded at 160-200 ft go like outfield plays, so it is set at 160 ft, where the infield dirt ends). The Retrosheet code itself is
not used for the zones: it only agrees with the coordinates about 60% of the time (singles through the infield
are filed under infield codes), and a spot on a map has no code.
The standard outfielder spots are assumptions (no fielder tracking in our data): shifts, depth and handedness are ignored.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------------------
# EDGES: placeholders. Change these. A value falls in the bin (edge[i], edge[i+1]]. Use -inf / inf at the ends.
# ---------------------------------------------------------------------------------------------------------
INF = np.inf
EDGES = {
    # exit velocity, mph
    "launch_speed_bin": [-INF, 70, 85, 95, 105, INF],
    # launch angle, degrees: under 10 ground ball / low liner, 10-25 line drive, 25-40 fly, over 40 popup
    "launch_angle_bin": [-INF, 10, 25, 40, INF],
}

# ZONES --------------------------------------------------------------------------------------------------------
INFIELD_DEPTH = 160                                  # feet from home plate: shallower than this is "IF" (the dirt ends ~155-160 ft)
SPRAY_EDGES = [-INF, -27, -9, 9, 27, INF]           # degrees off center: LF | LC | CF | RC | RF (five 18 degree wedges across the 90 degree field)
SPRAY_ZONES = ["LF", "LC", "CF", "RC", "RF"]
STANDARD_OUTFIELDERS = [(-140, 250), (0, 300), (140, 250)]   # (x, y) feet from home, +y toward center: LF, CF, RF
CLOSE_RADIUS = 60                                    # feet from the nearest outfielder: under = close, a routine ball to a fielder
CLOSE_CUT = {z: CLOSE_RADIUS for z in SPRAY_ZONES}  # the same radius in every sector, so close is a circle around each fielder
# (60 ft is roughly how far an outfielder can run and still arrive set. It scored best of 40-80 ft on held-out seasons.
# Earlier each sector had its own cut (50-70 ft, about its median distance); that gave odd shapes and scored a little worse.)

# Throw distance bins: feet from the fielded ball to the base the runner is going to, N_THROW_BINS bins per kind (T1 is
# the shortest throw). The cut points are set per kind, because the typical distance differs a lot (median ~156 ft for
# batter_for_2, ~325 ft for 1st_on_double), and they are NOT rounded: each is the exact quantile of that kind's own throw
# distances, so every bin holds the same share of that kind's plays (a fifth, for five bins).
# The number of bins was scanned with why_bins.py on held-out seasons: 1 bin is far worse, the score flattens out from about
# 5 to 10 bins (6 is about 0.001 better than 5), and 12 or more is worse because the buckets get too thin. Five for now.
# setup_data.py fits the cut points from the data (fit_throw_edges) and saves them to throw_edges.json, which is read
# back here, so the pages and the data always use the same ones. The values below are only used when that file is missing.
N_THROW_BINS = 5
THROW_EDGES_FILE = Path(__file__).resolve().parent / "throw_edges.json"
THROW_DIST_EDGES = {
    "1st_on_single": [-INF, 147, 188, 218, 246, INF],
    "2nd_on_single": [-INF, 197, 235, 255, 278, INF],
    "1st_on_double": [-INF, 266, 310, 340, 373, INF],
    "3rd_on_fly":    [-INF, 259, 290, 317, 349, INF],
    "batter_for_2":  [-INF, 110, 143, 169, 205, INF],
    "batter_for_3":  [-INF, 207, 259, 301, 339, INF],
}


def fit_throw_edges(opps, n_bins=N_THROW_BINS):
    """Each kind's own throw distances cut into n_bins equal-sized groups: the (1/n, 2/n, ...) quantiles, not rounded."""
    edges = {}
    for kind, g in opps.groupby("opportunity_type"):
        q = np.quantile(g["throw_dist"].dropna(), np.arange(1, n_bins) / n_bins)
        edges[kind] = [-INF] + [float(v) for v in q] + [INF]
    return edges


def save_throw_edges(edges, path=None):
    inner = {kind: e[1:-1] for kind, e in edges.items()}
    (path or THROW_EDGES_FILE).write_text(json.dumps(inner, indent=1))


def load_throw_edges(path=None):
    path = path or THROW_EDGES_FILE
    if not path.exists():
        return None
    return {kind: [-INF] + list(inner) + [INF] for kind, inner in json.loads(path.read_text()).items()}


if load_throw_edges() is not None:
    THROW_DIST_EDGES = load_throw_edges()

# The columns that make up a bucket. Edit this list to try other combinations.
BUCKET_COLS = [
    "opportunity_type",
    "outs_pre",
    "hittype",
    "zone",
    "throw_dist_bin",
]

# Plain buckets: a bucket's percentage is just what happened to the plays in it, however few. MIN_N = 1 means the
# coarser FALLBACK_COLS bucket is only used when a bucket has no plays at all (nothing to count). Set MIN_N higher
# (it was 30) to make small buckets borrow from the coarser bucket instead.
FALLBACK_COLS = ["opportunity_type", "outs_pre", "hittype"]
MIN_N = 1


# ---------------------------------------------------------------------------------------------------------
# Assigning buckets
# ---------------------------------------------------------------------------------------------------------
def _bin(values, edges):
    """Readable labels like '85 to 95'. Missing values get 'NA' (no Statcast data for that field)."""
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(lo):
            labels.append(f"<{hi:g}")
        elif np.isinf(hi):
            labels.append(f">{lo:g}")
        else:
            labels.append(f"{lo:g} to {hi:g}")
    return pd.cut(values, edges, labels=labels).astype(object).fillna("NA")


def throw_dist_bins(opps):
    """T1 to T5 from THROW_DIST_EDGES, using each play's own kind's edges. NA when there is no throw distance."""
    out = pd.Series("NA", index=opps.index, dtype=object)
    for kind, edges in THROW_DIST_EDGES.items():
        rows = opps["opportunity_type"] == kind
        labels = [f"T{i + 1}" for i in range(len(edges) - 1)]
        out[rows] = pd.cut(opps.loc[rows, "throw_dist"], edges, labels=labels).astype(object).fillna("NA")
    return out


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


def assign_buckets(opps):
    """Add zone, the *_bin columns and the bucket label. opps comes from extra_bases.extra_bases_statcast.build_opportunities."""
    opps = add_coordinates(opps)
    opps["launch_speed_bin"] = _bin(opps["sc_launch_speed"], EDGES["launch_speed_bin"])
    opps["launch_angle_bin"] = _bin(opps["sc_launch_angle"], EDGES["launch_angle_bin"])
    opps["throw_dist_bin"] = throw_dist_bins(opps)
    opps["hittype"] = opps["hittype"].fillna("Unknown").replace({"BG": "Bunt", "BL": "Bunt", "BP": "Bunt"})
    opps["bucket"] = opps[BUCKET_COLS].astype(str).agg(" | ".join, axis=1)
    return opps


# ---------------------------------------------------------------------------------------------------------
# Percentages
# ---------------------------------------------------------------------------------------------------------
def _rates(df, cols):
    """Per bucket: n, and the percentage that went for the extra base (thrown out trying counts; goes = safe + thrown out), were safe,
    and were thrown out."""
    g = df.assign(
        went=df["took_extra_base"].astype(float),
        out=df["thrown_out"].astype(float),
        safe=(df["took_extra_base"] - df["thrown_out"]).astype(float),
    ).groupby(cols, dropna=False)
    t = g.agg(n=("went", "size"), pct_go=("went", "mean"), pct_safe=("safe", "mean"), pct_out=("out", "mean"))
    t[["pct_go", "pct_safe", "pct_out"]] *= 100
    t["pct_safe_given_go"] = np.where(t["pct_go"] > 0, t["pct_safe"] / t["pct_go"] * 100, np.nan)
    return t.reset_index()


def bucket_table(opps, cols=None):
    """One row per bucket with its percentages. This is the lookup table."""
    return _rates(opps, cols or BUCKET_COLS).sort_values("n", ascending=False)


def add_percentages(opps, train=None, cols=None, fallback_cols=None, min_n=MIN_N):
    """pct_go / pct_safe / pct_out for every play: the rates of its bucket in `train` (all of opps by default),
    or, when its own has under min_n plays (none, by default), of the coarser FALLBACK_COLS bucket. Pass train=opps of the OTHER seasons
    to score a season out of sample (a play should not help set its own percentage)."""
    cols, fallback_cols = cols or BUCKET_COLS, fallback_cols or FALLBACK_COLS
    train = opps if train is None else train
    fine = _rates(train, cols)
    coarse = _rates(train, fallback_cols)
    fine = fine[fine["n"] >= min_n]
    keep = ["pct_go", "pct_safe", "pct_out"]
    a = opps[cols].merge(fine[cols + keep], on=cols, how="left")[keep].to_numpy()
    b = opps[fallback_cols].merge(coarse[fallback_cols + keep], on=fallback_cols, how="left")[keep].to_numpy()
    out = opps.copy()
    out[keep] = np.where(np.isnan(a), b, a)
    out["bucket_n_ok"] = ~np.isnan(a[:, 0])
    return out
