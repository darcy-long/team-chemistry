"""
Try different cut points for the zones and throw bins, and score each choice on held-out seasons.

Score: each season's bucket percentages come from the other seasons only (like buckets.add_percentages with the
other seasons as train). A bucket with no plays in the other seasons (MIN_N = 1) falls back to kind + outs + hit type.
The number reported is the log loss of the percentage chance of taking the extra base (lower is better), clipped to
1%-99% like the earlier comparison. Also reported: buckets, median plays per bucket, and how many of the 10 seasons
a choice beats the current cut points in.

What is scanned is in the SCANS section. Each scan changes one thing and leaves the rest as the current cut points
(buckets.py), so you can see which cut points matter. Run from the repo root (after setup_data.py):
    .venv/bin/python percentage-version/tune_cutpoints.py
Nothing here changes buckets.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import buckets_original as buckets  # noqa: E402

SRC = REPO / "data" / "processed" / "percentage_version" / "legacy" / "opportunities_bucketed.csv"
MIN_N = buckets.MIN_N

d = pd.read_csv(SRC)
KINDS = sorted(d["opportunity_type"].unique())
kind = d["opportunity_type"].map({k: i for i, k in enumerate(KINDS)}).to_numpy()
outs = d["outs_pre"].to_numpy().astype(int)
hit = d["hittype"].astype("category").cat.codes.to_numpy()
season = d["season"].astype("category").cat.codes.to_numpy()
S = season.max() + 1
y = d["took_extra_base"].to_numpy().astype(float)
ang = d["spray_angle"].to_numpy()
depth = d["depth"].to_numpy()
X, Y = depth * np.sin(np.radians(ang)), depth * np.cos(np.radians(ang))
tdist = d["throw_dist"].to_numpy()
N = len(d)

DEFAULT = dict(
    infield=buckets.INFIELD_DEPTH,
    spray=[float(e) for e in buckets.SPRAY_EDGES[1:-1]],
    spots=[tuple(s) for s in buckets.STANDARD_OUTFIELDERS],
    cut=dict(buckets.CLOSE_CUT),          # per sector: LF LC CF RC RF (all the same now)
    cut_scale=1.0,
    levels=2,                              # 2 = close/far, 3 = close/mid/far (mid band is cut..2*cut)
    infield_split=None,                    # None, or two spray edges splitting the infield into 3
    throw_bins=len(buckets.THROW_DIST_EDGES["1st_on_single"]) - 1,
    hit=True,                              # keep hit type in the bucket
    min_n=MIN_N,                           # a bucket with fewer plays than this in the other seasons falls back (1: only an empty bucket)
)


def zone_ids(p):
    e = np.array(p["spray"], dtype=float)
    sector = np.searchsorted(e, ang, side="left")              # 0..4 = LF LC CF RC RF, bins are (lo, hi]
    spots = np.array(p["spots"], dtype=float)
    fd = np.hypot(X[:, None] - spots[:, 0], Y[:, None] - spots[:, 1]).min(axis=1)
    cut = np.array([p["cut"][z] for z in buckets.SPRAY_ZONES], dtype=float)[sector] * p["cut_scale"]
    if p["levels"] == 2:
        level = (fd >= cut).astype(int)
    else:
        level = (fd >= cut).astype(int) + (fd >= 2 * cut).astype(int)
    zone = sector * p["levels"] + level
    base = 5 * p["levels"]
    if p["infield_split"] is None:
        inf = np.zeros(N, dtype=int)
    else:
        inf = np.searchsorted(np.array(p["infield_split"], dtype=float), ang, side="left")
    return np.where(depth < p["infield"], base + inf, zone)


def throw_bins(n):
    tb = np.zeros(N, dtype=int)
    for k in range(len(KINDS)):
        rows = kind == k
        edges = np.quantile(tdist[rows], np.arange(1, n) / n)
        tb[rows] = np.searchsorted(edges, tdist[rows], side="left")
    return tb


def oos_rate(code, extra_min=MIN_N):
    """Leave-one-season-out rate and count for each play's bucket (counts are the other seasons')."""
    n_all = np.bincount(code, minlength=code.max() + 1).astype(float)
    w_all = np.bincount(code, weights=y, minlength=code.max() + 1)
    ns = np.bincount(code * S + season, minlength=(code.max() + 1) * S).astype(float)
    ws = np.bincount(code * S + season, weights=y, minlength=(code.max() + 1) * S)
    n_oos = n_all[code] - ns[code * S + season]
    w_oos = w_all[code] - ws[code * S + season]
    return np.divide(w_oos, n_oos, out=np.full(N, np.nan), where=n_oos > 0), n_oos


def evaluate(**changes):
    p = {**DEFAULT, **changes}
    zone, tb = zone_ids(p), throw_bins(p["throw_bins"])
    hh = hit if p["hit"] else np.zeros(N, dtype=int)
    coarse = pd.factorize((kind * 3 + outs) * 10 + hh)[0]
    fine = pd.factorize(coarse.astype(np.int64) * 1000 + zone * 10 + tb)[0]
    pf, nf = oos_rate(fine)
    pc, _ = oos_rate(coarse)
    pk, _ = oos_rate(pd.factorize(kind)[0])                      # last resort: the kind's own rate in the other seasons
    prob = np.where(nf >= p["min_n"], pf, np.where(np.isnan(pc), pk, pc))
    prob = np.clip(prob, 0.01, 0.99)
    loss = -(y * np.log(prob) + (1 - y) * np.log(1 - prob))
    per_season = np.bincount(season, weights=loss, minlength=S) / np.bincount(season, minlength=S)
    sizes = np.bincount(fine)
    return dict(loss=loss.mean(), per=per_season, buckets=len(sizes), median_n=int(np.median(sizes)))


BASE = evaluate()


def show(title, rows):
    print(f"\n{title}")
    print(f"  {'':28} {'log loss':>9} {'vs now':>8} {'seasons better':>15} {'buckets':>8} {'median n':>9}")
    for label, r in rows:
        better = int((r["per"] < BASE["per"] - 1e-9).sum())
        print(f"  {label:28} {r['loss']:9.4f} {r['loss'] - BASE['loss']:+8.4f} {better:>11}/{S} {r['buckets']:8,} {r['median_n']:9}")


def scan(title, label_fn, values, key, wrap=lambda v: v):
    show(title, [(label_fn(v), evaluate(**{key: wrap(v)})) for v in values])


def half(r):
    """Mean log loss over the first five seasons (2015-2019) and the last five (2021-2025)."""
    return r["per"][:5].mean(), r["per"][5:].mean()


def descend(start, grid, cycles=2):
    """Coordinate descent on the FIRST half's loss only: try each value of each setting, keep any that helps."""
    cur, best = dict(start), evaluate(**start)
    for _ in range(cycles):
        for name, (values, build) in grid.items():
            for v in values:
                trial = {**cur, **build(v, cur)}
                r = evaluate(**trial)
                if half(r)[0] < half(best)[0] - 1e-5:
                    cur, best = trial, r
    return cur, best


GRID = {
    "infield": ([120, 140, 160, 180, 200, 220], lambda v, c: {"infield": v}),
    "outer": ([18, 21, 24, 27, 30], lambda v, c: {"spray": [-v, c["spray"][1], c["spray"][2], v]}),
    "inner": ([4, 6, 8, 9, 10, 12], lambda v, c: {"spray": [c["spray"][0], -v, v, c["spray"][3]]}),
    "cut_scale": ([0.8, 0.9, 1.0, 1.1, 1.25], lambda v, c: {"cut_scale": v}),
    "throw_bins": ([3, 4, 5, 6, 7, 8, 10, 12], lambda v, c: {"throw_bins": v}),
    "infield_split": ([None, [-10, 10], [-15, 15], [-20, 20]], lambda v, c: {"infield_split": v}),
    "min_n": ([10, 20, 30, 50, 100], lambda v, c: {"min_n": v}),
}


def tune():
    start = DEFAULT
    cur, best = descend(start, GRID)
    b0, b1 = half(BASE), half(best)
    print("\n== Tuned on 2015-2019 only, then checked on 2021-2025 ==")
    for k in ("infield", "spray", "cut_scale", "throw_bins", "infield_split", "min_n"):
        print(f"  {k:14} {start[k]!s:28} -> {cur[k]}")
    print(f"  {'':14} {'2015-19 (tuned on)':>20} {'2021-25 (not used)':>20} {'buckets':>8} {'median n':>9}")
    print(f"  {'current':14} {b0[0]:20.4f} {b0[1]:20.4f} {BASE['buckets']:8,} {BASE['median_n']:9}")
    print(f"  {'tuned':14} {b1[0]:20.4f} {b1[1]:20.4f} {best['buckets']:8,} {best['median_n']:9}")
    print(f"  {'change':14} {b1[0] - b0[0]:+20.4f} {b1[1] - b0[1]:+20.4f}")
    better = int((best["per"] < BASE["per"] - 1e-9).sum())
    print(f"  tuned beats current in {better}/{S} seasons (per-season: {np.round(best['per'] - BASE['per'], 4).tolist()})")
    return cur


if __name__ == "__main__":
    print(f"{N:,} chances, {S} seasons. Current cut points: log loss {BASE['loss']:.4f}, {BASE['buckets']:,} buckets, median {BASE['median_n']} plays.")

    scan("Infield depth (feet from home plate)", lambda v: f"infield under {v} ft", [120, 140, 160, 180, 200, 220, 240, 260], "infield")
    scan("Spray edges, outer (LF|LC and RC|RF), inner stays +-9", lambda v: f"outer +-{v} deg", [15, 18, 21, 24, 27, 30, 35], "spray",
         lambda v: [-v, -9, 9, v])
    scan("Spray edges, inner (LC|CF and CF|RC), outer stays as now", lambda v: f"inner +-{v} deg", [3, 6, 9, 12, 15, 18], "spray",
         lambda v: [DEFAULT["spray"][0], -v, v, DEFAULT["spray"][3]])
    scan("Close/far cut, all zones scaled together", lambda v: f"x{v} ({round(buckets.CLOSE_RADIUS * v)} ft)", [0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0], "cut_scale")
    scan("Close/far split on or off", lambda v: f"{v} level(s)", [1, 2, 3], "levels")
    scan("Throw-distance bins per kind", lambda v: f"{v} bins", [1, 2, 3, 4, 5, 6], "throw_bins")
    scan("Standard outfielder depth (feet from home)", lambda v: f"LF/RF {v - 50}, CF {v}", [250, 275, 300, 325, 350], "spots",
         lambda v: [(-140, v - 50), (0, v), (140, v - 50)])
    scan("Standard outfielder width (LF/RF x)", lambda v: f"LF/RF x = +-{v}", [90, 115, 140, 165, 190], "spots",
         lambda v: [(-v, 250), (0, 300), (v, 250)])
    scan("Split the infield by spray angle", lambda v: "none" if v is None else f"3 parts at {v}", [None, [-15, 15], [-20, 20], [-10, 10]], "infield_split")
    scan("Hit type in the bucket", lambda v: "yes" if v else "no", [True, False], "hit")
    scan("Throw bins, more of them", lambda v: f"{v} bins", [6, 8, 10, 12, 16], "throw_bins")
    scan("Minimum plays before falling back", lambda v: f"min {v}", [10, 20, 30, 50, 100, 200], "min_n")
    tune()
