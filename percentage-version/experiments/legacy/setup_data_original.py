"""
Build the data for the percentage version of Extra Bases Taken.

Reuses the src pipeline for everything up to the bucketing: the chances (src/data_processing/opportunities.py,
the same six kinds and the same dropped plays), the Statcast join, throw distance, hang time. Then buckets.py
puts each chance in a bucket and gives it a percentage chance of taking the extra base.

Needs the joined Retrosheet + Statcast files: see percentage-version/DATA.md for how to get them.

Run from the repo root:
    .venv/bin/python percentage-version/setup_data.py

Writes to data/processed/percentage_version/:
    opportunities_bucketed.csv   every chance with its bucket and the out-of-sample percentages
    bucket_table.csv             the lookup table: one row per bucket, n and percentages (in-sample, all seasons)
    (and percentage-version/throw_edges.json: the fitted throw-distance cut points the pages read)
    (and percentage-version/site/data.js, by build_pages.py: the numbers the four HTML pages read)
    bucket_sizes.txt             how the plays spread over the buckets, to help choose edges
    distributions.txt            quantiles of each measure, per kind: where edges could go
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from data_processing.build_opportunities import build_opportunities

import buckets_original as buckets
from data_processing.paths import PLAYS_STATCAST_DIR
from data_processing.pull_retrosheet import SEASONS

OUT_DIR = REPO / "data" / "processed" / "percentage_version" / "legacy"

QUANTILES = [0, .05, .1, .25, .5, .75, .9, .95, 1]
MEASURES = ["sc_launch_speed", "sc_launch_angle", "spray_angle", "depth", "fielder_dist", "throw_dist"]


def out_of_sample_percentages(opps):
    """Each season's percentages come from the other seasons only."""
    parts = []
    for season in sorted(opps["season"].unique()):
        test = opps[opps["season"] == season]
        parts.append(buckets.add_percentages(test, train=opps[opps["season"] != season]))
    return pd.concat(parts).loc[opps.index]


def size_report(opps):
    t = buckets.bucket_table(opps)
    lines = [f"{len(opps):,} chances in {len(t):,} buckets (BUCKET_COLS = {buckets.BUCKET_COLS})", ""]
    for thr in (1, 10, 30, 100, 500):
        small = t[t["n"] < thr]
        lines.append(f"buckets under {thr:>3} plays: {len(small):>5,}  ({small['n'].sum() / len(opps):6.1%} of plays)")
    lines += ["", "Plays per column value (to check the edges):"]
    for col in ["opportunity_type", "outs_pre", "hittype", "zone", "throw_dist_bin", "launch_speed_bin", "launch_angle_bin"]:
        lines += ["", col, opps[col].value_counts(dropna=False).sort_index().to_string()]
    return "\n".join(lines)


def distributions(opps):
    lines = []
    for kind, g in opps.groupby("opportunity_type"):
        lines += [f"\n== {kind}  (n={len(g):,}, {g['took_extra_base'].mean():.1%} went)"]
        lines.append(g[MEASURES].quantile(QUANTILES).round(1).to_string())
    return "\n".join(lines)


def check_inputs():
    """Stop with a pointer to DATA.md if the joined play files are not there."""
    missing = [f"{y}.parquet" for y in SEASONS if not (PLAYS_STATCAST_DIR / f"{y}.parquet").exists()]
    if missing:
        sys.exit(f"Missing in {PLAYS_STATCAST_DIR}: {', '.join(missing)}\n"
                 f"See percentage-version/DATA.md for how to download and build them.")


def main():
    check_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opps = build_opportunities()
    # the throw-distance cut points come from this data (each kind cut into equal-sized bins), then are saved for the pages
    buckets.THROW_DIST_EDGES = buckets.fit_throw_edges(opps)
    buckets.save_throw_edges(buckets.THROW_DIST_EDGES)
    opps = buckets.assign_buckets(opps)
    opps = out_of_sample_percentages(opps)

    keep = ["season", "gid", "opportunity_type", "runner_id", "team", "inning", "outs_pre", "event",
            "sc_launch_speed", "sc_launch_angle", "spray_angle", "depth", "fielder_dist", "zone", "throw_dist", "hittype",
            "took_extra_base", "thrown_out", "bucket", "bucket_n_ok", "pct_go", "pct_safe", "pct_out"]
    opps[keep].to_csv(OUT_DIR / "opportunities_bucketed.csv", index=False)
    buckets.bucket_table(opps).to_csv(OUT_DIR / "bucket_table.csv", index=False)
    (OUT_DIR / "bucket_sizes.txt").write_text(size_report(opps))
    (OUT_DIR / "distributions.txt").write_text(distributions(opps))

    print(size_report(opps).split("\n\nPlays per column")[0])
    ok = opps["bucket_n_ok"].mean()
    print(f"\n{ok:.1%} of plays use their own bucket's percentage; the rest are in buckets with no plays in the other seasons, so they use {buckets.FALLBACK_COLS}")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
