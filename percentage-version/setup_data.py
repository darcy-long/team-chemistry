"""
Build the data for the percentage version of Extra Base Attempts Above Expected.

Reuses the src pipeline for everything up to the buckets: the chances (src/data_processing/opportunities.py, the
same six kinds and the same dropped plays, plus blowouts: more than MAX_MARGIN runs apart), the Statcast join, throw distance. Then buckets.py adds the zones and the
columns the recipes use, and src/bucket_model puts every chance in its bucket and gives it an expected percentage.

Needs the joined Retrosheet + Statcast files: see percentage-version/DATA.md for how to get them.

Run from the repo root:
    .venv/bin/python percentage-version/setup_data.py                    # standard: blowouts (7+ runs apart) left out
    .venv/bin/python percentage-version/setup_data.py --include-blowouts # also builds every chance, blowouts too (see below)

Writes to data/processed/percentage_version/:
    opportunities_bucketed.csv   every chance with its zone and the out-of-sample expected percentages (pct_go, pct_safe, pct_out)
    bucket_table.csv             the lookup table: one row per bucket, with plays, went, safe, out (all seasons)
    soft_bucket_tables.csv       the same for each shifted copy of the throw edges (soft edges), one row per bucket per shift
    final_model.json             the model fitted on every season (the pages read its cut points; use it to score new seasons)
    bucket_sizes.txt             how the plays spread over the buckets
    distributions.txt            quantiles of each measure, per kind
    (and percentage-version/site/data.js, by build_pages.py: the numbers the three HTML pages read)
"""

import argparse
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from data_processing.build_opportunities import build_opportunities

import buckets
import build_pages
from bucket_model import model
from data_processing.paths import PLAYS_STATCAST_DIR
from data_processing.pull_retrosheet import SEASONS

OUT_DIR = REPO / "data" / "processed" / "percentage_version"

QUANTILES = [0, .05, .1, .25, .5, .75, .9, .95, 1]
MAX_MARGIN = 6      # chances with either team ahead by MORE than this many runs are left out as low leverage (blowouts)
KEEP = ["season", "gid", "opportunity_type", "runner_id", "team", "inning", "outs_pre", "event",
        "sc_launch_speed", "sc_launch_angle", "spray_angle", "depth", "fielder_dist", "zone", "throw_dist", "hittype",
        "took_extra_base", "thrown_out", "pct_go", "pct_safe", "pct_out"]
MEASURES = ["sc_launch_speed", "sc_launch_angle", "spray_angle", "depth", "fielder_dist", "throw_dist"]


def size_report(table):
    """How the plays spread over the buckets of each play type."""
    lines = []
    for kind, g in table.groupby("opportunity_type"):
        n = g["n"]
        lines.append(f"{kind:<14} {len(g):>5,} buckets for {n.sum():>7,} plays: smallest {n.min():>3,}, median {int(n.median()):>4,}, "
                     f"largest {n.max():>6,}; plays in buckets under 5: {n[n < 5].sum() / n.sum():5.1%}, under 10: {n[n < 10].sum() / n.sum():5.1%}")
    return "\n".join(lines)


def distributions(opps):
    lines = []
    for kind, g in opps.groupby("opportunity_type"):
        lines += [f"\n== {kind}  (n={len(g):,}, {g['took_extra_base'].mean():.1%} went)"]
        lines.append(g[MEASURES].quantile(QUANTILES).round(1).to_string())
    return "\n".join(lines)


def drop_blowouts(opps, max_margin=MAX_MARGIN):
    """Drop chances where the score gap (before the play, either team ahead) is more than max_margin runs: nothing
    rides on the decision, so runners take or skip bases differently (the go rate falls at 7+ runs ahead)."""
    margin = (opps["score_h"] - opps["score_v"]).abs()
    kept = opps[margin <= max_margin]
    print(f"Dropped {len(opps) - len(kept):,} of {len(opps):,} chances in games decided by more than {max_margin} runs")
    return kept.reset_index(drop=True)


def check_inputs():
    """Stop with a pointer to DATA.md if the joined play files are not there."""
    missing = [f"{y}.parquet" for y in SEASONS if not (PLAYS_STATCAST_DIR / f"{y}.parquet").exists()]
    if missing:
        sys.exit(f"Missing in {PLAYS_STATCAST_DIR}: {', '.join(missing)}\n"
                 f"See percentage-version/DATA.md for how to download and build them.")


def main():
    parser = argparse.ArgumentParser(description="Build the percentage version's data.")
    parser.add_argument("--include-blowouts", action="store_true",
                        help="keep chances in games decided by more than MAX_MARGIN runs. Writes ONLY opportunities_bucketed.csv, to "
                             "with_blowouts/, for `run_model.py scores --blowouts include`. The standard files and pages are not touched.")
    args = parser.parse_args()
    check_inputs()
    if args.include_blowouts:
        out = OUT_DIR / "with_blowouts"
        out.mkdir(parents=True, exist_ok=True)
        opps = buckets.add_percentages(buckets.assign_buckets(build_opportunities()))
        opps[KEEP].to_csv(out / "opportunities_bucketed.csv", index=False)
        print(f"{len(opps):,} chances (blowouts included) written to {out}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opps = buckets.assign_buckets(drop_blowouts(build_opportunities()))
    opps = buckets.add_percentages(opps)

    opps[KEEP].to_csv(OUT_DIR / "opportunities_bucketed.csv", index=False)
    models = buckets.final_models(opps)
    model.save(models, buckets.FINAL_MODEL)
    table = buckets.bucket_table(opps, models)
    table.to_csv(OUT_DIR / "bucket_table.csv", index=False)
    buckets.soft_tables(opps, models).to_csv(OUT_DIR / "soft_bucket_tables.csv", index=False)
    (OUT_DIR / "bucket_sizes.txt").write_text(size_report(table))
    (OUT_DIR / "distributions.txt").write_text(distributions(opps))

    print(f"{len(opps):,} chances in {len(table):,} buckets (recipes in src/bucket_model/recipes.py)\n")
    print(size_report(table))
    print(f"\nWrote {OUT_DIR}")
    build_pages.main()


if __name__ == "__main__":
    main()
