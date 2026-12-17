"""EXPERIMENT: add the runner's sprint speed to every bucket, and compare with the smooth model's own-speed version.
Changes nothing in the final model or the pages. From the repo root:
    .venv/bin/python percentage-version/experiments/speed_buckets.py

Sprint speed is deliberately NOT in the final recipes (it is the skill the stat credits). Here it goes in, so a runner is
compared with runners of his own speed, which is what the smooth model's --own-speed option does. Every season is predicted
from the other seasons, as everywhere else. Plays with no sprint speed (about 1%) are left out of ALL versions here so
they are scored on the same plays."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bucket_model import validate  # noqa: E402
from bucket_model.data import load_plays  # noqa: E402
from bucket_model.model import OUTCOME  # noqa: E402
from bucket_model.recipes import STARTS  # noqa: E402
from data_processing.baserunning_utils import add_sprint_speed_decile  # noqa: E402

SMOOTH = ROOT / "data/processed/extra_bases/variants"
MIN_CHANCES = 50

plays = add_sprint_speed_decile(load_plays()).reset_index(drop=True)
print(f"{len(plays):,} chances with a sprint speed, {plays['season'].min()}-{plays['season'].max()}\n")

CONFIGS = {"current (no speed)": lambda r: r,
           "+ speed, 3 groups": lambda r: r.add("sprint_speed", 3),
           "+ speed, 5 groups": lambda r: r.add("sprint_speed", 5)}

preds = {}
for name, change in CONFIGS.items():
    p = pd.Series(np.nan, index=plays.index)
    for kind, start in STARTS.items():
        own = plays[plays["opportunity_type"] == kind]
        p[own.index] = validate.cross_validate(own, change(start))
    preds[name] = p

# 1. does speed help predict going? (log loss: lower is better) ---------------------------------------------------------------
y = plays[OUTCOME].to_numpy(dtype=float)
base = preds["current (no speed)"]
print("1. OUT-OF-SAMPLE FIT (log loss per play, lower = better; change vs current with a 95% range)")
for name, p in preds.items():
    ll = validate.log_loss(y, p.to_numpy()).mean()
    if name.startswith("current"):
        print(f"   {name:<20} {ll:.4f}")
    else:
        c = validate.compare(plays, p, base)
        print(f"   {name:<20} {ll:.4f}   change {c['change']:+.4f} ({c['low']:+.4f} to {c['high']:+.4f}), better in {c['seasons_better']}/{c['seasons']} seasons")

# 2. runner scores: how much of the speed is left in them? -----------------------------------------------------------------------
speed = plays.groupby(["runner_id", "season"])["sprint_speed"].first().rename("sprint_speed")
runners = {}
for name, p in preds.items():
    t = plays.assign(r=y - p.to_numpy()).groupby(["runner_id", "season"])["r"].agg(["mean", "size"]).join(speed)
    runners[name] = t[t["size"] >= MIN_CHANCES].rename(columns={"mean": "score"})
print(f"\n2. RUNNER-SEASONS WITH {MIN_CHANCES}+ CHANCES: score = went - expected, per chance, x100")
print(f"   {'':<20} {'runners':>8} {'SD':>6} {'corr w/ speed':>14} {'repeats (next yr)':>18}")
for name, t in runners.items():
    rel, pairs = validate.reliability(plays, preds[name], "runner_id", 40)
    print(f"   {name:<20} {len(t):>8,} {100 * t['score'].std():>6.2f} {t['score'].corr(t['sprint_speed']):>14.2f} {rel:>12.2f} ({pairs} pairs)")

# 3. against the smooth model (own-speed and speed-neutral), same runner-seasons ------------------------------------------------
print("\n3. AGREEMENT WITH THE SMOOTH MODEL (correlation of runner-season scores; the smooth model's are in bases per 100 chances)")
for label, f in [("smooth, own-speed", "extra_bases_runners_ownspeed.csv"), ("smooth, speed-neutral", None)]:
    path = SMOOTH / f if f else ROOT / "data/processed/extra_bases/extra_bases_runners.csv"
    if not path.exists():
        print(f"   {label}: file not found ({path.relative_to(ROOT)}), skipped")
        continue
    sm = pd.read_csv(path).set_index(["runner_id", "season"])["per_100"].rename("smooth")
    print(f"   vs {label}  ({sm.size:,} runner-seasons in that file)")
    for name, t in runners.items():
        j = t.join(sm, how="inner")
        print(f"      {name:<20} r = {j['score'].corr(j['smooth']):.2f}  (n = {len(j):,}), smooth's own corr with speed {j['smooth'].corr(j['sprint_speed']):.2f}")

# 4. do the org-style team gaps shrink once runner speed is accounted for? ------------------------------------------------------
print("\n4. TEAM SCORES (went - expected per 100 chances, all seasons): does speed explain the Astros / Rockies pattern?")
teams = {n: (plays.assign(r=y - p.to_numpy()).groupby("team")["r"].mean() * 100) for n, p in preds.items()}
t4 = pd.DataFrame(teams).round(2)
print(t4.loc[["HOU", "COL"]].to_string())
for name, p in preds.items():
    rel, pairs = validate.reliability(plays, p, "team", 1)
    print(f"   team score repeats year to year, {name:<20} r = {rel:.2f} ({pairs} pairs)")

out = ROOT / "data/processed/percentage_version/scores/experiment_speed_runner_seasons.csv"
pd.concat({n: t["score"] for n, t in runners.items()}, axis=1).join(speed).to_csv(out)
print("\nwrote", out.relative_to(ROOT))
