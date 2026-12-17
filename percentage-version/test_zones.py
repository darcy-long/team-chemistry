"""Checks that zones.js (used by the HTML pages) gives the same zone and throw bin as buckets.py for real plays.
Run from the repo root (needs node):  .venv/bin/python percentage-version/test_zones.py"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_pages import final_model, params  # noqa: E402

SRC = HERE.parent / 'data' / 'processed' / 'percentage_version' / 'opportunities_bucketed.csv'

d = pd.read_csv(SRC).dropna(subset=["spray_angle", "depth", "throw_dist"]).sample(5000, random_state=0)
a = np.radians(d["spray_angle"])
x, y = d["depth"] * np.sin(a), d["depth"] * np.cos(a)
rows = [[float(i), float(j), k] for i, j, k in zip(x, y, d["opportunity_type"])]
js = f"""
const makeZones = require({json.dumps(str(HERE / 'site' / 'zones.js'))});
const Z = makeZones({json.dumps(params(final_model()))});
const rows = {json.dumps(rows)};
console.log(JSON.stringify(rows.map(([x, y, k]) => [Z.zoneOf(x, y), Z.throwBin(k, x, y)])));
"""
out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
zone_js = np.array([o[0] for o in out])
tb_js = np.array([o[1] for o in out])
cuts = {k: np.array(m["encoding"]["throw_dist"][1]) for k, m in final_model().items()}
expected_bin = np.array([np.searchsorted(cuts[k], t, side="left") for k, t in zip(d["opportunity_type"], d["throw_dist"])])
bad_z, bad_t = (zone_js != d["zone"].to_numpy()).sum(), (tb_js != expected_bin).sum()
print(f"{len(d)} plays: {bad_z} zone mismatches, {bad_t} throw-bin mismatches")
sys.exit(1 if bad_z or bad_t else 0)
