"""Checks that model.js (used by the HTML pages) gives the same expected percentages as src/bucket_model for real plays.
Run from the repo root (needs node, after setup_data.py):  .venv/bin/python percentage-version/test_model_js.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import buckets  # noqa: E402
from bucket_model import model  # noqa: E402
from bucket_model.data import add_derived  # noqa: E402

d = pd.read_csv(HERE.parent / "data" / "processed" / "percentage_version" / "opportunities_bucketed.csv")
d = d[d["hittype"].isin(["G", "L", "F", "P"])].dropna(subset=["spray_angle", "depth", "sc_launch_speed", "sc_launch_angle", "throw_dist"])
d = d.sample(6000, random_state=0)
plays = add_derived(d)
saved = buckets.FINAL_MODEL
final = model.load(saved)
py = {"go": model.predict(final, plays) * 100}
for name, outcome in (("safe", "safe_extra_base"), ("out", "thrown_out")):
    models = {k: v for k, v in model.train(pd.read_csv(HERE.parent / "data" / "processed" / "percentage_version" / "opportunities_bucketed.csv")
                                          .pipe(add_derived), {k: m.recipe for k, m in final.items()}, outcome).items()}
    py[name] = model.predict(models, plays) * 100

a = np.radians(d["spray_angle"])
rows = [[float(depth * np.sin(r)), float(depth * np.cos(r)), kind, int(o), h, float(ev), float(la)]
        for r, depth, kind, o, h, ev, la in zip(a, d["depth"], d["opportunity_type"], d["outs_pre"], d["hittype"], d["sc_launch_speed"], d["sc_launch_angle"])]
page = json.loads(Path(HERE / "site" / "data.js").read_text().split("PAGE_DATA = ", 1)[1].rsplit(";", 1)[0])
js = f"""
const makeZones = require({json.dumps(str(HERE / 'site' / 'zones.js'))});
const makeModel = require({json.dumps(str(HERE / 'site' / 'model.js'))});
const D = {json.dumps(page)};
const Z = makeZones(D.params), M = makeModel(D.model, Z);
const rows = {json.dumps(rows)};
console.log(JSON.stringify(rows.map(([x, y, kind, outs, hit, ev, la]) => {{ const e = M.estimate(kind, {{outs, hit, x, y, ev, la}}); return [e.go, e.safe, e.out]; }})));
"""
with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as handle:         # too big for node -e on the command line
    handle.write(js)
out = np.array(json.loads(subprocess.run(["node", handle.name], capture_output=True, text=True, check=True).stdout))
Path(handle.name).unlink()
worst = {name: float(np.abs(out[:, i] - py[name].to_numpy()).max()) for i, name in enumerate(["go", "safe", "out"])}
print(f"{len(d)} plays, largest difference in percentage points (page vs Python): {worst}")
sys.exit(0 if max(worst.values()) < 1e-6 else 1)
