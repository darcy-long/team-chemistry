"""
Why this many throw-distance bins? Score 1 to 16 bins on held-out seasons and draw the result as a slide image
(images/why_bins.png). Also prints the table.

How the score works (the same as tune_cutpoints.py):
  - For each season, every bucket's percentage comes only from the OTHER seasons.
  - Each play is scored by how likely the bucket said its result was (log loss, lower is better).
  - Only the number of throw bins changes between rows; everything else is the current buckets.

Run from the repo root (after setup_data.py):
    .venv/bin/python percentage-version/why_bins.py
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_cutpoints as t  # noqa: E402  (loads the plays and the scorer; does not change buckets.py)

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = HERE.parents[1] / "images"
N_BINS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
CHOSEN = len(t.buckets.THROW_DIST_EDGES["1st_on_single"]) - 1   # the number of bins in buckets.py now
WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def score_all():
    rows = []
    for n in N_BINS:
        r = t.evaluate(throw_bins=n)          # n equal-sized throw bins per kind, everything else as in buckets.py
        rows.append({"bins": n, "loss": float(r["loss"]), "buckets": int(r["buckets"]), "median": int(r["median_n"])})
    return rows


def chart(rows):
    W, H, L, R, T, B = 1100, 640, 90, 40, 40, 80
    xs = {n: L + (W - L - R) * i / (len(N_BINS) - 1) for i, n in enumerate(N_BINS)}   # evenly spaced ticks
    lo, hi = 0.335, max(r["loss"] for r in rows) + 0.006
    y = lambda v: (H - B) - (H - T - B) * (v - lo) / (hi - lo)   # lower scores (better) sit lower on the chart
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,-apple-system,Segoe UI,sans-serif">']
    for v in [0.34, 0.36, 0.38, 0.40, 0.42]:
        if lo <= v <= hi:
            s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e3e5e9"/>')
            s.append(f'<text x="{L - 12}" y="{y(v):.1f}" text-anchor="end" dominant-baseline="central" font-size="20" fill="#5b6472">{v:.2f}</text>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="#9aa1ac" stroke-width="2"/>')
    pts = " ".join(f"{xs[r['bins']]:.1f},{y(r['loss']):.1f}" for r in rows)
    s.append(f'<polyline points="{pts}" fill="none" stroke="#8a93a1" stroke-width="3.5" stroke-linejoin="round"/>')
    for r in rows:
        x, yy = xs[r["bins"]], y(r["loss"])
        on = r["bins"] == CHOSEN
        s.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="{12 if on else 7}" fill="{"#1d4e89" if on else "#8a93a1"}" stroke="#fff" stroke-width="3"/>')
        s.append(f'<text x="{x:.1f}" y="{H - B + 34}" text-anchor="middle" font-size="22" font-weight="{700 if on else 400}" fill="#1d2330">{r["bins"]}</text>')
    # direct labels: the median bucket size at a few points
    for r in rows:
        if r["bins"] in (1, 3, 6, 12, 16):
            x, yy = xs[r["bins"]], y(r["loss"])
            if r["bins"] == 1:
                xx, dy, anchor = x + 22, 18, "start"
            elif r["bins"] in (12, 16):          # the line climbs to the right, so put these above-left of their points
                xx, dy, anchor = x - 24, -32, "end"
            else:
                xx, dy, anchor = x, 44, "middle"
            s.append(f'<text x="{xx:.1f}" y="{yy + dy:.1f}" text-anchor="{anchor}" font-size="21" font-weight="{700 if r["bins"] == CHOSEN else 500}" fill="#1d2330">{r["loss"]:.4f}</text>')
            s.append(f'<text x="{xx:.1f}" y="{yy + dy + 24:.1f}" text-anchor="{anchor}" font-size="17" fill="#5b6472">{r["median"]:,}-play median bucket</text>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="22" fill="#1d2330">Number of throw-distance bins</text>')
    s.append(f'<text transform="translate(26 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="22" fill="#1d2330">Score on held-out seasons (lower is better)</text>')
    s.append("</svg>")
    return "\n".join(s)


def page(rows):
    by = {r["bins"]: r for r in rows}
    bullets = [
        ("Too few bins", f"One bin gives the same percentage to a 100 ft throw and a 250 ft throw. Going from {1} to {CHOSEN} bins improves the score from {by[1]['loss']:.3f} to {by[CHOSEN]['loss']:.3f}."),
        ("Too many bins", f"With 16 bins, a typical bucket holds only {by[16]['median']} plays, so the percentages get noisy and the score gets worse again."),
        (f"{WORDS.get(CHOSEN, str(CHOSEN)).capitalize()} is in the flat part", f"From about 5 to 10 bins the score is nearly the same (within {max(by[n]['loss'] for n in (5, 6, 7, 8, 10)) - min(by[n]['loss'] for n in (5, 6, 7, 8, 10)):.3f}). I took {WORDS.get(CHOSEN, str(CHOSEN))} for now: a typical bucket keeps {by[CHOSEN]['median']} plays and the bins are easy to read."),
    ]
    items = "".join(f"<li><b>{h}</b><p>{t_}</p></li>" for h, t_ in bullets)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body {{ margin:0; width:1920px; height:1080px; background:#fff; color:#1d2330; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }}
.wrap {{ display:grid; grid-template-columns:1200px 1fr; height:1080px; }}
.left {{ padding:150px 0 0 50px; }} .left svg {{ width:1150px; height:auto; display:block; }}
.right {{ padding:140px 70px 0 20px; }}
h1 {{ position:absolute; left:50px; top:44px; margin:0; font-size:46px; letter-spacing:-.01em; }}
.sub {{ position:absolute; left:50px; top:106px; font-size:24px; color:#5b6472; }}
ul {{ list-style:none; padding:0; margin:0; display:flex; flex-direction:column; gap:34px; }}
li b {{ font-size:30px; }} li p {{ margin:6px 0 0; font-size:25px; line-height:1.38; color:#3c4452; }}
.foot {{ position:absolute; left:50px; bottom:26px; font-size:19px; color:#6b7380; }}
</style></head><body>
<h1>Why {WORDS.get(CHOSEN, CHOSEN)} throw-distance bins?</h1><div class="sub">Each kind of chance is cut into equal-sized groups by throw distance. How many groups?</div>
<div class="wrap"><div class="left">{chart(rows)}</div><div class="right"><ul>{items}</ul></div></div>
<div class="foot">Each season is scored using percentages built only from the other nine seasons. The small number beside each labeled point is the median bucket size.</div>
</body></html>"""


def main():
    rows = score_all()
    print(f"{'bins':>5} {'log loss':>9} {'buckets':>8} {'median plays':>13}")
    for r in rows:
        print(f"{r['bins']:>5} {r['loss']:9.4f} {r['buckets']:8,} {r['median']:13}" + ("   <- chosen" if r["bins"] == CHOSEN else ""))
    OUT.mkdir(exist_ok=True)
    html, png = OUT / "why_bins.html", OUT / "why_bins.png"
    html.write_text(page(rows))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    "--window-size=1920,1080", f"--screenshot={png}", f"file://{html}"], check=True, capture_output=True)
    print("Wrote", png)


if __name__ == "__main__":
    main()
