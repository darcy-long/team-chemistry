"""
Make slide images of the zones: images/zones_slide.png (zones only) and images/zones_with_throw_distance.png (the same
zones with the throw-distance rings for a runner on 1st on a single). The geometry comes from buckets.py, so the
picture follows the rules if they change. Needs Google Chrome (headless) for the screenshot.

Run from the repo root:
    .venv/bin/python percentage-version/build_zone_image.py
"""

import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import buckets  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = HERE / "images"
COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]   # LF LC CF RC RF
R = 400                      # drawn fence
IF_R = buckets.INFIELD_DEPTH
CUTS = [-45] + [float(e) for e in buckets.SPRAY_EDGES[1:-1]] + [45]
B = 90 / math.sqrt(2)
THIRD = (-B, B)
THROW_EDGES = [e for e in buckets.THROW_DIST_EDGES["1st_on_single"][1:-1]]
CLOSE = buckets.CLOSE_RADIUS


def pt(r, deg):
    a = math.radians(deg)
    return r * math.sin(a), -r * math.cos(a)       # svg y is down


def wedge(r, a0, a1):
    (x0, y0), (x1, y1) = pt(r, a0), pt(r, a1)
    return f"M0,0 L{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f} Z"


def svg(rings):
    s = [f'<svg viewBox="-330 -480 660 520" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,-apple-system,Segoe UI,sans-serif">']
    s.append("<defs>")
    for i, name in enumerate(buckets.SPRAY_ZONES):
        s.append(f'<clipPath id="c{i}"><path d="{wedge(R, CUTS[i], CUTS[i + 1])}"/></clipPath>')
    s.append(f'<clipPath id="fair"><path d="{wedge(R, -45, 45)}"/></clipPath></defs>')
    # far = light tint of the sector colour
    for i in range(5):
        s.append(f'<path d="{wedge(R, CUTS[i], CUTS[i + 1])}" fill="{COLORS[i]}" fill-opacity=".26"/>')
    # close = within CLOSE ft of a standard fielder, drawn darker and clipped to each sector
    for i in range(5):
        s.append(f'<g clip-path="url(#c{i})">')
        for sx, sy in buckets.STANDARD_OUTFIELDERS:
            s.append(f'<circle cx="{sx}" cy="{-sy}" r="{CLOSE}" fill="{COLORS[i]}" fill-opacity=".78"/>')
        s.append("</g>")
    # infield
    s.append(f'<path d="{wedge(IF_R, -45, 45)}" fill="#d3d7de"/>')
    # borders between sectors, infield arc, fence and foul lines
    for a in CUTS[1:-1]:
        (x0, y0), (x1, y1) = pt(IF_R, a), pt(R, a)
        s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#fff" stroke-width="3.5"/>')
    (x0, y0), (x1, y1) = pt(IF_R, -45), pt(IF_R, 45)
    s.append(f'<path d="M{x0:.1f},{y0:.1f} A{IF_R},{IF_R} 0 0 1 {x1:.1f},{y1:.1f}" fill="none" stroke="#fff" stroke-width="3.5"/>')
    s.append(f'<path d="{wedge(R, -45, 45)}" fill="none" stroke="#fff" stroke-width="3.5"/>')
    # diamond
    s.append(f'<path d="M0,0 L{B:.1f},{-B:.1f} L0,{-2 * B:.1f} L{-B:.1f},{-B:.1f} Z" fill="none" stroke="#fff" stroke-width="2.5"/>')
    for x, y in [(0, 0), (B, B), (0, 2 * B), (-B, B)]:
        s.append(f'<rect x="{x - 5:.1f}" y="{-y - 5:.1f}" width="10" height="10" fill="#fff" stroke="#555" stroke-width="1" transform="rotate(45 {x:.1f} {-y:.1f})"/>')
    if rings:
        s.append('<g clip-path="url(#fair)">')
        for e in THROW_EDGES:
            s.append(f'<circle cx="{THIRD[0]:.1f}" cy="{-THIRD[1]:.1f}" r="{e}" fill="none" stroke="#1d2330" stroke-opacity=".7" stroke-width="2.4"/>')
        s.append("</g>")
        for k, e in enumerate(THROW_EDGES):
            ang = math.radians(38 if k % 2 == 0 else 70)      # alternate two directions so the labels do not collide
            x, y = THIRD[0] + e * math.cos(ang), -(THIRD[1] + e * math.sin(ang))
            s.append(f'<rect x="{x - 27:.1f}" y="{y - 11:.1f}" width="54" height="22" rx="4" fill="#fff" stroke="#1d2330" stroke-opacity=".5"/>')
            s.append(f'<text x="{x:.1f}" y="{y + 1:.1f}" text-anchor="middle" dominant-baseline="central" font-size="14" font-weight="600" fill="#1d2330">{round(e)} ft</text>')
        s.append(f'<circle cx="{THIRD[0]:.1f}" cy="{-THIRD[1]:.1f}" r="10" fill="none" stroke="#f2b705" stroke-width="3.5"/>')
    # the assumed fielders
    for sx, sy in buckets.STANDARD_OUTFIELDERS:
        s.append(f'<circle cx="{sx}" cy="{-sy}" r="7.5" fill="#1d2330" stroke="#fff" stroke-width="2.5"/>')
    # sector names and angles outside the fence
    for i, name in enumerate(buckets.SPRAY_ZONES):
        x, y = pt(R + 34, (CUTS[i] + CUTS[i + 1]) / 2)
        s.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" dominant-baseline="central" font-size="26" font-weight="700" fill="#1d2330">{name}</text>')
    for a in CUTS[1:-1]:
        x, y = pt(R + 14, a)
        s.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" dominant-baseline="central" font-size="13" fill="#5b6472">{a:+g}°</text>')
    x, y = pt(IF_R * 0.62, 0)
    s.append(f'<text x="{x - 0:.1f}" y="{y + 40:.1f}" text-anchor="middle" font-size="20" font-weight="700" fill="#3c4452" letter-spacing="1">INFIELD</text>')
    # numbered badges
    for n, (bx, by) in zip("123", [(50, -108), pt(330, CUTS[4]), (44, -343)]):
        s.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="17" fill="#1d2330" stroke="#fff" stroke-width="2.5"/>')
        s.append(f'<text x="{bx:.1f}" y="{by + 1:.1f}" text-anchor="middle" dominant-baseline="central" font-size="19" font-weight="700" fill="#fff">{n}</text>')
    s.append("</svg>")
    return "\n".join(s)


def page(title, subtitle, steps, rings):
    width = 18 * (CUTS[1] - CUTS[0]) / 18
    items = "".join(f'<li><span class="n">{i + 1}</span><div><b>{h}</b><p>{t}</p></div></li>' for i, (h, t) in enumerate(steps))
    legend = ('<div class="key"><span class="sw close"></span>close: within %d ft of a standard fielder'
              '<span class="sw far"></span>far: everywhere else in that wedge'
              '<span class="dot"></span>assumed standard fielder</div>' % CLOSE)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body {{ margin:0; width:1920px; height:1080px; background:#fff; color:#1d2330; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }}
.wrap {{ display:grid; grid-template-columns:1120px 1fr; height:1080px; }}
.left {{ padding:34px 0 0 50px; }}
.left svg {{ width:1070px; height:auto; display:block; }}
.right {{ padding:70px 70px 0 30px; }}
h1 {{ font-size:46px; margin:0 0 8px; letter-spacing:-.01em; }}
.sub {{ font-size:24px; color:#5b6472; margin:0 0 38px; }}
ol {{ list-style:none; padding:0; margin:0; display:flex; flex-direction:column; gap:30px; }}
li {{ display:flex; gap:20px; align-items:flex-start; }}
.n {{ flex:none; width:44px; height:44px; border-radius:50%; background:#1d2330; color:#fff; font-size:24px; font-weight:700; display:grid; place-items:center; margin-top:2px; }}
li b {{ font-size:30px; }} li p {{ margin:4px 0 0; font-size:25px; line-height:1.35; color:#3c4452; }}
.key {{ margin-top:46px; font-size:21px; color:#3c4452; display:grid; grid-template-columns:34px 1fr; gap:12px 12px; align-items:center; }}
.sw {{ width:30px; height:20px; border-radius:3px; }} .sw.close {{ background:#e76624; opacity:.78; }} .sw.far {{ background:#e76624; opacity:.26; }}
.dot {{ width:16px; height:16px; border-radius:50%; background:#1d2330; justify-self:center; }}
.foot {{ position:absolute; left:50px; bottom:26px; font-size:19px; color:#6b7380; }}
</style></head><body><div class="wrap">
<div class="left">{svg(rings)}</div>
<div class="right"><h1>{title}</h1><div class="sub">{subtitle}</div><ol>{items}</ol>{legend}</div>
</div><div class="foot">Zones are made from Statcast hit coordinates (feet from home plate). The three fielder spots are assumed, not tracked.</div></body></html>"""


def main():
    OUT.mkdir(exist_ok=True)
    steps = [
        ("Infield or outfield?", f"Fielded under {IF_R} ft from home plate is the infield."),
        ("Which wedge?", "Five equal 18° wedges across the field: LF, LC, CF, RC, RF."),
        ("Close or far from the fielder?", f"Within {CLOSE} ft of a standard fielder is close (darker). Farther is far (lighter)."),
    ]
    steps_tp = steps + [("How far is the throw?", "Rings measured from the base the runner is heading for. Shown: runner on 1st, single, throwing to third. %d bands." % (len(THROW_EDGES) + 1))]
    jobs = [
        ("zones_slide", "Input 4: Zone the ball was hit to", "Every ball gets one of 11 zones.", steps, False),
        ("zones_with_throw_distance", "Zone + throw distance", "Each zone is cut again by how far the throw is.", steps_tp, True),
    ]
    for name, title, sub, st, rings in jobs:
        html = OUT / f"{name}.html"
        html.write_text(page(title, sub, st, rings))
        png = OUT / f"{name}.png"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1920,1080", f"--screenshot={png}", f"file://{html}"], check=True, capture_output=True)
        print("Wrote", png)


if __name__ == "__main__":
    main()
