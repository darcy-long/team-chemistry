"""
Plain-English recipe lists for percentage-version/RECIPES.md, written from STARTS so the notes cannot drift from the code.

    run_model.py recipes           print them
    run_model.py recipes --write   put them into RECIPES.md, between its <!-- recipe:... --> and <!-- table --> markers

Everything outside the markers in RECIPES.md is written by hand (the decision and the baseball reasons).
"""

import re

from bucket_model.recipes import DISPLAY_NAMES, PLACEHOLDER_CUTS, QUESTIONS, STARTS, TARGET_BASE

SHORT = {"outs_pre": "outs", "outs_group": "outs", "hittype": "hit type", "zone": "zone", "zone_wide": "zone (corner / gap / infield)", "throw_dist": "throw",
         "sc_launch_speed": "exit velocity", "sc_launch_angle": "launch angle", "hang_time": "hang time",
         "hang_time_air": "hang time (air balls)",
         "spray_angle": "field side", "fielder_dist": "distance to fielder", "fielder_group": "infield/outfield"}


def _cut_text(column, cut):
    if isinstance(cut, int):
        return f"{cut} equal groups"
    return "cut at " + ", ".join(f"{v:g}" for v in cut)


def bullet(kind, recipe, column):
    cut = recipe.cuts.get(column)
    if column == "outs_group":
        text = "Outs: 2 outs vs 0-1 outs"
    elif column == "outs_pre":
        text = "Outs: each count on its own"
    elif column == "hittype":
        text = "Hit type"
    elif column == "zone":
        text = "Zone"
    elif column == "zone_wide":
        text = "Zone: infield, corner (left or right field) or gap-or-center"
    elif column == "throw_dist":
        text = f"Throw distance to {TARGET_BASE[kind]}: {_cut_text(column, cut)}"
    elif column == "sc_launch_speed":
        text = "Exit velocity: " + ("under or over " + f"{cut[0]:g}" + " mph" if cut and not isinstance(cut, int) and len(cut) == 1
                                    else _cut_text(column, cut) if cut else "as measured")
    elif column == "hang_time":
        text = f"Hang time: {_cut_text(column, cut)}" if cut else "Hang time"
    elif column == "hang_time_air":
        text = f"Hang time, balls in the air only: {_cut_text(column, cut)}"
    else:
        text = SHORT.get(column, column).capitalize() + (f": {_cut_text(column, cut)}" if cut else "")
    return text + (" (placeholder)" if column in PLACEHOLDER_CUTS else "")


def recipe_lines(kind):
    recipe = STARTS[kind]
    lines = [bullet(kind, recipe, column) for column in recipe.columns]
    if recipe.shrink and recipe.fallback is not None:
        toward = " and ".join(SHORT.get(c, c) for c in recipe.fallback) or "the play type's rate"
        lines.append(f"Small buckets: pulled toward the same {toward}, as if that group had {recipe.shrink:g} extra plays")
    elif recipe.shrink:
        lines.append(f"Small buckets: pulled toward the broader bucket (shrink {recipe.shrink:g})")
    elif recipe.min_n > 1:
        lines.append(f"Small buckets: under {recipe.min_n} plays use the broader bucket")
    if recipe.soft:
        shifts = " and ".join(f"{v:+g}" for v in recipe.soft)
        lines.append(f"Soft throw edges: the chance is the average of {len(recipe.soft)} bucket tables with the throw cuts shifted {shifts} ft")
    return [f"- {line}" for line in lines]


def table_lines():
    rows = ["| Play type | The decision | What makes up a bucket |", "|---|---|---|"]
    for kind in STARTS:
        parts = [SHORT.get(c, c) + ("" if c not in STARTS[kind].cuts or c != "throw_dist" else f" ({STARTS[kind].cuts[c]})")
                 for c in STARTS[kind].columns]
        rows.append(f"| {DISPLAY_NAMES[kind]} | {QUESTIONS[kind]} | {', '.join(parts)} |")
    return rows


def update(text):
    """RECIPES.md with every generated block rewritten from the code."""
    for kind in STARTS:
        text = _replace(text, f"recipe:{kind}", recipe_lines(kind))
    return _replace(text, "table", table_lines())


def _replace(text, name, lines):
    pattern = re.compile(rf"(<!-- {re.escape(name)} -->).*?(\n<!-- /{re.escape(name.split(':')[0])} -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"RECIPES.md has no <!-- {name} --> block")
    return pattern.sub(lambda m: m.group(1) + "\n" + "\n".join(lines) + m.group(2), text, count=1)
