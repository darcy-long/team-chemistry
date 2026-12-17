"""Minimal defensive flip of Extra Base Attempts Above Expected, at team level. Run from the repo root:
    .venv/bin/python percentage-version/experiments/defense/team_defense_scores.py

Same plays and same expected chances as the runner stat; each play is credited to the FIELDING team (the other team in the
game) instead of the runner's team. Sign is flipped, so positive = runners went LESS than a typical runner would have
against this defense (held / deterred). Also reports how often runners who went were thrown out.
Not run values, not per-fielder, no runner-speed control yet (see the notes in the chat / DECISIONS.md)."""
import glob
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/processed/percentage_version/scores/team_defense_seasons.csv"
OUT_ROAD = ROOT / "data/processed/percentage_version/scores/team_defense_seasons_road.csv"
STD = {"ANA": "LAA", "ARI": "AZ", "CHA": "CWS", "CHN": "CHC", "FLO": "MIA", "KCA": "KC", "LAN": "LAD", "MON": "WSH", "NYA": "NYY",
       "NYN": "NYM", "OAK": "ATH", "SDN": "SD", "SFN": "SF", "SLN": "STL", "TBA": "TB", "WAS": "WSH"}

d = pd.read_csv(ROOT / "data/processed/percentage_version/scores/scores_by_play.csv")

pairs = pd.concat([pd.read_parquet(f, columns=["gid", "batteam", "pitteam"]).drop_duplicates()
                   for f in sorted(glob.glob(str(ROOT / "data/raw/retrosheet/*plays.parquet")))])
pairs = pd.DataFrame({"gid": pairs["gid"], "team": pairs["batteam"].replace(STD),
                      "fld": pairs["pitteam"].replace(STD)}).drop_duplicates()
d = d.merge(pairs, on=["gid", "team"], how="left")
print("plays with a fielding team:", round(d["fld"].notna().mean(), 4))
d = d.dropna(subset=["fld"])

# defense score per play = expected go - went (the runner score with the sign flipped)
d["def_score"] = -d["score"]
gc = pd.read_csv(ROOT / "data/processed/shared/game_crosswalk.csv")[["gid", "home"]].drop_duplicates("gid")
d = d.merge(gc, on="gid", how="left")
road = d[d["fld"] != d["home"]]   # the defense is the visiting team: removes its own ballpark's walls and dimensions


def summarize(x, by):
    g = x.groupby(by).agg(extra_base_chances=("score", "size"), went=("took_extra_base", "sum"),
                          thrown_out=("thrown_out", "sum"), def_score=("def_score", "mean"))
    g["fewer_runners_going_per100"] = 100 * g["def_score"]
    g["pct_of_runners_who_went_thrown_out"] = 100 * g["thrown_out"] / g["went"].clip(lower=1)
    return g.drop(columns=["def_score", "went", "thrown_out"])


# per-season files (all games, and road games only)
summarize(d, ["season", "fld"]).rename_axis(["season", "team"]).reset_index().to_csv(OUT, index=False)
summarize(road, ["season", "fld"]).rename_axis(["season", "team"]).reset_index().to_csv(OUT_ROAD, index=False)
print("wrote", OUT.relative_to(ROOT), "and", OUT_ROAD.relative_to(ROOT))

# all seasons together, one table for every game and one for road games only. Road is centered on the league road average
# (home batters go a bit more than visitors overall), so 0 = an average road defense.
a, r = summarize(d, "fld"), summarize(road, "fld")
r["fewer_runners_going_per100"] -= 100 * road["def_score"].mean()
cols = {"extra_base_chances": "chances", "fewer_runners_going_per100": "fewer_going", "pct_of_runners_who_went_thrown_out": "thrown_out"}
print("\nfewer_going: runners who went, per 100 chances, vs. a typical runner (positive = runners held back, good defense)")
print("thrown_out: % of runners who went that were thrown out")
for title, note, t in [
        ("ALL GAMES", "Every game, home and away.", a),
        ("ROAD GAMES ONLY", "Only games where the defense was the visiting team. This takes out each team's own ballpark, so a\n"
                            "small park or odd walls can't help or hurt its score. 0 = an average road defense.", r)]:
    t = t.rename(columns=cols).rename_axis("defense").sort_values("fewer_going", ascending=False)
    print(f"\n{title}\n{note}\n" + t.round(2).to_string())
