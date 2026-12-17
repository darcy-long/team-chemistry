"""Do team scores go with winning? Prints the correlations (r) over the standard team-seasons. From the repo root, after
`run_model.py scores`:
    .venv/bin/python percentage-version/correlations.py

Regular season only, to match the standings. "Wins above expected" is actual wins minus Pythagorean wins (from runs scored
and allowed). r runs from -1 to 1; 0 means no relationship."""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STD = {"ANA": "LAA", "ARI": "AZ", "CHA": "CWS", "CHN": "CHC", "FLO": "MIA", "KCA": "KC", "LAN": "LAD", "MON": "WSH", "NYA": "NYY",
       "NYN": "NYM", "OAK": "ATH", "SDN": "SD", "SFN": "SF", "SLN": "STL", "TBA": "TB", "WAS": "WSH"}
KEY = ["season", "gid", "inning", "outs_pre", "opportunity_type", "runner_id"]

plays = pd.read_csv(ROOT / "data/processed/percentage_version/scores/scores_by_play.csv")
plays = plays[~plays.duplicated(KEY, keep=False)]
games = pd.concat([pd.read_parquet(f, columns=["gid", "batteam", "pitteam", "gametype"]).drop_duplicates()
                   for f in sorted(glob.glob(str(ROOT / "data/raw/retrosheet/*plays.parquet")))])
games = pd.DataFrame({"gid": games["gid"], "team": games["batteam"].replace(STD), "fielding": games["pitteam"].replace(STD),
                      "gametype": games["gametype"]}).drop_duplicates()
plays = plays.merge(games, on=["gid", "team"], how="left")
plays = plays[plays["gametype"] == "regular"]
standings = pd.read_csv(ROOT / "data/processed/shared/standings.csv")

offense = plays.groupby(["team", "season"])["score"].mean().rename("value").reset_index()
defense = plays.groupby(["fielding", "season"])["score"].mean().mul(-1).rename("value").reset_index().rename(columns={"fielding": "team"})
print(f"{'team measure':<28}{'r, winning %':>14}{'r, wins above expected':>25}")
for name, table in (("Offense: how often they go", offense), ("Defense: runners held", defense)):
    t = table.merge(standings, on=["team", "season"])
    print(f"{name:<28}{t['value'].corr(t['win_pct']):>14.2f}{t['value'].corr(t['win_outperformance']):>25.2f}")
print(f"({len(offense.merge(standings, on=['team', 'season']))} team-seasons)")
