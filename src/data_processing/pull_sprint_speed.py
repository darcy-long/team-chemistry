"""
Download Statcast Sprint Speed for each season into data/raw/sprint_speed/.
Used as the runner-speed control for Extra Base Attempts Above Expected (a fast runner should
be expected to take more extra bases). Seasons already downloaded are skipped.

Join it to Retrosheet plays with the MLBAM ID from player_crosswalk.py
(sprint speed's player_id is the MLBAM ID).

Usage:
    python src/data_processing/pull_sprint_speed.py
"""

import io
import sys
from pathlib import Path

import pandas as pd
import requests

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data_processing.paths import RAW_DIR
from data_processing.seasons import SEASONS

CACHE_DIR = RAW_DIR / "sprint_speed"
URL = ("https://baseballsavant.mlb.com/leaderboard/sprint_speed?min_season={year}&max_season={year}"
       "&position=&team=&min={min_opp}&csv=true")


def pull_season(year, min_opp=5, force=False):
    """Sprint speed for one season. min_opp = minimum sprint opportunities to be listed."""
    cache = CACHE_DIR / f"{year}.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)

    print(f"{year}: downloading sprint speed...")
    resp = requests.get(URL.format(year=year, min_opp=min_opp), timeout=120)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")))
    df["season"] = year

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def pull_all_seasons(seasons=SEASONS):
    return pd.concat([pull_season(y) for y in seasons], ignore_index=True)


if __name__ == "__main__":
    all_speed = pull_all_seasons()
    print(f"\nDone. {len(all_speed):,} player-seasons saved in {CACHE_DIR}:")
    print(all_speed.groupby("season").size().rename("players").to_string())
