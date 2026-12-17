"""
Download Retrosheet play-by-play (plays.csv) for each season into data/raw/retrosheet/.
This is the source for the baserunning indicator and the standings.
Seasons already downloaded are skipped.

Usage:
    python src/data_processing/pull_retrosheet.py
"""

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data_processing.paths import RAW_DIR as _RAW_ROOT
from data_processing.seasons import SEASONS

RAW_DIR = _RAW_ROOT / "retrosheet"

# All-Star game rows use fake team codes, so they get dropped
ALL_STAR_CODES = {"ALS", "NLS"}


def pull_season(year, force=False):
    cache = RAW_DIR / f"{year}plays.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)

    url = f"https://www.retrosheet.org/downloads/plays/{year}plays.zip"
    print(f"{year}: downloading {url}")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(z.open(csv_name), low_memory=False)

    df = df[~df["batteam"].isin(ALL_STAR_CODES) & ~df["pitteam"].isin(ALL_STAR_CODES)]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    print(f"{year}: saved {len(df):,} rows")
    return df


if __name__ == "__main__":
    have, missing = [], []
    for year in SEASONS:
        try:
            have.append((year, len(pull_season(year))))
        except requests.HTTPError as err:
            if err.response is not None and err.response.status_code == 404:
                print(f"{year}: not on Retrosheet yet, skipping")
                missing.append(year)
            else:
                raise
    print(f"\nDone. {len(have)} seasons of play-by-play are in {RAW_DIR}:")
    for year, n in have:
        print(f"  {year}: {n:,} plays")
    if missing:
        print(f"Not on Retrosheet yet: {missing}")
