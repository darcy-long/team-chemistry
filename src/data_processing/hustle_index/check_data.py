"""
Quick sanity check on the CSVs in data/processed/hustle_index/. Run this before trusting the index.

Usage:
    python src/data_processing/hustle_index/check_data.py
"""

import sys
from pathlib import Path

import pandas as pd

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data_processing.paths import HUSTLE_INDEX_PROCESSED_DIR as DATA_DIR
from archive.hustle_index.hustle_index import INDICATORS, to_statcast_code


def main():
    problems = 0
    for name, indicator in INDICATORS.items():
        df = pd.read_csv(DATA_DIR / indicator["file"])
        df["team"] = df[indicator["team_col"]].map(to_statcast_code)
        teams = df.groupby("season")["team"].nunique()
        n_missing = df[indicator["score_col"]].isna().sum()
        print(f"{name}: {len(df)} rows, {n_missing} missing scores, teams per season {teams.min()}-{teams.max()}")
        if n_missing or teams.min() != 30 or df.duplicated(["team", "season"]).any():
            print(f"  -> check {indicator['file']} (missing scores, a team count that isn't 30, or duplicate rows)")
            problems += 1

    print("\nAll good." if not problems else f"\n{problems} indicator file(s) need a look.")


if __name__ == "__main__":
    main()
