"""Shared data paths for the team-chemistry repository."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

SHARED_PROCESSED_DIR = PROCESSED_DIR / "shared"
PLAYS_STATCAST_DIR = SHARED_PROCESSED_DIR / "plays_statcast"
GAME_CROSSWALK_PATH = SHARED_PROCESSED_DIR / "game_crosswalk.csv"
STANDINGS_PATH = SHARED_PROCESSED_DIR / "standings.csv"

EXTRA_BASES_PROCESSED_DIR = PROCESSED_DIR / "extra_bases"
HUSTLE_INDEX_PROCESSED_DIR = PROCESSED_DIR / "hustle_index"
SAVANT_DIR = RAW_DIR / "savant"
