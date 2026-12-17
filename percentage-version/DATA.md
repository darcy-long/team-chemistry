# Getting the data

You only need this on a computer that does not have the data yet. The data is not in git (about 1.1 GB). No account or API key
is needed. To just look at the results, open `percentage-version/site/calculator.html`; that needs no data.

## Steps

Run these from the repo root.

**1. Set up Python** (3.10 or newer):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Download everything** (about 1.5 GB of free disk space needed):

```bash
.venv/bin/python src/data_processing/pull_all.py
```

The Statcast download is the slow part. If it stops partway, run the same command again: finished downloads are skipped.

**3. Build the stat:**

```bash
.venv/bin/python percentage-version/setup_data.py
.venv/bin/python percentage-version/run_model.py scores
```

**It worked if** `setup_data.py` reports 370,935 chances.

## Which years

2015 to 2025, without 2020 (a 60 game season). The list is in `src/data_processing/seasons.py`. A newer season is tested
separately: `.venv/bin/python percentage-version/test_new_season.py 2026`.

## What `pull_all.py` runs

If one step fails, you can fix it and run that script by itself. All are in `src/data_processing/`.

| Script | What it gets or builds | Saved in |
|---|---|---|
| `pull_statcast.py` | every pitch, from Baseball Savant (through `pybaseball`) | `data/raw/statcast_YYYY.parquet` |
| `pull_retrosheet.py` | play-by-play, from retrosheet.org | `data/raw/retrosheet/` |
| `player_crosswalk.py` | matches player IDs between the two (Chadwick Bureau Register) | `data/raw/register_crosswalk.parquet` |
| `game_crosswalk.py` | matches games between the two | `data/processed/shared/game_crosswalk.csv` |
| `play_pitch_join.py` | joins each play to its Statcast ball-in-play data | `data/processed/shared/plays_statcast/` |
| `pull_sprint_speed.py` | runner sprint speed, only used by `--speed adjust` | `data/raw/sprint_speed/` |

## Data credit

"The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact
Retrosheet at www.retrosheet.org."

Statcast data is from Baseball Savant. Check each source's terms before sharing the downloaded files themselves.
