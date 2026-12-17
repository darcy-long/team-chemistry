"""One command to get all the data: runs the pull and join scripts in order, for the seasons in seasons.py. From the repo root:
    .venv/bin/python src/data_processing/pull_all.py

Downloads that are already on disk are skipped, so it is safe to run again after an interruption (the Statcast download is the
slow one). The crosswalk and join steps are rebuilt each time. Stops at the first step that fails."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["pull_statcast", "pull_retrosheet", "player_crosswalk", "game_crosswalk", "play_pitch_join",
         "pull_sprint_speed"]                                            # last one: only used by scores --speed adjust


def main():
    for i, step in enumerate(STEPS, 1):
        print(f"\n=== {i}/{len(STEPS)}: {step} ===", flush=True)
        if subprocess.run([sys.executable, str(HERE / f"{step}.py")]).returncode:
            sys.exit(f"{step}.py failed, so the later steps were not run. Fix it and run pull_all.py again.")
    print("\nAll data is ready. Next: .venv/bin/python percentage-version/setup_data.py")


if __name__ == "__main__":
    main()
