"""The seasons the stat is built from. Every pull and build script reads this one list.

A newer season is NOT added here to test it: run percentage-version/test_new_season.py, which keeps it separate. Add a year
here only when you decide to fold it into the stat (then rebuild and update the quoted numbers)."""

SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]  # no 2020 (60 game season)
