# Archive (Earlier Work)

Earlier standalone tracks kept for reference and reproducibility, separate from the active bucket-model Extra Bases Taken project (`src/bucket_model/` + `percentage-version/`):

- **`extra_bases_smooth/`**: Earlier Extra Bases Taken stat using gradient-boosted trees (`smooth_model.py`), RE24/flat run values, Baseball Savant leaderboard comparisons, and the exploratory `arm_strength_test.py`. See [`extra_bases_smooth/README.md`](extra_bases_smooth/README.md).
- **`hustle_index/`**: Earlier composite Hustle Index combining legacy Retrosheet Extra Bases Taken (`extra_bases.py`) and Defensive Effort Gap (`deg.py`), plus `compare_to_winning.py`.

All active code in `src/bucket_model/` and `percentage-version/` imports shared data conditioning from `src/data_processing/` only and has no dependency on `src/archive/`.
