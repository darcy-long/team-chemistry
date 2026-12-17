# Experiments

What was tried to decide the recipes. The results and reasoning are in [`DECISIONS.md`](DECISIONS.md). Nothing here changes
`buckets.py`, the pages, `RECIPES.md` or the final model.

```bash
.venv/bin/python percentage-version/experiments/experiment.py                    # start + each change, all play types
.venv/bin/python percentage-version/experiments/experiment.py --kind 3rd_on_fly  # every number for one play type
.venv/bin/python percentage-version/experiments/experiment.py combos             # best 2-3 changes combined
.venv/bin/python percentage-version/experiments/experiment.py tune               # cut points one at a time, without 2025
.venv/bin/python percentage-version/experiments/experiment.py holdout            # choose without 2025, score on 2025
.venv/bin/python percentage-version/experiments/experiment.py final             # the final recipes on 2025, once
.venv/bin/python percentage-version/experiments/experiment.py reliability        # do scores repeat the next season
```

To try an idea, edit `src/bucket_model/recipes.py` (the recipes, `CHANGES` and the `tune` options).
