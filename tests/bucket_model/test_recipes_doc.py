"""RECIPES.md must show the recipes that are in the code."""

from pathlib import Path

from bucket_model.recipes_doc import update

DOC = Path(__file__).resolve().parents[2] / "percentage-version" / "RECIPES.md"


def test_the_recipe_lists_and_table_in_recipes_md_match_the_code():
    text = DOC.read_text()
    assert update(text) == text, "RECIPES.md is out of date: run run_model.py recipes --write"
