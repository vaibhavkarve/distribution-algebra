"""Tests for the affordability notebook and the data files it reads."""

import importlib.util
from math import isclose
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
DATA = NOTEBOOKS / "public"


@pytest.fixture(scope="module")
def notebook() -> ModuleType:
    """Load `notebooks/affordability.py` as a module, without running it."""
    spec = importlib.util.spec_from_file_location("affordability", NOTEBOOKS / "affordability.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_brackets_touch_and_add_up_to_the_household_count() -> None:
    """Each geography's income brackets touch, and their counts match the Census total."""
    brackets = pd.read_csv(DATA / "brackets.csv")
    medians = pd.read_csv(DATA / "medians.csv").set_index("geography")
    for (geography, kind), rows in brackets.groupby(["geography", "kind"]):
        rows = rows.sort_values("lower")
        assert rows.lower.iloc[0] == 0
        assert rows.upper.iloc[:-1].tolist() == rows.lower.iloc[1:].tolist()
        assert pd.isna(rows.upper.iloc[-1])
        if kind == "income":
            assert rows.households.sum() == medians.households[geography]


def test_hud_limits_rise_with_household_size_and_share() -> None:
    """A bigger household, or a higher share of the AMI, has a higher income limit."""
    hud = pd.read_csv(DATA / "hud_limits.csv")
    for _, rows in hud.groupby("ami_share"):
        assert rows.sort_values("persons").limit.is_monotonic_increasing
    for _, rows in hud.groupby("persons"):
        assert rows.sort_values("ami_share").limit.is_monotonic_increasing


def test_notebook_runs_end_to_end(notebook: ModuleType) -> None:
    """Run every cell with the default controls and check the answers are sensible."""
    _, defs = notebook.app.run()
    assert 0 < defs["can_afford"] < 1
    assert 0 < defs["under_band"] < 1
    assert 0 < defs["match_share"] < 1
    # The rent that half of households can afford needs the median income.
    assert defs["affordable_rent"] > 0
    assert isclose(defs["income"].cdf(defs["income_needed"]), 1 - defs["share"].value, rel_tol=1e-6)
