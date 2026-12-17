"""Tests for the affordability notebook and the data files it reads."""

import importlib.util
import re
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
    assert 0 < defs["match_share"] < 1
    hud_shares = defs["hud_shares"]
    assert len(hud_shares) == 24
    assert hud_shares.share.between(0, 1).all()
    for _, rows in hud_shares.groupby("ami_share"):
        assert rows.sort_values("persons").share.is_monotonic_increasing
    for _, rows in hud_shares.groupby("persons"):
        assert rows.sort_values("ami_share").share.is_monotonic_increasing
    # A larger share of households can only afford a lower rent.
    rents = defs["affordable_rents"]
    assert all(a >= b for a, b in zip(rents, rents[1:], strict=False))
    # Half of households earn at least the median, so half can afford its rent.
    share = defs["shares"].index(0.5)
    median_rent = defs["income"].median * defs["threshold"].value / 12
    assert isclose(rents[share], median_rent, rel_tol=1e-6)


def test_snippets_shown_to_readers_are_the_code_that_runs() -> None:
    """Each code snippet in the notebook's text is copied from a cell that runs."""
    source = (NOTEBOOKS / "affordability.py").read_text()
    snippets = re.findall(r"^    ```python\n(.*?)^    ```", source, flags=re.DOTALL | re.MULTILINE)
    assert snippets
    for snippet in snippets:
        assert source.count(snippet) >= 2, snippet
