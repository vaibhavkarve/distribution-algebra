"""Tests for the Census and HUD tables behind the affordability docs page."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "affordability"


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
