#!/usr/bin/env python3
"""Pull the Census and HUD tables behind the affordability page.

Writes four small CSV files into `data/affordability/`:

- `brackets.csv`: households per income bracket (ACS B19001) and per gross-rent
  bracket (ACS B25063), for each geography.
- `medians.csv`: median household income (B19013) and median gross rent (B25064).
- `hud_limits.csv`: HUD income limits at 30%, 50% and 80% of the area median income.
- `sources.csv`: where each table came from, its vintage and the retrieval date.

Bracket edges are read from the Census variable labels, not typed in. Keys come
from the environment and are never written to disk: `CENSUS_API_KEY` (free, from
https://api.census.gov/data/key_signup.html) and `HUD_API_TOKEN` (free, from
https://www.huduser.gov/hudapi/public/register).

Run `just affordability-data` to refresh the files.
"""

import csv
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

ACS_YEAR = 2023
"""Last year of the ACS 5-year estimates to pull (2019-2023)."""

HUD_YEAR = 2025
"""HUD fiscal year of the income limits."""

HUD_AREA = "METRO14460MM1120"
"""HUD entity id of the Boston-Cambridge-Quincy, MA-NH HUD Metro FMR Area."""

OUT = Path(__file__).resolve().parent.parent / "data" / "affordability"
"""Folder the CSV files are written to."""

ACS = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
"""Base URL of the ACS 5-year API."""

# Geography name -> (`for` clause, `in` clause) of a Census API query.
GEOGRAPHIES: dict[str, tuple[str, str]] = {
    "Boston city": ("place:07000", "state:25"),
    "Suffolk County": ("county:025", "state:25"),
    "Middlesex County": ("county:017", "state:25"),
    "Norfolk County": ("county:021", "state:25"),
    "Essex County": ("county:009", "state:25"),
    "Plymouth County": ("county:023", "state:25"),
    "Massachusetts": ("state:25", ""),
}
"""The geographies pulled."""

INCOME_GROUP = ("B19001", 2, 17)
"""Table, first and last variable number of the household income brackets."""

RENT_GROUP = ("B25063", 3, 26)
"""Table, first and last variable number of the gross-rent brackets (with cash rent)."""


def get_json(url: str, headers: dict[str, str] | None = None) -> Any:
    """Return the parsed JSON body of a GET request."""
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return json.load(response)


def bracket_edges(table: str, first: int, last: int) -> list[tuple[str, float, float | None]]:
    """Return `(variable, lower, upper)` for each bracket, `upper` None for the open one.

    The edges are parsed from the Census variable labels, such as
    "Less than $10,000", "$10,000 to $14,999" and "$200,000 or more". A range
    "$a to $b" ends at $b + 1, so brackets are half-open and touch.
    """
    labels = get_json(f"{ACS}/groups/{table}.json")["variables"]
    out: list[tuple[str, float, float | None]] = []
    for number in range(first, last + 1):
        name = f"{table}_{number:03d}E"
        label = labels[name]["label"].split("!!")[-1]
        amounts = [float(a.replace(",", "")) for a in re.findall(r"\$([\d,]+)", label)]
        if label.startswith("Less than"):
            out.append((name, 0.0, amounts[0]))
        elif label.endswith("or more"):
            out.append((name, amounts[0], None))
        else:
            out.append((name, amounts[0], amounts[1] + 1))
    return out


def acs_query(variables: list[str], where: tuple[str, str]) -> dict[str, float]:
    """Return the requested ACS variables for one geography, as numbers."""
    params = {"get": ",".join(variables), "for": where[0], "key": os.environ["CENSUS_API_KEY"]}
    if where[1]:
        params["in"] = where[1]
    header, row = get_json(f"{ACS}?{urllib.parse.urlencode(params)}")
    return {k: float(v) for k, v in zip(header, row, strict=True) if k in variables}


def pull_acs() -> None:
    """Write `brackets.csv` and `medians.csv`."""
    incomes = bracket_edges(*INCOME_GROUP)
    rents = bracket_edges(*RENT_GROUP)
    medians = ["B19013_001E", "B25064_001E", "B19001_001E"]
    variables = [name for name, _, _ in incomes + rents] + medians
    bracket_rows: list[list[Any]] = []
    median_rows: list[list[Any]] = []
    for geography, where in GEOGRAPHIES.items():
        # The API takes at most 50 variables per call.
        values: dict[str, float] = {}
        for start in range(0, len(variables), 40):
            values |= acs_query(variables[start : start + 40], where)
        for kind, brackets in (("income", incomes), ("rent", rents)):
            for name, lower, upper in brackets:
                bracket_rows.append(
                    [geography, kind, lower, "" if upper is None else upper, values[name]]
                )
        median_rows.append(
            [geography, values["B19013_001E"], values["B25064_001E"], values["B19001_001E"]]
        )
    write("brackets.csv", ["geography", "kind", "lower", "upper", "households"], bracket_rows)
    write("medians.csv", ["geography", "income_median", "rent_median", "households"], median_rows)


def pull_hud() -> None:
    """Write `hud_limits.csv` from the HUD income-limits API."""
    url = f"https://www.huduser.gov/hudapi/public/il/data/{HUD_AREA}?year={HUD_YEAR}"
    headers = {"Authorization": f"Bearer {os.environ['HUD_API_TOKEN']}"}
    data = get_json(url, headers)["data"]
    rows: list[list[Any]] = []
    for group, share in (("extremely_low", 30), ("very_low", 50), ("low", 80)):
        for key, limit in data[group].items():
            rows.append([HUD_YEAR, data["area_name"], data["median_income"], share, key[-1], limit])
    write(
        "hud_limits.csv", ["year", "area", "median_income", "ami_share", "persons", "limit"], rows
    )


def write(name: str, header: list[str], rows: list[list[Any]]) -> None:
    """Write one CSV file into `data/affordability/`."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_sources() -> None:
    """Write `sources.csv`, naming each table, its vintage and the retrieval date."""
    today = date.today().isoformat()
    rows = [
        ["brackets.csv", f"ACS {ACS_YEAR - 4}-{ACS_YEAR} 5-year, B19001 and B25063", ACS, today],
        ["medians.csv", f"ACS {ACS_YEAR - 4}-{ACS_YEAR} 5-year, B19013 and B25064", ACS, today],
        [
            "hud_limits.csv",
            f"HUD income limits, fiscal year {HUD_YEAR}",
            "https://www.huduser.gov/hudapi/public/il",
            today,
        ],
    ]
    write("sources.csv", ["file", "vintage", "url", "retrieved"], rows)


if __name__ == "__main__":
    pull_acs()
    pull_hud()
    write_sources()
