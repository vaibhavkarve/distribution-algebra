"""Guard against API reference pages that render empty.

The docs site renders each module with mkdocstrings, which only shows objects
that have a docstring. A module with no docstrings at all becomes a blank page.
This loads each module with griffe, the same static loader mkdocstrings uses.
"""

import re
from pathlib import Path

import griffe
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULES = sorted(
    match
    for page in (ROOT / "docs").glob("*.md")
    for match in re.findall(r"^::: (\S+)$", page.read_text(), flags=re.MULTILINE)
)


def _has_docstring(obj: griffe.Object | griffe.Alias) -> bool:
    if obj.is_alias:
        return False  # Imported names are not rendered on this page.
    if obj.docstring is not None and obj.docstring.value.strip():
        return True
    return any(
        _has_docstring(member)
        for name, member in obj.members.items()
        if not re.match(r"^_[^_]", name)  # mkdocstrings' default filter.
    )


@pytest.mark.parametrize("name", MODULES)
def test_api_reference_page_is_not_empty(name: str) -> None:
    module = griffe.load(name, search_paths=[ROOT])
    assert _has_docstring(module), (
        f"{name} has no docstrings, so its API reference page would be empty."
    )
