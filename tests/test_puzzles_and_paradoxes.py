"""Run every worked example on the Puzzles and paradoxes docs page and check its answers.

Each `###` section of `docs/puzzles-and-paradoxes.md` is one problem: a heading, a
reference link, a paragraph and one Python code block. These tests run each code
block exactly as written on the page, in a fresh namespace, and compare the
variables it defines against the known answers in `EXPECTED`.

To add a problem to the page, add its expected answers to `EXPECTED` too:
`test_every_problem_is_checked` fails until you do.
"""

import re
from math import comb, exp, prod
from pathlib import Path
from typing import Any

import pytest

from distribution_algebra.config import Config

PAGE = Path(__file__).resolve().parent.parent / "docs" / "puzzles-and-paradoxes.md"

# Sampled answers use the library's default sample size, so allow a few
# standard errors. Exact answers get a float tolerance.
EXACT = 1e-9
SAMPLED = 0.01

# Problem heading -> {variable defined by the code block: (expected value, tolerance)}.
EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "Monty Hall problem": {
        "p_stay": (1 / 3, EXACT),
        "p_switch": (2 / 3, SAMPLED),
    },
    "de Méré's dice bets": {
        "p_first_bet": (1 - (5 / 6) ** 4, EXACT),
        "p_second_bet": (1 - (35 / 36) ** 24, EXACT),
    },
    "Problem of points": {
        "share_a": (11 / 16, EXACT),
        "share_b": (5 / 16, EXACT),
    },
    "Birthday problem": {
        "p_no_match": (exp(-comb(23, 2) / 365), EXACT),
        "p_match": (1 - exp(-comb(23, 2) / 365), EXACT),
        "p_match_exact": (1 - prod((365 - i) / 365 for i in range(23)), EXACT),
    },
    "Two-child paradox": {
        "p_two_given_at_least_one": (1 / 3, EXACT),
        "p_two_given_older_is_boy": (1 / 2, EXACT),
    },
}


def _problems() -> dict[str, str]:
    """Return each `###` problem section of the page, keyed by its heading."""
    sections = re.split(r"^### (.+)$", PAGE.read_text(), flags=re.MULTILINE)
    # re.split gives [preamble, heading1, body1, heading2, body2, ...]. A body
    # runs until the next `##` group heading, if any.
    return {
        heading.strip(): re.split(r"^## ", body, flags=re.MULTILINE)[0]
        for heading, body in zip(sections[1::2], sections[2::2], strict=True)
    }


PROBLEMS = _problems()


def _code_blocks(body: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```$", body, flags=re.MULTILINE | re.DOTALL)


def test_every_problem_is_checked() -> None:
    assert PROBLEMS, f"No problems found in {PAGE}."
    assert set(PROBLEMS) == set(EXPECTED)


@pytest.mark.parametrize("heading", sorted(PROBLEMS))
def test_problem_follows_page_format(heading: str) -> None:
    body = PROBLEMS[heading]
    first_line = body.strip().splitlines()[0]
    assert re.fullmatch(r"Reference: \[.+\]\(https://\S+\)", first_line), (
        f"{heading!r} should start with a 'Reference: [title](https://...)' line."
    )
    assert len(_code_blocks(body)) == 1, f"{heading!r} should have one python code block."


@pytest.mark.parametrize("heading", sorted(EXPECTED))
def test_problem_code_gives_known_answer(heading: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Run with the default sample size a reader gets, whatever other tests set.
    monkeypatch.setattr(Config, "sample_size", 100_000)
    (code,) = _code_blocks(PROBLEMS[heading])
    namespace: dict[str, Any] = {}
    exec(compile(code, f"{PAGE.name}: {heading}", "exec"), namespace)  # noqa: S102
    for name, (expected, tolerance) in EXPECTED[heading].items():
        assert float(namespace[name]) == pytest.approx(expected, abs=tolerance), name

