"""Run every worked example on the Puzzles and paradoxes docs page and check its answers.

Each `###` section of `docs/puzzles-and-paradoxes.md` is one problem: a heading, a
reference link, a paragraph and one Python code block. These tests run each code
block exactly as written on the page, in a fresh namespace, and compare the
variables it defines against the known answers in `EXPECTED`. A key there is
a Python expression evaluated in that namespace, such as `spread[100]`.

To add a problem to the page, add its expected answers to `EXPECTED` too:
`test_every_problem_is_checked` fails until you do.
"""

import re
from math import comb, exp, log, pi, prod, sqrt, tan
from pathlib import Path
from typing import Any

import pytest
from scipy import integrate, stats

from distribution_algebra.config import config_context

PAGE = Path(__file__).resolve().parent.parent / "docs" / "puzzles-and-paradoxes.md"

# Sampled answers use the library's default sample size, so allow a few
# standard errors. Exact answers get a float tolerance.
EXACT = 1e-9
SAMPLED = 0.01
EXACT_ISH = 1e-6  # Tolerances above this belong to sampled answers.



def _lognormal_median(mean: float, var: float) -> float:
    return mean / sqrt(1 + var / mean**2)


def _lognormal_mean_of_reciprocal(mean: float, var: float) -> float:
    return (1 + var / mean**2) / mean


def _mean_ppv() -> float:
    """E[1 / (1 + c (1/p - 1))] for p ~ Beta(2, 198), by numerical integration."""
    c = 0.05 / 0.99
    prior = stats.beta(2, 198)
    value, _ = integrate.quad(lambda p: prior.pdf(p) / (1 + c * (1 / p - 1)), 0, 1)
    return value


def _mean_hours_beta4_speed() -> float:
    """E[60 / S] for S ~ Beta(2, 2) scaled to [30, 90], by numerical integration."""
    speed = stats.beta(2, 2, loc=30, scale=60)
    value, _ = integrate.quad(lambda s: speed.pdf(s) * 60 / s, 30, 90)
    return value


# Problem heading -> {expression in the code block's namespace: (expected, tolerance)}.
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
    "Boy born on a Tuesday": {"p_both_boys": (13 / 27, EXACT)},
    "Positive test for a rare condition": {
        "p_sick_given_positive": (0.009 / (0.009 + 0.0495), EXACT)
    },
    "Regression to the mean": {
        "skill_after_130.mean": (100 + 225 / 325 * 30, EXACT),
        "skill_after_130.var": (225 * 100 / 325, EXACT),
        "expected_retest": (100 + 225 / 325 * 30, EXACT),
    },
    "Berkson's paradox": {"before": (0, EXACT), "after": (-1 / (pi - 1), SAMPLED)},
    "Lighthouse problem": {
        "p_near": (0.5, SAMPLED),
        "p_near_exact": (0.5, EXACT),
        "p_average_near": (0.5, EXACT),
    },
    "Coupon collector's problem": {
        "average": (6 * sum(1 / k for k in range(1, 7)), EXACT),
        "last_face": (6, EXACT),
        # P(T > n) by inclusion-exclusion over the faces not yet seen after n rolls.
        "p_more_than_18": (
            sum((-1) ** (j + 1) * comb(6, j) * (1 - j / 6) ** 18 for j in range(1, 6)),
            SAMPLED,
        ),
    },
    "Buffon's needle": {
        "p_cross": (2 / pi, SAMPLED),
        "pi_estimate": (pi, 0.03),
    },
    "Broken stick": {
        "p_triangle": (1 / 4, SAMPLED),
        "mean_longest": (11 / 18, SAMPLED),
    },
    "Distance between two random points": {
        "mean": (1 / 3, SAMPLED),
        "median": (1 - 1 / sqrt(2), SAMPLED),
    },
    # Sums and limits.
    "Central limit theorem": {
        "mean": (0, EXACT),
        "var": (1, EXACT),
        "upper": (stats.irwinhall(12, loc=-6).ppf(0.975), EXACT),
        "normal_upper": (1.959964, 1e-6),
        "gap": (0.0023359253, EXACT),
    },
    "Brownian motion as the limit of small steps": {
        "var": (1, 0.02),
        "upper": (1.959964, 0.05),
        "normal_upper": (1.959964, 1e-6),
    },
    "Why sample variance divides by $n - 1$": {
        "divided_by_n": (9 * 4 / 5, 0.05),
        "divided_by_n_minus_1": (9, 0.05),
        "upper": (stats.chi2.ppf(0.95, 4), 0.15),
        "chi_squared_upper": (stats.chi2.ppf(0.95, 4), EXACT),
    },
    # Surprising results.
    "Fermi estimate": {
        "typical": (
            _lognormal_median(3e6, 1e6**2)
            / 2
            * _lognormal_median(0.05, 0.02**2)
            / _lognormal_median(1000, 250**2),
            1e-6,
        ),
        "average": (3e6 / 2 * 0.05 * _lognormal_mean_of_reciprocal(1000, 250**2), 1e-6),
    },
    "Jensen's inequality": {
        "naive_hours": (1, EXACT),
        "skewed_hours": (60 * _lognormal_mean_of_reciprocal(60, 20**2), EXACT),
        "bounded_hours": (_mean_hours_beta4_speed(), SAMPLED),
    },
    "Memorylessness": {
        "remaining_mean": (10, EXACT),
        "remaining_var": (100, 1e-6),
        "p_long_after_15": (exp(-1), EXACT),
        "p_long_fresh": (exp(-1), EXACT),
    },
    "Volatility drag": {
        "average": (1.05**20, 0.15),  # Long-tailed, so a looser tolerance.
        "typical": (0.9**10, EXACT),
        "average_rate": (0.05, 0.003),
        "typical_rate": (sqrt(1.5 * 0.6) - 1, EXACT),
    },
    "Base-rate fallacy with uncertain prevalence": {
        "average": (_mean_ppv(), SAMPLED),
    },
    "Inspection paradox": {
        "landed_gap": (20, EXACT),
        "wait": (10, EXACT),
        "memoryless_wait": (10, EXACT),
        "regular_landed_gap": (12.5, EXACT),
        "regular_wait": (6.25, EXACT),
    },
    "Ratio of Normals is heavy-tailed": {
        "upper_quartile": (tan(pi * 0.25), EXACT),  # Cauchy quantiles.
        "upper_tail": (tan(pi * 0.45), EXACT),
        "average_upper_tail": (tan(pi * 0.45), EXACT),
    },
    "Back at the start after $n$ steps": {
        "p_back": (comb(100, 50) / 2**100, EXACT),
        "approx": (1 / sqrt(pi * 50), EXACT),
    },
    "How far a random walk gets": {
        # E|2U - n| for U ~ Binomial(n, 1/2) and even n is n C(n, n/2) / 2^n.
        "drift": (0, 0.05),
        "distance": (100 * comb(100, 50) / 2**100, SAMPLED),
        "limit": (sqrt(2 * 100 / pi), EXACT),
    },
    "Catastrophic cancellation": {
        "library_var": (1, 0.02),
        "exact_var": (1, EXACT),
        "abs(naive_var - 1) > 10": (1, 0),  # The naive formula is far off.
    },
    "Rounding errors grow like $\\sqrt{n}$": {
        "worst_case": (50, EXACT),
        "typical": (sqrt(100 / 12), EXACT),
    },
    # Coins.
    "Is this coin fair?": {
        "p_value": (2 * stats.binom.sf(59, 100, 0.5), EXACT),
    },
    "Fair coin from a biased coin": {
        "bias_of_output": (0, SAMPLED),
        "p_keep": (2 * 0.3 * 0.7, EXACT),
        "flips_per_bit": (1 / (0.3 * 0.7), EXACT),
    },
    "Kelly criterion": {
        "best": (0.2, EXACT),
        "kelly_growth": (0.6 * log(1.2) + 0.4 * log(0.8), 0.003),
        "half_growth": (0.6 * log(1.5) + 0.4 * log(0.5), 0.005),
    },
    "Highest of several dice": {
        "p_single": (0.3, EXACT),
        "p_advantage": (1 - (14 / 20) ** 2, EXACT),
        "mean_advantage": (13.825, EXACT),
        "mean_disadvantage": (7.175, EXACT),
    },
    "Efron's dice": {
        "a_beats_b": (2 / 3, EXACT),
        "b_beats_c": (2 / 3, EXACT),
        "c_beats_d": (2 / 3, EXACT),
        "d_beats_a": (2 / 3, EXACT),
        "mean_gap": (1 / 3, EXACT),
    },
    "Sicherman dice": {
        "same_totals": (1, EXACT),
        "mean_sicherman": (7, EXACT),
    },
    "Bertrand's box paradox": {"p_other_gold": (2 / 3, EXACT)},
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
def test_sampled_problem_seeds_its_code(heading: str) -> None:
    """A block with a sampled answer must seed, so the page's numbers don't flake."""
    if all(tolerance <= EXACT_ISH for _, tolerance in EXPECTED[heading].values()):
        return
    (code,) = _code_blocks(PROBLEMS[heading])
    assert "seed(" in code, f"{heading!r} has sampled answers but never calls seed."


@pytest.mark.parametrize("heading", sorted(EXPECTED))
@config_context()  # The page's code calls `seed`; keep that from reaching other tests.
def test_problem_code_gives_known_answer(heading: str) -> None:
    (code,) = _code_blocks(PROBLEMS[heading])
    namespace: dict[str, Any] = {}
    exec(compile(code, f"{PAGE.name}: {heading}", "exec"), namespace)  # noqa: S102
    for expression, (expected, tolerance) in EXPECTED[heading].items():
        value = float(eval(expression, namespace))  # noqa: S307
        assert value == pytest.approx(expected, abs=tolerance), expression

