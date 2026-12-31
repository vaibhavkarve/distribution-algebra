"""Check the "Which distribution?" docs page covers every distribution and is right.

Each `##` section of `docs/which-distribution.md` (other than "At a glance")
describes one distribution class: a plot, its typical quantities, what to keep
in mind, and one Python code block. These tests check that every distribution
the library exports has a section and a plot, then run each code block as
written and compare its variables against values computed independently with
scipy. A key in `EXPECTED` is a Python expression evaluated in the block's
namespace.
"""

import re
from math import exp, log, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

import distribution_algebra
from distribution_algebra.config import config_context
from distribution_algebra.distribution import UnivariateDistribution

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGE = DOCS / "which-distribution.md"

EXACT = 1e-9
SAMPLED = 0.01  # Relative, for answers computed from a sample.


def _repair_next_year() -> Any:
    """Cost * inflation: the product of two Lognormals, via their log-moments."""

    def log_moments(mean: float, var: float) -> tuple[float, float]:
        s2 = log(1 + var / mean**2)
        return log(mean) - s2 / 2, s2

    m1, v1 = log_moments(2_000, 1_500**2)
    m2, v2 = log_moments(1.10, 0.05**2)
    return stats.lognorm(s=sqrt(v1 + v2), scale=exp(m1 + m2))


_AVERAGE = stats.norm(loc=70, scale=sqrt(0.125))
_REPAIR = _repair_next_year()
_WAIT = stats.expon(scale=10)
_GAMMA = stats.gamma(a=3, scale=2)
_SQUARED_DISTANCE = stats.chi2(df=3)
_RATE = stats.beta(13, 189)
_VARIANCE = stats.invgamma(5, scale=2)
_TRIP = stats.uniform(loc=25, scale=12)
_SPOT = stats.cauchy(loc=0, scale=2)

# The number redeveloped: the three groups' Binomial pmfs, convolved.
_REDEVELOPED = np.convolve(
    np.convolve(stats.binom(10, 0.05).pmf(range(11)), stats.binom(8, 0.2).pmf(range(9))),
    stats.binom(5, 0.5).pmf(range(6)),
)

EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "Normal": {
        "low": (_AVERAGE.ppf(0.025), EXACT),
        "high": (_AVERAGE.ppf(0.975), EXACT),
    },
    "Cauchy": {
        "middle[0]": (_SPOT.ppf(0.25), EXACT),
        "middle[1]": (_SPOT.ppf(0.75), EXACT),
        "far": (_SPOT.sf(20), EXACT),
        # Exact, not sampled: the average is the same Cauchy as one spot.
        "average == Cauchy(loc=0, scale=2)": (1, EXACT),
    },
    "Laplace": {
        "either_way[0]": (stats.laplace(scale=4).ppf(0.05), EXACT),
        "either_way[1]": (stats.laplace(scale=4).ppf(0.95), EXACT),
        "much_slower": (stats.laplace(scale=4).sf(8), EXACT),
    },
    "StudentT": {
        "multiplier": (stats.t(4).ppf(0.975), EXACT),
        "low": (170 + 3 * stats.t(4).ppf(0.025), EXACT),
        "high": (170 + 3 * stats.t(4).ppf(0.975), EXACT),
        # Exact, not sampled: the ratio is the StudentT itself.
        "error == StudentT(df=4)": (1, EXACT),
    },
    "Binomial": {"p_reject": (stats.binom(20, 0.15).sf(5), EXACT)},
    "Hypergeometric": {
        "average": (3.25, EXACT),
        "long_suit": (stats.hypergeom(52, 13, 13).sf(5), EXACT),
    },
    "PoissonBinomial": {
        "average": (4.6, EXACT),
        "at_least_eight": (_REDEVELOPED[8:].sum(), EXACT),
        "type(redeveloped).__name__ == 'PoissonBinomial'": (1, EXACT),
    },
    "Categorical": {"p_far": (1 / 6, EXACT), "average_roll": (4.5, EXACT)},
    "Poisson": {"staffing": (stats.poisson(6).ppf(0.9), EXACT)},
    "Geometric": {
        "average": (0.25, EXACT),
        "retries": (stats.nbinom(1, 0.8).ppf(0.999), EXACT),
    },
    "NegativeBinomial": {
        "average": (20, EXACT),
        "bad_case": (stats.nbinom(5, 0.2).ppf(0.95), EXACT),
        # Exact, not sampled: same p, so the sum stays Negative Binomial.
        "type(missed).__name__ == 'NegativeBinomial'": (1, EXACT),
    },
    "Lognormal": {
        "typical": (_REPAIR.median(), 1e-6),
        "average": (_REPAIR.mean(), 1e-6),
        "bad_case": (_REPAIR.ppf(0.95), 1e-6),
    },
    "Pareto": {
        "average": (stats.pareto(2.5, scale=10).mean(), EXACT),
        "typical": (stats.pareto(2.5, scale=10).median(), EXACT),
        "huge": (stats.pareto(2.5, scale=10).sf(100), EXACT),
    },
    "Exponential": {
        "average": (_WAIT.mean(), EXACT),
        "typical": (_WAIT.median(), EXACT),
        "long_wait": (_WAIT.ppf(0.95), EXACT),
    },
    "Gamma": {
        "average": (_GAMMA.mean(), EXACT),
        "slow": (_GAMMA.ppf(0.95), EXACT),
    },
    "InverseGamma": {
        "average": (_VARIANCE.mean(), EXACT),
        "high": (_VARIANCE.ppf(0.95), EXACT),
        "noisy": (_VARIANCE.sf(1), EXACT),
    },
    "Weibull": {
        "average": (stats.weibull_min(2, scale=10 / sqrt(2)).mean(), EXACT),
        "early": (stats.weibull_min(2, scale=10 / sqrt(2)).cdf(2), EXACT),
    },
    "Rayleigh": {
        "average": (stats.rayleigh(scale=2).mean(), EXACT),
        "inside": (stats.rayleigh(scale=2).cdf(3), EXACT),
    },
    "Lomax": {
        "average": (2, EXACT),
        "typical": (stats.lomax(3, scale=4).median(), EXACT),
        "long_job": (stats.lomax(3, scale=4).sf(8), EXACT),
    },
    "ChiSquared": {
        "average": (_SQUARED_DISTANCE.mean(), EXACT),
        "cutoff": (_SQUARED_DISTANCE.ppf(0.99), EXACT),
        # Exact, not sampled: the squares and their sum stay Chi-squared.
        "type(squared_distance).__name__ == 'ChiSquared'": (1, EXACT),
    },
    "Beta": {
        "best_guess": (_RATE.mean(), EXACT),
        "low": (_RATE.ppf(0.025), EXACT),
        "high": (_RATE.ppf(0.975), EXACT),
    },
    "Uniform": {
        "average": (_TRIP.mean(), EXACT),
        "on_time": (_TRIP.ppf(0.9), EXACT),
    },
    "IrwinHall": {
        "average": (45, EXACT),
        "on_time": (stats.irwinhall(3, loc=30, scale=10).ppf(0.95), EXACT),
        "type(trip).__name__ == 'IrwinHall'": (1, EXACT),
    },
    "Beta4": {
        # Means add, even when the sum itself is sampled.
        "average": (3 + 7 * 2 / 6 + 5 + 10 * 2 / 5, SAMPLED),
    },
}


def _sections() -> dict[str, str]:
    """Return each `##` section of the page, keyed by its heading."""
    parts = re.split(r"^## (.+)$", PAGE.read_text(), flags=re.MULTILINE)
    return {h.strip(): body for h, body in zip(parts[1::2], parts[2::2], strict=True)}


SECTIONS = {k: v for k, v in _sections().items() if k != "At a glance"}


def _code_blocks(body: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```$", body, flags=re.MULTILINE | re.DOTALL)


def test_every_distribution_has_a_section() -> None:
    exported = {
        name
        for name in distribution_algebra.__all__
        if isinstance(cls := getattr(distribution_algebra, name), type)
        and issubclass(cls, UnivariateDistribution)
        and cls is not UnivariateDistribution
        # Truncated and Mixture build on other distributions rather than being one to choose.
        and cls is not distribution_algebra.Truncated
        and cls is not distribution_algebra.Mixture
    }
    # Exponential, Geometric, Rayleigh and Lomax return a Gamma, a NegativeBinomial, a
    # Weibull and a Pareto rather than being classes, but readers still choose them by name.
    assert exported | {"Exponential", "Geometric", "Rayleigh", "Lomax"} == set(SECTIONS)


def test_every_section_is_checked() -> None:
    assert set(SECTIONS) == set(EXPECTED)


@pytest.mark.parametrize("heading", sorted(SECTIONS))
def test_section_follows_page_format(heading: str) -> None:
    body = SECTIONS[heading]
    images = re.findall(r"!\[[^\]]*\]\((\S+?)\)", body)
    assert len(images) == 1, f"{heading!r} should have one plot."
    assert (DOCS / images[0]).is_file(), f"{images[0]} is missing: run `just distribution-plots`."
    assert "**Typical quantities.**" in body
    assert "**Keep in mind.**" in body
    assert len(_code_blocks(body)) == 1, f"{heading!r} should have one python code block."


@pytest.mark.parametrize("heading", sorted(EXPECTED))
@config_context()  # The page's code calls `seed`; keep that from reaching other tests.
def test_section_code_gives_known_answer(heading: str) -> None:
    (code,) = _code_blocks(SECTIONS[heading])
    namespace: dict[str, Any] = {}
    exec(compile(code, f"{PAGE.name}: {heading}", "exec"), namespace)  # noqa: S102
    for expression, (expected, tolerance) in EXPECTED[heading].items():
        value = float(eval(expression, namespace))  # noqa: S307
        assert value == pytest.approx(expected, rel=tolerance), expression
