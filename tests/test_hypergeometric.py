"""Exact rules, summary statistics and fallbacks of the Hypergeometric distribution."""

from collections.abc import Iterator
from math import comb
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Categorical,
    Hypergeometric,
    Mixture,
    P,
    maximum,
    minimum,
    random_sum,
)
from distribution_algebra import (
    given as condition,
)
from distribution_algebra.config import config_context
from distribution_algebra.distribution import VectorizedDistribution

SEED = 20261226

ACES = Hypergeometric(population=52, successes=4, draws=5)


@st.composite
def urns(draw: st.DrawFn) -> Hypergeometric:
    population = draw(st.integers(min_value=1, max_value=30))
    successes = draw(st.integers(min_value=0, max_value=population))
    draws = draw(st.integers(min_value=0, max_value=population))
    return Hypergeometric(population=population, successes=successes, draws=draws)


def law(x: Hypergeometric) -> dict[int, float]:
    # Counted from binomial coefficients, independently of scipy.
    total = comb(x.population, x.draws)
    return {
        k: comb(x.successes, k) * comb(x.population - x.successes, x.draws - k) / total
        for k in range(x.draws + 1)
        if comb(x.successes, k) * comb(x.population - x.successes, x.draws - k)
    }


def pairs(x: dict[int, float], y: dict[int, float], op: Any) -> dict[int, float]:
    result: dict[int, float] = {}
    for a, p in x.items():
        for b, q in y.items():
            result[op(a, b)] = result.get(op(a, b), 0.0) + p * q
    return result


def assert_law(result: Any, expected: dict[int, float]) -> None:
    assert isinstance(result, Categorical)
    found = dict(result.pmf)
    for k in found.keys() | expected.keys():
        assert found.get(k, 0.0) == pytest.approx(expected.get(k, 0.0), abs=1e-9)


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED, sample_size=100_000):
        yield


@pytest.mark.parametrize(
    ("population", "successes", "draws"),
    [(0, 0, 0), (-1, 0, 0), (5, -1, 2), (5, 2, -1), (5, 6, 2), (5, 2, 6)],
)
def test_impossible_urns_are_refused(population: int, successes: int, draws: int) -> None:
    with pytest.raises(ValueError, match="population|successes|draws"):
        Hypergeometric(population=population, successes=successes, draws=draws)


@given(urns())
@example(Hypergeometric(population=1, successes=1, draws=1))
def test_statistics_match_the_counted_law(x: Hypergeometric) -> None:
    p = law(x)
    mean = sum(k * q for k, q in p.items())
    assert x.mean == pytest.approx(mean)
    assert x.var == pytest.approx(sum((k - mean) ** 2 * q for k, q in p.items()), abs=1e-9)
    assert p[x.mode] == pytest.approx(max(p.values()))
    assert (x.support[0], x.support[1]) == (min(p), max(p))


@given(urns(), st.floats(min_value=-2.0, max_value=32.0))
@example(ACES, 0.5)
def test_cdf_between_whole_numbers(x: Hypergeometric, t: float) -> None:
    below = sum(p for k, p in law(x).items() if k <= t)
    assert float(x.cdf(t)) == pytest.approx(below, abs=1e-9)
    assert float(P(x > t)) == pytest.approx(1 - below, abs=1e-9)


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(urns(), urns(), st.integers(min_value=-5, max_value=5))
def test_arithmetic_lists_every_pair(x: Hypergeometric, y: Hypergeometric, c: int) -> None:
    assert_law(x + y, pairs(law(x), law(y), lambda a, b: a + b))
    assert_law(x - y, pairs(law(x), law(y), lambda a, b: a - b))
    assert_law(x * y, pairs(law(x), law(y), lambda a, b: a * b))
    assert_law(maximum(x, y), pairs(law(x), law(y), max))
    assert_law(minimum(x, y), pairs(law(x), law(y), min))
    assert_law(-x, {-k: p for k, p in law(x).items()})
    if c:  # Adding 0 returns `x` itself.
        assert_law(x + c, {k + c: p for k, p in law(x).items()})
        assert_law(c - x, {c - k: p for k, p in law(x).items()})


def test_mixes_with_categorical_on_either_side() -> None:
    coin = Categorical({0: 0.5, 1: 0.5})
    flip = {0: 0.5, 1: 0.5}
    assert_law(coin + ACES, pairs(flip, law(ACES), lambda a, b: a + b))
    assert_law(ACES * coin, pairs(law(ACES), flip, lambda a, b: a * b))
    assert_law(maximum(coin, ACES), pairs(flip, law(ACES), max))
    assert_law(minimum(ACES, 1), pairs(law(ACES), {1: 1.0}, min))


def test_absolute_value_and_reuse() -> None:
    assert abs(ACES) is ACES
    assert_law(ACES + ACES, {2 * k: p for k, p in law(ACES).items()})


def test_conditioning_and_mixtures_are_exact() -> None:
    other = Hypergeometric(population=10, successes=3, draws=2)
    total = ACES + other
    joint = {
        (a, b): p * q for a, p in law(ACES).items() for b, q in law(other).items() if a + b >= 2
    }
    mass = sum(joint.values())
    expected: dict[int, float] = {}
    for (a, _), p in joint.items():
        expected[a] = expected.get(a, 0.0) + p / mass
    assert_law(condition(ACES, total >= 2), expected)
    mixed = Mixture([ACES, other], [0.5, 0.5]) + 1
    assert P(mixed <= 1) == pytest.approx((law(ACES)[0] + law(other)[0]) / 2)


def test_random_sum_of_hypergeometric_terms_is_exact() -> None:
    term = Hypergeometric(population=4, successes=2, draws=2)
    twice = pairs(law(term), law(term), lambda a, b: a + b)
    expected = {k: 0.5 * p for k, p in twice.items()}
    expected[0] += 0.5
    assert_law(random_sum(count=Categorical({0: 0.5, 2: 0.5}), summand=term), expected)


@pytest.mark.parametrize(
    "result",
    [
        lambda big: big + 1,
        lambda big: big - 1,
        lambda big: big * 2,
        lambda big: -big,
        lambda big: maximum(big, 3),
        lambda big: random_sum(count=Categorical({1: 1.0}), summand=big),
    ],
)
def test_too_many_counts_to_list_are_sampled(result: Any) -> None:
    big = Hypergeometric(population=4_000_000, successes=2_000_000, draws=2_000_000)
    with config_context(sample_size=1_000):
        assert isinstance(result(big), VectorizedDistribution)


def test_other_operations_are_sampled() -> None:
    for result in (ACES + 0.5, ACES * ACES, ACES / 2):
        assert isinstance(result, VectorizedDistribution)
    assert np.asarray((ACES + 0.5).sample).min() == 0.5
