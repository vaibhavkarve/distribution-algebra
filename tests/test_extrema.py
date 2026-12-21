#!/usr/bin/env python3
"""Tests for `minimum` and `maximum` of random variables."""

from collections.abc import Iterator
from math import isclose, pi, sqrt
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    Exponential,
    Gamma,
    Geometric,
    NegativeBinomial,
    Normal,
    P,
    PoissonBinomial,
    Uniform,
    VectorizedDistribution,
    maximum,
    minimum,
)
from distribution_algebra.config import config_context
from tests.conftest import (
    EVERY_NAMED,
    named_distributions,
    scales,
    shapes,
    trial_probabilities,
    with_every_named_distribution,
)

SEED = 84
SAMPLE_SIZE = 20_000
# Sampled probabilities are within this of the exact ones: 6 standard errors.
SAMPLED = 6 * 0.5 / SAMPLE_SIZE**0.5
# Sampling properties draw a fresh sample per example, so they run fewer examples.
sampled = settings(max_examples=max(10, settings().max_examples * 3 // 10))
unit_probabilities = st.floats(min_value=0.0, max_value=1.0)
success_probabilities = st.floats(min_value=1e-6, max_value=1.0)


@pytest.fixture(autouse=True)
def seeded() -> Iterator[None]:
    # Seeded, so sampled results are reproducible.
    with config_context(sample_size=SAMPLE_SIZE, rng=SEED):
        yield


def min_cdf(x: Any, y: Any, t: float) -> float:
    # P(min(X, Y) <= t) for independent X and Y.
    return 1 - (1 - float(x.cdf(t))) * (1 - float(y.cdf(t)))


def max_cdf(x: Any, y: Any, t: float) -> float:
    # P(max(X, Y) <= t) for independent X and Y.
    return float(x.cdf(t)) * float(y.cdf(t))


# Exact rules.


@given(scales, scales)
@example(rate1=1.0, rate2=0.5)
def test_minimum_of_exponentials_adds_the_rates(rate1: float, rate2: float) -> None:
    x, y = Exponential(rate=rate1), Exponential(rate=rate2)
    result = minimum(x, y)
    assert result.shape == 1
    assert isclose(1 / result.scale, rate1 + rate2, rel_tol=1e-12)
    t = float(result.median)
    assert isclose(float(result.cdf(t)), min_cdf(x, y, t), rel_tol=1e-9)


@given(success_probabilities, success_probabilities)
@example(p1=0.3, p2=0.6)
def test_minimum_of_geometrics_is_geometric(p1: float, p2: float) -> None:
    # A round fails only when both trials fail, with probability (1 - p1)(1 - p2).
    x, y = Geometric(p=p1), Geometric(p=p2)
    first = minimum(x, y)
    assert first == Geometric(p=1 - (1 - p1) * (1 - p2))
    for t in (0, 1, 5):
        assert isclose(float(first.cdf(t)), min_cdf(x, y, t), rel_tol=1e-9)


@given(unit_probabilities, unit_probabilities)
@example(p1=0.3, p2=0.6)
def test_minimum_and_maximum_of_bernoullis_are_and_and_or(p1: float, p2: float) -> None:
    x, y = Binomial(n=1, p=p1), Binomial(n=1, p=p2)
    both, either = minimum(x, y), maximum(x, y)
    assert both == Binomial(n=1, p=p1 * p2)
    assert either == Binomial(n=1, p=1 - (1 - p1) * (1 - p2))
    assert isclose(float(both.cdf(0)), min_cdf(x, y, 0), abs_tol=1e-12)
    assert isclose(float(either.cdf(0)), max_cdf(x, y, 0), abs_tol=1e-12)


@st.composite
def power_laws(draw: st.DrawFn, low: float, high: float, fixed: str) -> Any:
    # A Uniform on [low, high], or a Beta4 (a Beta on [0, 1]) whose `fixed` shape is 1.
    if draw(st.booleans()):
        return Uniform(low=low, high=high)
    k = draw(shapes)
    shape = {"alpha": 1.0, "beta": k} if fixed == "alpha" else {"alpha": k, "beta": 1.0}
    if (low, high) == (0.0, 1.0):
        return Beta(**shape)
    return Beta4(**shape, minimum=low, maximum=high)


intervals = st.one_of(
    st.just((0.0, 1.0)),
    st.tuples(
        st.floats(min_value=-1e3, max_value=1e3), st.floats(min_value=0.01, max_value=1e3)
    ).map(lambda pair: (pair[0], pair[0] + pair[1])),
)


@given(st.data(), intervals, st.floats(min_value=0.01, max_value=0.99))
def test_minimum_of_power_laws_on_one_interval_is_exact(
    data: st.DataObject, interval: tuple[float, float], share: float
) -> None:
    low, high = interval
    x = data.draw(power_laws(low, high, "alpha"))
    y = data.draw(power_laws(low, high, "alpha"))
    result = minimum(x, y)
    assert isinstance(result, Beta if interval == (0.0, 1.0) else Beta4)
    assert result.alpha == 1
    t = low + share * (high - low)
    assert isclose(float(result.cdf(t)), min_cdf(x, y, t), rel_tol=1e-6, abs_tol=1e-12)


@given(st.data(), intervals, st.floats(min_value=0.01, max_value=0.99))
def test_maximum_of_power_laws_on_one_interval_is_exact(
    data: st.DataObject, interval: tuple[float, float], share: float
) -> None:
    low, high = interval
    x = data.draw(power_laws(low, high, "beta"))
    y = data.draw(power_laws(low, high, "beta"))
    result = maximum(x, y)
    assert isinstance(result, Beta if interval == (0.0, 1.0) else Beta4)
    assert result.beta == 1
    t = low + share * (high - low)
    assert isclose(float(result.cdf(t)), max_cdf(x, y, t), rel_tol=1e-6, abs_tol=1e-12)


@given(st.integers(min_value=2, max_value=20))
@example(n=3)
def test_order_statistics_of_uniforms(n: int) -> None:
    unit = [Uniform(low=0, high=1) for _ in range(n)]
    assert minimum(*unit) == Beta(alpha=1, beta=n)
    assert maximum(*unit) == Beta(alpha=n, beta=1)
    wide = [Uniform(low=-2, high=5) for _ in range(n)]
    assert minimum(*wide) == Beta4(alpha=1, beta=n, minimum=-2, maximum=5)
    assert maximum(*wide) == Beta4(alpha=n, beta=1, minimum=-2, maximum=5)


@pytest.mark.parametrize(
    ("function", "x", "y", "expected"),
    [
        (minimum, Beta(alpha=1, beta=2), Uniform(low=0, high=1), Beta(alpha=1, beta=3)),
        (maximum, Uniform(low=0, high=1), Beta(alpha=2.5, beta=1), Beta(alpha=3.5, beta=1)),
        (
            minimum,
            Beta4(alpha=1, beta=2, minimum=-1, maximum=4),
            Beta4(alpha=1, beta=0.5, minimum=-1, maximum=4),
            Beta4(alpha=1, beta=2.5, minimum=-1, maximum=4),
        ),
        (
            maximum,
            Uniform(low=-1, high=4),
            Beta4(alpha=2, beta=1, minimum=-1, maximum=4),
            Beta4(alpha=3, beta=1, minimum=-1, maximum=4),
        ),
    ],
)
def test_power_law_examples(function: Any, x: Any, y: Any, expected: Any) -> None:
    # Fixed cases of the two properties above, so every rule runs on every run.
    assert function(x, y) == expected


@pytest.mark.parametrize(
    ("function", "x", "y"),
    [
        (maximum, Exponential(rate=1.0), Exponential(rate=2.0)),
        (maximum, Geometric(p=0.3), Geometric(p=0.6)),
        (minimum, Geometric(p=0.3), NegativeBinomial(r=2.0, p=0.3)),
        (minimum, Gamma(shape=2.0, scale=1.0), Exponential(rate=1.0)),
        (minimum, Exponential(rate=1.0), Gamma(shape=2.0, scale=1.0)),
        (minimum, Binomial(n=2, p=0.5), Binomial(n=1, p=0.5)),
        (minimum, Binomial(n=1, p=0.5), Binomial(n=2, p=0.5)),
        (minimum, Uniform(low=0, high=1), Uniform(low=0, high=2)),
        (minimum, Uniform(low=0, high=1), Beta(alpha=2, beta=3)),
        (maximum, Beta4(alpha=1, beta=2, minimum=0, maximum=2), Uniform(low=0, high=2)),
        (minimum, Normal(mean=0, var=1), Uniform(low=0, high=1)),
    ],
)
def test_other_pairs_are_sampled(function: Any, x: Any, y: Any) -> None:
    assert isinstance(function(x, y), VectorizedDistribution)


trial_lists = st.lists(trial_probabilities, min_size=1, max_size=12)
counts = st.one_of(
    trial_lists.map(PoissonBinomial),
    st.builds(Binomial, n=st.integers(0, 12), p=trial_probabilities),
)


@given(counts, counts)
@example(PoissonBinomial([0.2, 0.5]), PoissonBinomial([0.9]))
@example(PoissonBinomial([0.2, 0.5]), Binomial(n=3, p=0.4))
@example(Binomial(n=3, p=0.4), PoissonBinomial([0.2, 0.5]))
@example(Binomial(n=3, p=0.4), Binomial(n=2, p=0.5))
def test_extrema_of_poisson_binomials_are_exact(x: Any, y: Any) -> None:
    # Two Binomials are outside this rule, so one of them is a PoissonBinomial.
    if isinstance(x, Binomial) and isinstance(y, Binomial):
        x = PoissonBinomial([x.p] * x.n)
    low, high = minimum(x, y), maximum(x, y)
    for t in range(14):
        assert isclose(float(low.cdf(t)), min_cdf(x, y, t), rel_tol=1e-9, abs_tol=1e-12)
        assert isclose(float(high.cdf(t)), max_cdf(x, y, t), rel_tol=1e-9, abs_tol=1e-12)
    assert isclose(low.mean + high.mean, x.mean + y.mean, rel_tol=1e-9, abs_tol=1e-12)


# Sampled results.


@given(named_distributions(), named_distributions())
@with_every_named_distribution(other=EVERY_NAMED[6])
@sampled
def test_sampled_minimum_and_maximum_have_the_product_cdfs(
    named: tuple[Any, Any], other: tuple[Any, Any]
) -> None:
    x, y = named[0], other[0]
    xs = x.to_vectorized(size=SAMPLE_SIZE, rng=1)
    ys = y.to_vectorized(size=SAMPLE_SIZE, rng=2)
    t = float(x.median)
    assert abs(float(minimum(xs, ys).cdf(t)) - min_cdf(x, y, t)) <= SAMPLED
    assert abs(float(maximum(xs, ys).cdf(t)) - max_cdf(x, y, t)) <= SAMPLED


@given(named_distributions(), named_distributions())
@with_every_named_distribution(other=EVERY_NAMED[6])
@sampled
def test_minimum_and_maximum_bound_the_same_draws(
    named: tuple[Any, Any], other: tuple[Any, Any]
) -> None:
    # These hold on every draw only if each side reuses the draws of x and y.
    x, y = named[0], other[0]
    low, high = minimum(x, y), maximum(x, y)
    assert P(low <= x) == 1 and P(low <= y) == 1
    assert P(high >= x) == 1 and P(high >= y) == 1
    # One of the two is the smaller and the other the larger.
    spread = float(max(abs(x.quantile(1e-9)), abs(x.quantile(1 - 1e-9)), 1.0))
    spread += float(max(abs(y.quantile(1e-9)), abs(y.quantile(1 - 1e-9))))
    difference = (low + high) - (x + y)
    assert np.allclose(difference.sample, 0, atol=1e-12 * spread)


@given(named_distributions())
@with_every_named_distribution()
@sampled
def test_minimum_and_maximum_with_a_number(named: tuple[Any, Any]) -> None:
    x = named[0]
    c = float(x.median)
    assert P(minimum(x, c) <= c) == 1 and P(minimum(c, x) <= x) == 1
    assert P(maximum(x, c) >= c) == 1 and P(maximum(c, x) >= x) == 1


def test_positive_part_of_a_standard_normal() -> None:
    sample = Normal(mean=0, var=1).to_vectorized(size=SAMPLE_SIZE, rng=3)
    # E[max(X, 0)] = 1 / sqrt(2 pi) for a standard Normal.
    assert abs(maximum(0, sample).mean - 1 / sqrt(2 * pi)) <= 6 / SAMPLE_SIZE**0.5


# Edge cases.


def test_a_variable_against_itself_is_itself() -> None:
    x = Normal(mean=0, var=1)
    assert minimum(x, x) is x
    assert maximum(x, x) is x


def test_numbers_alone_give_a_number() -> None:
    assert minimum(3, 4, 2.5) == 2.5
    assert maximum(3, 4, 2.5) == 4


def test_python_min_points_to_minimum() -> None:
    with pytest.raises(TypeError, match="minimum"):
        min(Normal(mean=0, var=1), Normal(mean=1, var=1))
