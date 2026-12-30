"""Absolute values of random variables."""

from collections.abc import Iterator
from math import isclose, pi, sqrt
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from distribution_algebra import (
    Gamma,
    Normal,
    P,
    Truncated,
    Uniform,
    VectorizedDistribution,
    truncate,
)
from distribution_algebra.config import config_context
from tests.conftest import named_distributions, with_every_named_distribution

SAMPLE_SIZE = 20_000
# Sampling properties draw a fresh sample per example, so they run fewer examples.
sampled = settings(max_examples=max(10, settings().max_examples * 3 // 10))

scales = st.floats(min_value=1e-3, max_value=1e3)
variances = st.floats(min_value=1e-6, max_value=1e6)


@pytest.fixture(autouse=True)
def sample_size() -> Iterator[None]:
    """Use a real sample size and a seeded generator for every test here."""
    with config_context(sample_size=SAMPLE_SIZE, rng=85):
        yield


# --- abs of any variable ------------------------------------------------------------


@sampled
@given(named=named_distributions())
@with_every_named_distribution()
def test_abs_has_the_law_of_the_absolute_value(named: tuple[Any, Any]) -> None:
    dist, ref = named
    result = abs(dist)
    if dist.support[0] >= 0:
        # A variable that is never negative is its own absolute value.
        assert result is dist
        return
    assert P(result < 0) == 0
    # P(|X| <= t) = P(-t <= X <= t) for a continuous X (a discrete one adds the mass at -t), within 6 standard errors of
    # a sampled share. At t = |median of X| the share is far from 0 and 1.
    t = abs(ref.median())
    expected = ref.cdf(t) - ref.cdf(-t)
    if not dist.is_continuous:
        expected += ref.pmf(-t)  # A whole number can sit exactly at -t.
    assert isclose(P(result <= t), expected, abs_tol=6 * 0.5 / sqrt(SAMPLE_SIZE))


@given(var=variances, x=st.floats(min_value=0.0, max_value=1e3))
def test_abs_of_centered_normal_is_its_upper_half(var: float, x: float) -> None:
    result = abs(Normal(mean=0.0, var=var))
    assert isinstance(result, Truncated)
    assert result == truncate(Normal(mean=0.0, var=var), low=0.0)
    # The folded density doubles the Normal's on [0, inf): P(|Z| <= x) = 2 P(0 <= Z <= x).
    normal = Normal(mean=0.0, var=var)
    assert isclose(
        float(result.cdf(x)), 2 * float(normal.cdf(x)) - 1, rel_tol=1e-6, abs_tol=1e-9
    )
    assert isclose(result.mean, sqrt(var) * sqrt(2 / pi), rel_tol=1e-9)


def test_abs_of_off_center_normal_is_sampled() -> None:
    result = abs(Normal(mean=1.0, var=4.0))
    assert isinstance(result, VectorizedDistribution)
    assert result.sample.min() >= 0


@given(high=scales)
def test_abs_of_centered_uniform_is_its_upper_half(high: float) -> None:
    assert abs(Uniform(low=-high, high=high)) == Uniform(low=0.0, high=high)


@given(high=st.floats(min_value=-1e3, max_value=0.0), width=scales)
def test_abs_of_non_positive_variable_is_its_negation(high: float, width: float) -> None:
    assert abs(Uniform(low=high - width, high=high)) == Uniform(low=-high, high=width - high)


def test_abs_of_non_positive_truncation_stays_exact() -> None:
    # The lower half of a standard Normal, folded up, is its upper half.
    assert abs(truncate(Normal(mean=0.0, var=1.0), high=0.0)) == truncate(
        Normal(mean=0.0, var=1.0), low=0.0
    )


@given(
    sample=st.one_of(
        arrays(np.float64, st.integers(1, 50), elements=st.floats(-1e6, 1e6)),
        arrays(np.int_, st.integers(1, 50), elements=st.integers(-1_000, 1_000)),
    )
)
def test_abs_of_vectorized_is_elementwise(sample: Any) -> None:
    dist = VectorizedDistribution(sample=sample, is_continuous=sample.dtype == np.float64)
    result = abs(dist)
    np.testing.assert_array_equal(result.sample, np.abs(sample))
    assert result.is_continuous == dist.is_continuous


# --- abs reuses the variable's draws -------------------------------------------------


@pytest.mark.parametrize(
    "x",
    [Normal(mean=0.0, var=1.0), Normal(mean=1.0, var=1.0), Uniform(low=-2.0, high=2.0)],
    ids=["centered Normal", "Normal", "centered Uniform"],
)
def test_abs_is_never_below_the_same_variable(x: Any) -> None:
    # |X| >= X holds draw by draw only when both sides use the same draws of X.
    assert P(abs(x) - x < 0) == 0
    assert P(abs(x) + x < 0) == 0


def test_abs_of_never_negative_variable_cancels() -> None:
    g = Gamma(shape=2.0, scale=1.0)
    assert not (abs(g) - g).sample.any()


def test_abs_minus_itself_has_the_right_mean() -> None:
    # |Z| - Z is 2 max(-Z, 0), whose mean is sqrt(2 / pi).
    z = Normal(mean=0.0, var=1.0)
    assert isclose((abs(z) - z).mean, sqrt(2 / pi), abs_tol=0.03)
