"""Absolute values of random variables, and the half-normal distribution."""

from collections.abc import Iterator
from math import isclose, pi, sqrt
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from distribution_algebra import (
    ChiSquared,
    Gamma,
    HalfNormal,
    Normal,
    P,
    Uniform,
    VectorizedDistribution,
    truncate,
)
from distribution_algebra.config import Config
from tests.conftest import named_distributions, with_every_named_distribution

SAMPLE_SIZE = 20_000
# Sampling properties draw a fresh sample per example, so they run fewer examples.
sampled = settings(max_examples=max(10, settings().max_examples * 3 // 10))

scales = st.floats(min_value=1e-3, max_value=1e3)
variances = st.floats(min_value=1e-6, max_value=1e6)


@pytest.fixture(autouse=True)
def sample_size() -> Iterator[None]:
    """Use a real sample size and a seeded generator, and restore both afterwards."""
    rng, size = Config.rng, Config.sample_size
    Config.rng, Config.sample_size = np.random.default_rng(85), SAMPLE_SIZE
    yield
    Config.rng, Config.sample_size = rng, size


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
    # E|X|, within 6 standard errors of a sample of |X|.
    expected = ref.expect(abs)
    spread = sqrt(max(ref.var() + ref.mean() ** 2 - expected**2, 0.0))
    assert isclose(result.mean, expected, abs_tol=6 * spread / sqrt(SAMPLE_SIZE) + 1e-9)


@given(var=variances)
def test_abs_of_centred_normal_is_half_normal(var: float) -> None:
    assert abs(Normal(mean=0.0, var=var)) == HalfNormal(scale=sqrt(var))


def test_abs_of_off_centre_normal_is_sampled() -> None:
    result = abs(Normal(mean=1.0, var=4.0))
    assert isinstance(result, VectorizedDistribution)
    assert result.sample.min() >= 0


@given(high=scales)
def test_abs_of_centred_uniform_is_its_upper_half(high: float) -> None:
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
    ids=["centred Normal", "Normal", "centred Uniform"],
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


# --- HalfNormal -----------------------------------------------------------------------


@given(scale=scales)
def test_half_normal_summary_statistics(scale: float) -> None:
    x = HalfNormal(scale=scale)
    assert isclose(x.mean, scale * sqrt(2 / pi), rel_tol=1e-12)
    assert isclose(x.var, scale**2 * (1 - 2 / pi), rel_tol=1e-12)
    assert isclose(x.median, float(x.quantile(0.5)), rel_tol=1e-9)
    assert x.mode == 0
    assert x.is_continuous


@given(scale=scales, c=scales)
def test_half_normal_positive_scaling(scale: float, c: float) -> None:
    x = HalfNormal(scale=scale)
    assert x * c == HalfNormal(scale=scale * c)
    assert c * x == HalfNormal(scale=scale * c)
    assert x / c == HalfNormal(scale=scale / c)


@given(scale=scales)
def test_half_normal_squared_is_that_of_the_normal(scale: float) -> None:
    # |Z|^2 = Z^2 for the centred Normal Z it folds.
    assert HalfNormal(scale=scale) ** 2 == Normal(mean=0.0, var=scale**2) ** 2


def test_standard_half_normal_squared_is_chi_squared_one() -> None:
    assert HalfNormal(scale=1.0) ** 2 == ChiSquared(df=1.0)


def test_half_normal_times_zero_is_point_mass() -> None:
    zero = HalfNormal(scale=2.0) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(lambda: HalfNormal(scale=1.0) * -2.0, id="negative-constant"),
        pytest.param(lambda: HalfNormal(scale=1.0) / -2.0, id="negative-divisor"),
        pytest.param(lambda: -HalfNormal(scale=1.0), id="negation"),
        pytest.param(lambda: HalfNormal(scale=1.0) ** 3, id="cube"),
        pytest.param(lambda: HalfNormal(scale=1.0) + HalfNormal(scale=1.0), id="sum"),
    ],
)
def test_other_half_normal_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)
