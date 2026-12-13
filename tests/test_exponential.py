"""Closed-form rules, summary statistics and fallbacks of the Exponential distribution."""

from math import log
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import Exponential, Gamma, Normal
from distribution_algebra.distribution import VectorizedDistribution

positive = st.floats(min_value=1e-3, max_value=1e3)


@given(rate=positive, c=positive)
def test_positive_scaling_divides_rate(rate: float, c: float) -> None:
    x = Exponential(rate=rate)
    assert x * c == Exponential(rate=rate / c)
    assert c * x == Exponential(rate=rate / c)
    assert x / c == Exponential(rate=rate * c)


@given(rate=positive)
def test_same_rate_sum_is_gamma(rate: float) -> None:
    total = Exponential(rate=rate) + Exponential(rate=rate)
    assert total == Gamma(shape=2.0, scale=1 / rate)


@given(rate=positive, k=positive)
def test_plus_same_scale_gamma_adds_one_to_shape(rate: float, k: float) -> None:
    x = Exponential(rate=rate)
    g = Gamma(shape=k, scale=1 / rate)
    assert x + g == Gamma(shape=k + 1, scale=1 / rate)
    assert g + x == Gamma(shape=k + 1, scale=1 / rate)


def test_sum_of_n_is_gamma_n() -> None:
    waits = [Exponential(rate=0.5) for _ in range(5)]
    total = waits[0] + waits[1] + waits[2] + waits[3] + waits[4]
    assert total == Gamma(shape=5.0, scale=2.0)


def test_to_gamma() -> None:
    assert Exponential(rate=0.5).to_gamma() == Gamma(shape=1.0, scale=2.0)


def test_sum_with_itself_is_doubling() -> None:
    # X + X is 2X, one variable: Exponential(rate / 2), not Gamma(2, ...).
    x = Exponential(rate=0.5)
    assert x + x == Exponential(rate=0.25)


def test_times_zero_is_point_mass() -> None:
    zero = Exponential(rate=0.5) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            lambda: Exponential(rate=1.0) + Exponential(rate=2.0), id="different-rates"
        ),
        pytest.param(
            lambda: Exponential(rate=1.0) + Gamma(shape=2.0, scale=3.0), id="gamma-other-scale"
        ),
        pytest.param(lambda: Exponential(rate=1.0) * -2.0, id="negative-constant"),
        pytest.param(lambda: Exponential(rate=1.0) / -2.0, id="negative-divisor"),
        pytest.param(lambda: Exponential(rate=1.0) + 1.0, id="shift"),
        pytest.param(
            lambda: Exponential(rate=1.0) * Exponential(rate=1.0), id="product"
        ),
        pytest.param(
            lambda: Exponential(rate=1.0) + Normal(mean=0.0, var=1.0), id="plus-normal"
        ),
    ],
)
def test_other_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)


def test_summary_statistics() -> None:
    x = Exponential(rate=0.5)
    assert x.mean == 2.0
    assert x.var == 4.0
    assert x.median == pytest.approx(2.0 * log(2))
    assert x.mode == 0.0
    assert x.is_continuous
    assert float(x.quantile(0.0)) == 0.0


def test_memoryless_quantiles() -> None:
    # P(X > s + t | X > s) = P(X > t): the upper quantiles are evenly spaced.
    x = Exponential(rate=0.5)
    q50, q75 = float(x.quantile(0.5)), float(x.quantile(0.75))
    assert q75 == pytest.approx(2 * q50)
