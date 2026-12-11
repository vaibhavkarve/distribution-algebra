"""Closed-form rules, summary statistics and fallbacks of the Gamma distribution."""

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import Gamma, Normal
from distribution_algebra.distribution import VectorizedDistribution

positive = st.floats(min_value=1e-3, max_value=1e3)


@given(k1=positive, k2=positive, theta=positive)
def test_same_scale_sum_adds_shapes(k1: float, k2: float, theta: float) -> None:
    assert Gamma(shape=k1, scale=theta) + Gamma(shape=k2, scale=theta) == Gamma(
        shape=k1 + k2, scale=theta
    )


@given(k=positive, theta=positive, c=positive)
def test_positive_scaling_scales_theta(k: float, theta: float, c: float) -> None:
    x = Gamma(shape=k, scale=theta)
    assert x * c == Gamma(shape=k, scale=theta * c)
    assert c * x == Gamma(shape=k, scale=theta * c)
    assert x / c == Gamma(shape=k, scale=theta / c)


def test_sum_with_itself_is_doubling() -> None:
    x = Gamma(shape=2.0, scale=1.5)
    assert x + x == Gamma(shape=2.0, scale=3.0)


def test_times_zero_is_point_mass() -> None:
    zero = Gamma(shape=2.0, scale=1.5) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            lambda: Gamma(shape=2.0, scale=1.0) + Gamma(shape=2.0, scale=3.0),
            id="different-scales",
        ),
        pytest.param(lambda: Gamma(shape=2.0, scale=1.0) * -2.0, id="negative-constant"),
        pytest.param(lambda: Gamma(shape=2.0, scale=1.0) / -2.0, id="negative-divisor"),
        pytest.param(lambda: Gamma(shape=2.0, scale=1.0) + 1.0, id="shift"),
        pytest.param(
            lambda: Gamma(shape=2.0, scale=1.0) * Gamma(shape=2.0, scale=1.0), id="product"
        ),
        pytest.param(
            lambda: Gamma(shape=2.0, scale=1.0) + Normal(mean=0.0, var=1.0), id="plus-normal"
        ),
    ],
)
def test_other_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)


def test_summary_statistics() -> None:
    x = Gamma(shape=3.0, scale=2.0)
    assert x.mean == 6.0
    assert x.var == 12.0
    assert x.mode == 4.0
    assert Gamma(shape=0.5, scale=2.0).mode == 0.0
    assert x.is_continuous
    assert float(x.quantile(0.0)) == 0.0


def test_exponential_special_case() -> None:
    # Gamma(1, θ) is Exponential with mean θ: P(X > t) = exp(-t / θ).
    x = Gamma(shape=1.0, scale=2.0)
    assert x.median == pytest.approx(2.0 * 0.6931471805599453)
