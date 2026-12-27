"""Closed-form rules, summary statistics and fallbacks of the Chi-squared distribution."""

from typing import Any

import pytest
import scipy
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import ChiSquared, Exponential, Gamma, Normal
from distribution_algebra.distribution import VectorizedDistribution

positive = st.floats(min_value=1e-3, max_value=1e3)


@given(k1=positive, k2=positive)
def test_sum_adds_degrees_of_freedom(k1: float, k2: float) -> None:
    assert ChiSquared(df=k1) + ChiSquared(df=k2) == ChiSquared(df=k1 + k2)


@given(k=positive, c=positive.filter(lambda c: c != 1))
def test_positive_scaling_is_gamma(k: float, c: float) -> None:
    x = ChiSquared(df=k)
    assert x * c == Gamma(shape=k / 2, scale=2 * c)
    assert c * x == Gamma(shape=k / 2, scale=2 * c)
    assert x / c == Gamma(shape=k / 2, scale=2 / c)


def test_scaling_by_one_is_itself() -> None:
    x = ChiSquared(df=3.0)
    assert 1 * x is x
    assert x / 1 is x


def test_standard_normal_squared_is_chi_squared_one() -> None:
    z = Normal(mean=0.0, var=1.0)
    assert z**2 == ChiSquared(df=1.0)
    # The same variable twice is a square, not a product of independent copies.
    assert z * z == ChiSquared(df=1.0)


@given(var=positive.filter(lambda v: v != 1))
def test_centered_normal_squared_is_scaled_chi_squared(var: float) -> None:
    # N(0, s^2)^2 = s^2 * ChiSquared(1) = Gamma(1/2, 2 s^2).
    assert Normal(mean=0.0, var=var) ** 2 == Gamma(shape=0.5, scale=2 * var)


def test_sum_of_squared_standard_normals() -> None:
    squares = [Normal(mean=0.0, var=1.0) ** 2 for _ in range(4)]
    assert squares[0] + squares[1] + squares[2] + squares[3] == ChiSquared(df=4.0)


@given(k=positive, a=positive)
def test_plus_scale_two_gamma(k: float, a: float) -> None:
    x = ChiSquared(df=k)
    g = Gamma(shape=a, scale=2.0)
    assert x + g == Gamma(shape=a + k / 2, scale=2.0)
    assert g + x == Gamma(shape=a + k / 2, scale=2.0)


@given(k=positive)
def test_plus_rate_half_exponential(k: float) -> None:
    # Exponential(1/2) is Gamma(1, 2), so the sum is Gamma(1 + k/2, 2), the law of ChiSquared(k + 2).
    x = ChiSquared(df=k)
    e = Exponential(rate=0.5)
    assert x + e == Gamma(shape=k / 2 + 1, scale=2.0)
    assert e + x == Gamma(shape=k / 2 + 1, scale=2.0)


def test_to_gamma() -> None:
    assert ChiSquared(df=5.0).to_gamma() == Gamma(shape=2.5, scale=2.0)


def test_sum_with_itself_is_doubling() -> None:
    # X + X is 2X, one variable: Gamma(k/2, 4), not ChiSquared(2k).
    x = ChiSquared(df=3.0)
    assert x + x == Gamma(shape=1.5, scale=4.0)


def test_times_zero_is_point_mass() -> None:
    zero = ChiSquared(df=3.0) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            lambda: ChiSquared(df=2.0) + Gamma(shape=2.0, scale=3.0), id="gamma-other-scale"
        ),
        pytest.param(
            lambda: ChiSquared(df=2.0) + Exponential(rate=1.0), id="exponential-other-rate"
        ),
        pytest.param(lambda: ChiSquared(df=2.0) * -2.0, id="negative-constant"),
        pytest.param(lambda: ChiSquared(df=2.0) / -2.0, id="negative-divisor"),
        pytest.param(lambda: ChiSquared(df=2.0) + 1.0, id="shift"),
        pytest.param(lambda: ChiSquared(df=2.0) * ChiSquared(df=2.0), id="product"),
        pytest.param(lambda: ChiSquared(df=3.0) - ChiSquared(df=2.0), id="difference"),
        pytest.param(lambda: Normal(mean=1.0, var=1.0) ** 2, id="noncentral-square"),
        pytest.param(lambda: Normal(mean=0.0, var=1.0) ** 3, id="cube"),
    ],
)
def test_other_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)


def test_summary_statistics() -> None:
    x = ChiSquared(df=4.0)
    assert x.mean == 4.0
    assert x.var == 8.0
    assert x.median == pytest.approx(scipy.stats.chi2.median(df=4.0))
    assert x.mode == 2.0
    assert ChiSquared(df=1.0).mode == 0.0
    assert x.is_continuous
    assert float(x.quantile(0.0)) == 0.0


def test_two_degrees_of_freedom_is_exponential() -> None:
    # ChiSquared(2) is Exponential with rate 1/2: the same quantiles.
    for q in (0.1, 0.5, 0.9):
        assert float(ChiSquared(df=2.0).quantile(q)) == pytest.approx(
            float(Exponential(rate=0.5).quantile(q))
        )
