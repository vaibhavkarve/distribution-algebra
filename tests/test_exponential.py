"""Exponential(rate) is Gamma(1, 1 / rate), so it gets every Gamma rule."""

from math import log

import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import ChiSquared, Exponential, Gamma

positive = st.floats(min_value=1e-3, max_value=1e3)


@given(rate=positive)
def test_is_gamma_with_shape_one(rate: float) -> None:
    assert Exponential(rate=rate) == Gamma(shape=1.0, scale=1 / rate)


def test_rate_can_be_positional() -> None:
    assert Exponential(2) == Exponential(rate=2)


@given(rate=positive, c=positive)
def test_positive_scaling_divides_rate(rate: float, c: float) -> None:
    x = Exponential(rate=rate)
    for scaled, new_rate in [(x * c, rate / c), (c * x, rate / c), (x / c, rate * c)]:
        assert isinstance(scaled, Gamma)
        assert scaled.shape == 1.0
        assert scaled.scale == pytest.approx(1 / new_rate)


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


def test_rate_half_plus_chi_squared() -> None:
    # Exponential(1/2) is ChiSquared(2), so the sum is ChiSquared(k + 2) = Gamma(1 + k/2, 2).
    total = Exponential(rate=0.5) + ChiSquared(df=3.0)
    assert total == Gamma(shape=2.5, scale=2.0)
    assert total.mean == pytest.approx(ChiSquared(df=5.0).mean)
    assert total.var == pytest.approx(ChiSquared(df=5.0).var)


def test_sum_with_itself_is_doubling() -> None:
    # X + X is 2X, one variable: Exponential(rate / 2), not Gamma(2, ...).
    x = Exponential(rate=0.5)
    assert x + x == Exponential(rate=0.25)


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
