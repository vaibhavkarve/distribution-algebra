"""Closed-form rules, summary statistics and fallbacks of the Laplace distribution."""

from collections.abc import Iterator
from math import isclose, sqrt
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from distribution_algebra import ChiSquared, Exponential, Gamma, Laplace
from distribution_algebra.config import config_context
from distribution_algebra.distribution import VectorizedDistribution

SEED = 20261226

locations = st.floats(min_value=-1e3, max_value=1e3)
scales = st.floats(min_value=0.01, max_value=100.0)
nonzero = st.floats(min_value=-1e3, max_value=1e3).filter(lambda c: abs(c) > 1e-3)
laplaces = st.builds(Laplace, loc=locations, scale=scales)


def same(x: Any, loc: float, scale: float) -> bool:
    return (
        isinstance(x, Laplace)
        and isclose(x.loc, loc, rel_tol=1e-12, abs_tol=1e-12 * scale)
        and isclose(x.scale, scale, rel_tol=1e-12)
    )


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED, sample_size=100_000):
        yield


def test_defaults_are_standard() -> None:
    assert Laplace() == Laplace(loc=0.0, scale=1.0)


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_scale_must_be_positive(scale: float) -> None:
    with pytest.raises(ValueError, match="scale"):
        Laplace(scale=scale)


# ---- Exact rules -----------------------------------------------------------------


@given(laplaces, nonzero, locations)
@example(Laplace(loc=1.0, scale=2.0), -2.5, 4.0)
def test_affine_map_is_laplace(x: Laplace, a: float, b: float) -> None:
    assert same(a * x + b, a * x.loc + b, abs(a) * x.scale)
    assert same(x * a - b, a * x.loc - b, abs(a) * x.scale)
    assert same(b - x, b - x.loc, x.scale)
    assert same(x / a, x.loc / a, x.scale / abs(a))
    assert same(-x, -x.loc, x.scale)


@pytest.mark.parametrize("zero", [0, 0.0])
def test_times_zero_is_zero(zero: float) -> None:
    product = Laplace(loc=1.0, scale=2.0) * zero
    assert isinstance(product, VectorizedDistribution)
    assert not product.sample.any()


@given(scales)
@example(2.0)
def test_difference_of_exponentials_is_laplace(rate: float) -> None:
    difference = Exponential(rate=rate) - Exponential(rate=rate)
    assert same(difference, 0.0, 1 / rate)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (ChiSquared(df=2), ChiSquared(df=2)),
        (ChiSquared(df=2), Gamma(shape=1, scale=2)),
        (Gamma(shape=1, scale=2), ChiSquared(df=2)),
    ],
)
def test_chi_squared_with_two_degrees_of_freedom_is_exponential(first: Any, second: Any) -> None:
    assert same(first - second, 0.0, 2.0)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (Exponential(rate=1.0), Exponential(rate=2.0)),
        (Gamma(shape=2, scale=1), Gamma(shape=1, scale=1)),
        (Gamma(shape=1, scale=1), Gamma(shape=2, scale=1)),
        (Exponential(rate=1.0), ChiSquared(df=2)),
        (ChiSquared(df=3), ChiSquared(df=2)),
        (ChiSquared(df=2), ChiSquared(df=3)),
        (ChiSquared(df=2), Exponential(rate=1.0)),
    ],
)
def test_other_differences_are_sampled(first: Any, second: Any) -> None:
    difference = first - second
    assert isinstance(difference, VectorizedDistribution)
    assert difference.mean == pytest.approx(first.mean - second.mean, abs=0.05)


def test_reused_waiting_time_cancels() -> None:
    wait = Exponential(rate=2.0)
    difference = wait - wait
    assert isinstance(difference, VectorizedDistribution)
    assert not difference.sample.any()


def test_sum_of_laplaces_is_sampled() -> None:
    x, y = Laplace(loc=1.0, scale=2.0), Laplace(loc=-3.0, scale=1.0)
    for result, mean in ((x + y, -2.0), (x - y, 4.0)):
        assert isinstance(result, VectorizedDistribution)
        assert result.mean == pytest.approx(mean, abs=0.05)
        assert result.std == pytest.approx(sqrt(x.var + y.var), rel=0.02)


def test_products_and_ratios_are_sampled() -> None:
    x, y = Laplace(), Laplace()
    assert isinstance(x * y, VectorizedDistribution)
    assert isinstance(x / y, VectorizedDistribution)
