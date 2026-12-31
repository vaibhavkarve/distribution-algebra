"""Closed-form rules, summary statistics and fallbacks of the Gamma distribution."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    ChiSquared,
    Exponential,
    Gamma,
    Lognormal,
    Normal,
    Weibull,
    config_context,
)
from distribution_algebra.distribution import VectorizedDistribution
from tests.conftest import scales, shapes

SEED = 266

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


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(k1=shapes, k2=shapes, k3=shapes, theta=scales)
@example(k1=2.0, k2=3.0, k3=4.0, theta=1.5)
def test_share_of_a_total_is_beta(k1: float, k2: float, k3: float, theta: float) -> None:
    x, y, z = (Gamma(shape=k, scale=theta) for k in (k1, k2, k3))
    assert x / (x + y) == Beta(alpha=k1, beta=k2)
    assert y / (x + y) == Beta(alpha=k2, beta=k1)
    total = x + y + z
    assert x / total == Beta(alpha=k1, beta=k2 + k3)
    assert (z + x) / total == Beta(alpha=k3 + k1, beta=k2)
    assert z / (x + (y + z)) == Beta(alpha=k3, beta=k1 + k2)


def test_share_of_other_gamma_variables_is_beta() -> None:
    exponential = Exponential(rate=0.5)
    chi = ChiSquared(df=6)
    assert exponential / (exponential + chi) == Beta(alpha=1, beta=3)
    assert chi / (chi + exponential) == Beta(alpha=3, beta=1)

    scaled = 2 * Gamma(shape=2, scale=1)
    assert scaled / (scaled + chi) == Beta(alpha=2, beta=3)

    squared = Normal(mean=0, var=1) ** 2
    assert squared / (squared + Normal(mean=0, var=1) ** 2) == Beta(alpha=0.5, beta=0.5)

    weibull = Weibull(shape=1, scale=2)
    assert weibull / (weibull + chi) == Beta(alpha=1, beta=3)


def test_long_total_is_beta() -> None:
    parts = [Gamma(shape=1, scale=2) for _ in range(2000)]
    assert parts[0] / sum(parts) == Beta(alpha=1, beta=1999)


def test_share_follows_the_variables_it_came_from() -> None:
    with config_context(rng=SEED, sample_size=20_000):
        x, y = Gamma(shape=2, scale=3), Gamma(shape=5, scale=3)
        share = x / (x + y)
        # The share rebuilds its numerator from the same draws.
        difference = share * (x + y) - x
        assert isinstance(difference, VectorizedDistribution)
        assert np.abs(difference.sample).max() < 1e-9
        assert 1 - share == Beta(alpha=5, beta=2)


@pytest.mark.parametrize(
    "share",
    [
        lambda x, y: x / (x + x),
        lambda x, y: (x + x) / (x + x + y),
        lambda x, y: x / (x - y),
        lambda x, y: x / (x * y),
        lambda x, y: (x + y) / (x + y),
        lambda x, y: (x + y) / x,
        lambda x, y: x / (x + 1),
        lambda x, y: x / (x + Gamma(shape=2, scale=7)),
        lambda x, y: x / (x + Lognormal(mean=1, var=1)),
        lambda x, y: x / (x + Weibull(shape=2, scale=1)),
        lambda x, y: x / (2 * x + y),
    ],
)
def test_quotients_that_are_not_shares_are_sampled(share: Callable[[Gamma, Gamma], Any]) -> None:
    x, y = Gamma(shape=2, scale=1), Gamma(shape=3, scale=1)
    assert isinstance(share(x, y), VectorizedDistribution)
