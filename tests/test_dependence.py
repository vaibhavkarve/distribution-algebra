#!/usr/bin/env python3
"""Operations where both operands are the same random variable (`X op X`)."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import Config
from distribution_algebra.distribution import (
    UnivariateDistribution,
    VectorizedDistribution,
)
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform

SAME_VARIABLE_CASES: list[UnivariateDistribution[Any]] = [
    Normal(mean=1.0, var=4.0),
    Lognormal(mean=2.0, var=0.5),
    Beta(alpha=2.0, beta=3.0),
    Beta4(alpha=2.0, beta=3.0, minimum=1.0, maximum=4.0),
    Gamma(shape=2.0, scale=1.5),
    Exponential(rate=0.5),
    ChiSquared(df=3.0),
    Uniform(low=-1.0, high=3.0),
    Poisson(lam=4.0),
    Binomial(n=10, p=0.3),
]


@pytest.fixture(autouse=True)
def large_sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sampled moments below need a large sample, whatever earlier tests set."""
    monkeypatch.setattr(Config, "sample_size", 100_000)


@given(x=..., y=...)
def test_normal_plus_itself_is_scaled_not_independent(x: Normal, y: Normal) -> None:
    assert x + x == Normal(mean=2 * x.mean, var=4 * x.var)
    # Distinct operands are still independent, even when they compare equal.
    twin: Normal = Normal(mean=x.mean, var=x.var)
    assert x + twin == Normal(mean=2 * x.mean, var=2 * x.var)
    assert x + y == Normal(mean=x.mean + y.mean, var=x.var + y.var)


def test_lognormal_times_itself_is_square() -> None:
    x: Lognormal = Lognormal(mean=2.0, var=0.5)
    assert x * x == x**2
    assert x * Lognormal(mean=2.0, var=0.5) != x**2


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_sum_with_itself(x: UnivariateDistribution[Any]) -> None:
    # Var(X + X) = 4 Var(X), against 2 Var(X) for two independent copies.
    assert (x + x).var == pytest.approx(4 * x.to_vectorized().var, rel=0.05)


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_difference_with_itself_is_zero(x: UnivariateDistribution[Any]) -> None:
    difference = x - x
    assert isinstance(difference, VectorizedDistribution)
    assert not difference.sample.any()
    assert difference.is_continuous == x.is_continuous


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_product_with_itself_is_square(x: UnivariateDistribution[Any]) -> None:
    square = x * x
    one_sample = x.to_vectorized()
    # E[X * X] = E[X^2] = Var(X) + E[X]^2, against E[X]^2 for independent copies.
    assert square.mean == pytest.approx(one_sample.var + one_sample.mean**2, rel=0.05)


@pytest.mark.parametrize(
    "x",
    [x for x in SAME_VARIABLE_CASES if x.is_continuous],
    ids=lambda x: type(x).__name__,
)
def test_ratio_with_itself_is_one(x: UnivariateDistribution[Any]) -> None:
    ratio: VectorizedDistribution[np.float64] = x / x
    assert isinstance(ratio, VectorizedDistribution)
    np.testing.assert_allclose(ratio.sample, 1.0)


def test_power_with_itself_uses_one_sample() -> None:
    x: Beta = Beta(alpha=2.0, beta=3.0)
    power = x**x
    assert isinstance(power, VectorizedDistribution)
    # X^X on (0, 1) is bounded below by e^(-1/e).
    assert power.sample.min() >= np.exp(-1 / np.e) - 1e-12


def test_vectorized_operations_on_one_object_share_the_sample() -> None:
    v: VectorizedDistribution[np.float64] = Normal(mean=0.0, var=1.0).to_vectorized()
    np.testing.assert_array_equal((v - v).sample, 0.0)
    np.testing.assert_array_equal((v + v).sample, 2 * v.sample)
