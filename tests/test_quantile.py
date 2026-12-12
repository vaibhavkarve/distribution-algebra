#!/usr/bin/env python3
"""Check the exact `quantile` and `ci` of named distributions."""

from math import isclose

import numpy as np
import pytest
import scipy

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform

NAMED: list[UnivariateDistribution[np.float64] | UnivariateDistribution[np.int_]] = [
    Normal(mean=1.0, var=4.0),
    Lognormal(mean=2.0, var=3.0),
    Beta(alpha=2.0, beta=5.0),
    Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0),
    Gamma(shape=2.0, scale=1.5),
    Exponential(rate=0.5),
    ChiSquared(df=3.0),
    Uniform(low=-1.0, high=3.0),
    Binomial(n=20, p=0.3),
    Poisson(lam=4.5),
]


def test_normal_quantile_known_values() -> None:
    x = Normal(mean=1.0, var=4.0)
    assert isclose(x.quantile(0.5), 1.0)
    assert isclose(x.quantile(0.975), 1.0 + 2.0 * 1.959963984540054, rel_tol=1e-12)
    low, high = x.ci(0.95)
    assert isclose(low, 1.0 - 2.0 * 1.959963984540054, rel_tol=1e-12)
    assert isclose(high, 1.0 + 2.0 * 1.959963984540054, rel_tol=1e-12)


def test_lognormal_quantile_matches_scipy() -> None:
    x = Lognormal(mean=2.0, var=3.0)
    expected = scipy.stats.lognorm.ppf(
        0.9, s=np.sqrt(x.normal_var), scale=np.exp(x.normal_mean)
    )
    assert isclose(x.quantile(0.9), expected, rel_tol=1e-12)


def test_beta4_quantile_is_rescaled_beta() -> None:
    x = Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0)
    assert isclose(x.quantile(0.3), -3.0 + 10.0 * Beta(alpha=2.0, beta=5.0).quantile(0.3))


def test_discrete_quantiles_match_scipy() -> None:
    assert Binomial(n=20, p=0.3).quantile(0.9) == scipy.stats.binom.ppf(0.9, n=20, p=0.3)
    assert Poisson(lam=4.5).quantile(0.9) == scipy.stats.poisson.ppf(0.9, mu=4.5)


@pytest.mark.parametrize("dist", NAMED, ids=lambda d: type(d).__name__)
def test_quantile_ends_are_support(
    dist: UnivariateDistribution[np.float64] | UnivariateDistribution[np.int_],
) -> None:
    low, high = dist.support
    assert dist.quantile(0.0) == low
    assert dist.quantile(1.0) == high


@pytest.mark.parametrize("dist", NAMED, ids=lambda d: type(d).__name__)
def test_median_quantile_agrees_with_median(
    dist: UnivariateDistribution[np.float64] | UnivariateDistribution[np.int_],
) -> None:
    assert isclose(dist.quantile(0.5), dist.median, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.parametrize("dist", NAMED, ids=lambda d: type(d).__name__)
def test_exact_ci_close_to_sampled_ci(
    dist: UnivariateDistribution[np.float64] | UnivariateDistribution[np.int_],
) -> None:
    exact = dist.ci(0.9)
    sample = dist.to_vectorized(size=200_000, rng=0)
    sampled = sample.ci(0.9)
    scale = float(sample.std)
    for e, s in zip(exact, sampled, strict=True):
        assert abs(e - s) <= 0.05 * scale + 1.0 * (not dist.is_continuous)


@pytest.mark.parametrize("q", [-0.1, 1.1])
def test_quantile_rejects_out_of_range(q: float) -> None:
    with pytest.raises(ValueError, match="Quantile"):
        Normal(mean=0.0, var=1.0).quantile(q)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.5, 2.0])
def test_ci_rejects_out_of_range(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        Normal(mean=0.0, var=1.0).ci(level)
