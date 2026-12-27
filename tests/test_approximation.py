#!/usr/bin/env python3
"""Tests for `normal_approx` and `ks_distance`."""

from math import isfinite
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Gamma,
    Normal,
    Poisson,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
    config_context,
    ks_distance,
    normal_approx,
)
from tests.conftest import named_distributions, with_every_named_distribution

TOLERANCE = 1e-5


def capped() -> settings:
    """Run a slow property on a share of the profile's examples."""
    return settings(max_examples=max(10, settings().max_examples * 3 // 10))


@given(named_distributions())
@with_every_named_distribution()
def test_normal_approx_matches_mean_and_variance(named: tuple[Any, Any]) -> None:
    dist, _ = named
    if isfinite(dist.mean) and isfinite(dist.var) and dist.var > 0:
        assert normal_approx(dist) == Normal(mean=float(dist.mean), var=float(dist.var))
    else:
        with pytest.raises(ValueError):
            normal_approx(dist)


@capped()
@given(named_distributions(), st.floats(min_value=0, max_value=1))
@with_every_named_distribution(level=0.3)
def test_ks_distance_bounds_every_gap(named: tuple[UnivariateDistribution[Any], Any], level: float) -> None:
    dist, _ = named
    other = Normal(mean=float(dist.quantile(0.5)), var=4.0)
    distance = ks_distance(dist, other)
    point = float(other.quantile(min(max(level, 1e-9), 1 - 1e-9)))
    assert distance <= 1
    assert abs(dist.cdf(point) - other.cdf(point)) <= distance + TOLERANCE


@capped()
@given(named_distributions())
@with_every_named_distribution()
def test_ks_distance_to_itself_is_zero(named: tuple[UnivariateDistribution[Any], Any]) -> None:
    dist, _ = named
    assert ks_distance(dist, dist) == 0


@capped()
@given(st.floats(min_value=0.01, max_value=2000))
def test_ks_distance_of_a_count_matches_every_jump(lam: float) -> None:
    counts = Poisson(lam=lam)
    approx = normal_approx(counts)
    k = np.arange(0, lam + 20 * np.sqrt(lam) + 20)
    model = scipy.stats.norm.cdf(k, lam, np.sqrt(lam))
    expected = max(
        np.abs(scipy.stats.poisson.cdf(k, lam) - model).max(),
        np.abs(scipy.stats.poisson.cdf(k - 1, lam) - model).max(),
        model[0],
    )
    assert ks_distance(counts, approx) == pytest.approx(expected, abs=TOLERANCE)


@capped()
@given(st.floats(min_value=1, max_value=200))
def test_ks_distance_of_a_continuous_variable_matches_a_fine_grid(shape: float) -> None:
    wait = Gamma(shape=shape, scale=1)
    x = np.linspace(-10 * np.sqrt(shape), shape + 20 * np.sqrt(shape) + 20, 400_001)
    expected = np.abs(
        scipy.stats.gamma.cdf(x, shape) - scipy.stats.norm.cdf(x, shape, np.sqrt(shape))
    ).max()
    assert ks_distance(wait, normal_approx(wait)) == pytest.approx(expected, abs=1e-4)


@given(
    st.lists(st.floats(min_value=-100, max_value=100), min_size=1, max_size=50).map(np.array)
)
def test_ks_distance_of_a_sample_matches_scipy(sample: np.ndarray) -> None:
    sampled = VectorizedDistribution(sample=sample, is_continuous=True)
    expected = scipy.stats.kstest(sample, scipy.stats.norm.cdf).statistic
    assert ks_distance(sampled, Normal(mean=0, var=1)) == pytest.approx(expected, abs=1e-12)


def test_sum_of_twelve_uniforms_is_close_to_normal() -> None:
    total: Any = sum(Uniform(low=0, high=1) for _ in range(12)) - 6
    assert ks_distance(total, normal_approx(total)) == pytest.approx(0.0023, abs=5e-4)


def test_normal_approx_of_a_sampled_sum_uses_the_sample() -> None:
    with config_context(rng=0):
        total = Binomial(n=10, p=0.5) * Binomial(n=10, p=0.5)
    approx = normal_approx(total)
    assert (approx.mean, approx.var) == (float(total.mean), float(total.var))
