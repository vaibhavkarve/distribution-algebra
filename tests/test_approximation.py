#!/usr/bin/env python3
"""Tests for `normal_approx`, `lognormal_approx` and `ks_distance`."""

from math import isfinite
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Gamma,
    Lognormal,
    Normal,
    Pareto,
    Poisson,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
    config_context,
    exp,
    ks_distance,
    lognormal_approx,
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


def independent_sum(terms: list[Any]) -> Any:
    """Return the sum of `terms`."""
    return sum(terms[1:], terms[0])


lognormals = st.builds(Lognormal, mean=st.floats(0.5, 5.0), var=st.floats(0.1, 10.0))
METHODS = ("fenton-wilkinson", "schwartz-yeh")


@capped()
@given(st.lists(lognormals, min_size=2, max_size=4))
@example([Lognormal(mean=1.0, var=2.0), Lognormal(mean=3.0, var=1.0)])
def test_fenton_wilkinson_matches_the_moments_of_the_sum(terms: list[Any]) -> None:
    with config_context(sample_size=100):
        total = independent_sum(terms)
    approx = lognormal_approx(total)
    assert approx.mean == pytest.approx(sum(term.mean for term in terms))
    assert approx.var == pytest.approx(sum(term.var for term in terms))


@pytest.mark.parametrize("method", METHODS)
def test_one_lognormal_approximates_itself(method: Any) -> None:
    x = Lognormal(mean=3.0, var=2.0)
    approx = lognormal_approx(x, method=method)
    assert approx.mean == pytest.approx(3.0)
    assert approx.var == pytest.approx(2.0)


@pytest.mark.parametrize(("var", "count"), [(0.25, 2), (0.25, 10), (1.0, 2), (4.0, 10)])
def test_approximations_are_close_to_the_numeric_sum(var: float, count: int) -> None:
    with config_context(sample_size=100):
        total = independent_sum([Lognormal(mean=1.0, var=var) for _ in range(count)])
    assert ks_distance(total, lognormal_approx(total)) < 0.06
    assert ks_distance(total, lognormal_approx(total, method="schwartz-yeh")) < 0.02


def correlated_normals() -> tuple[Any, Any]:
    """Return two standard Normals with correlation 0.6."""
    a = Normal(mean=0, var=1)
    return a, 0.6 * a + 0.8 * Normal(mean=0, var=1)


def log_moments(values: Any) -> tuple[float, float]:
    """Return the mean and variance of the log of a sample."""
    logs = np.log(values)
    return float(logs.mean()), float(logs.var())


def test_correlated_terms_use_the_covariance_of_their_logs() -> None:
    a, b = correlated_normals()
    with config_context(rng=1, sample_size=1_000):
        total = exp(a) + 2 * exp(b)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(10**6)
    y = 0.6 * x + 0.8 * rng.standard_normal(10**6)
    sample = np.exp(x) + 2 * np.exp(y)
    matched = lognormal_approx(total)
    assert matched.mean == pytest.approx(3 * np.exp(0.5))
    cross = 2 * 2 * np.exp(1) * np.expm1(0.6)
    assert matched.var == pytest.approx(5 * np.exp(1) * np.expm1(1) + cross)
    approx = lognormal_approx(total, method="schwartz-yeh")
    assert (approx.normal_mean, approx.normal_var) == pytest.approx(log_moments(sample), abs=0.01)


# Each builds, from two independent Lognormals, a sum whose terms share a variable or
# are products, quotients, powers or reciprocals, and the same thing from their draws.
EXPRESSIONS = [
    lambda x, y: x + x * y,
    lambda x, y: x + x / y,
    lambda x, y: x + x**2,
    lambda x, y: x + 2 / x,
    lambda x, y: x / 4 + 3 * y,
]


@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_sums_of_products_and_powers(expression: Any) -> None:
    x, y = Lognormal(mean=1.0, var=0.5), Lognormal(mean=2.0, var=1.0)
    with config_context(rng=1, sample_size=1_000):
        total = expression(x, y)
    sample = expression(x.draw(10**6, rng=2), y.draw(10**6, rng=3))
    assert lognormal_approx(total).mean == pytest.approx(sample.mean(), rel=0.01)
    approx = lognormal_approx(total, method="schwartz-yeh")
    assert (approx.normal_mean, approx.normal_var) == pytest.approx(log_moments(sample), abs=0.02)


# Positive variables that are not sums of Lognormals.
OTHERS = [
    lambda: Gamma(shape=2.0, scale=1.0),
    lambda: Lognormal(mean=1.0, var=1.0) + Gamma(shape=2.0, scale=1.0),
    lambda: exp(Uniform(low=0, high=1)) + Lognormal(mean=1.0, var=1.0),
    lambda: Lognormal(mean=1.0, var=1.0) + 1,
    lambda: Lognormal(mean=1.0, var=1.0) ** Lognormal(mean=1.0, var=0.1),
    lambda: sum_times_another(),
    lambda: sum_squared(),
    lambda: reciprocal_of_a_sum(),
]


def sum_times_another() -> Any:
    """Return a product with a sum as one factor, which has more than one term."""
    x = Lognormal(mean=1.0, var=1.0)
    return (x + Lognormal(mean=1.0, var=1.0)) * x


def sum_squared() -> Any:
    """Return the square of a sum."""
    return (Lognormal(mean=1.0, var=1.0) + Lognormal(mean=1.0, var=1.0)) ** 2


def reciprocal_of_a_sum() -> Any:
    """Return one over a sum."""
    return 2 / (Lognormal(mean=1.0, var=1.0) + Lognormal(mean=1.0, var=1.0))


@pytest.mark.parametrize("make", OTHERS)
def test_other_positive_variables_match_moments_only(make: Any) -> None:
    with config_context(rng=1, sample_size=2_000):
        x = make()
    approx = lognormal_approx(x)
    assert (approx.mean, approx.var) == pytest.approx((float(x.mean), float(x.var)))
    with pytest.raises(ValueError, match="sum of Lognormals"):
        lognormal_approx(x, method="schwartz-yeh")


def sum_negated() -> Any:
    """Return a sum of Lognormals times -1, plus another, which can be negative."""
    x = Lognormal(mean=1.0, var=1.0)
    return (x + Lognormal(mean=1.0, var=1.0)) * -1 + Lognormal(mean=1.0, var=1.0)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Normal(mean=5, var=1), "positive variable"),
        (lambda: Lognormal(mean=1.0, var=1.0) - Lognormal(mean=1.0, var=1.0), "positive variable"),
        (lambda: sum_negated(), "positive variable"),
        (lambda: Pareto(shape=1.5, scale=1.0), "finite mean and variance"),
    ],
)
def test_variables_with_no_lognormal_approximation(make: Any, message: str) -> None:
    with config_context(rng=1, sample_size=2_000):
        x = make()
    with pytest.raises(ValueError, match=message):
        lognormal_approx(x)
