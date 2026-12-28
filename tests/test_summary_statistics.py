#!/usr/bin/env python3
"""Check medians, modes, supports and degenerate operations of named distributions."""

from math import inf, isclose, isinf, isnan, sqrt
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, given
from hypothesis import strategies as st

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.distribution import VectorizedDistribution, point_mass
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from tests.conftest import named_distributions, rounding, with_every_named_distribution

positive_params = st.floats(min_value=0.05, max_value=50.0)


def test_beta_median_known_value() -> None:
    # Beta(2, 3) has median ~0.3857. The old formula returned 7.22.
    assert isclose(Beta(alpha=2, beta=3).median, 0.38572756813238945, rel_tol=1e-9)


@given(positive_params, positive_params)
def test_beta_median_matches_cdf(alpha: float, beta: float) -> None:
    median = Beta(alpha=alpha, beta=beta).median
    assert 0.0 <= median <= 1.0
    assert isclose(scipy.stats.beta.cdf(median, alpha, beta), 0.5, abs_tol=1e-6)


@pytest.mark.parametrize(("alpha", "beta"), [(1.0, 1.0), (0.5, 0.5), (0.3, 1.0)])
def test_beta_mode_undefined_is_nan(alpha: float, beta: float) -> None:
    assert isnan(Beta(alpha=alpha, beta=beta).mode)


def test_beta_mode_defined() -> None:
    assert Beta(alpha=2, beta=3).mode == pytest.approx(1 / 3)
    assert Beta(alpha=0.5, beta=2).mode == 0
    assert Beta(alpha=2, beta=0.5).mode == 1


def test_beta4_median_rescales_beta_median() -> None:
    x = Beta4(alpha=2, beta=3, minimum=10, maximum=20)
    assert x.median == pytest.approx(10 + 10 * Beta(alpha=2, beta=3).median)


@given(st.integers(min_value=0, max_value=500), st.one_of(st.sampled_from([0.0, 1.0]), st.floats(min_value=0.0, max_value=1.0)))
def test_binomial_support_holds_every_count_that_can_happen(n: int, p: float) -> None:
    dist = Binomial(n=n, p=p)
    low, high = map(int, dist.support)
    assert (low, high) == (n if p == 1 else 0, 0 if p == 0 else n)
    assert float(dist.cdf(high)) == 1.0
    assert float(dist.quantile(1.0)) == high
    assert low == 0 or float(dist.cdf(low - 1)) == 0.0


@given(st.integers(min_value=1, max_value=500), st.floats(min_value=0.0, max_value=1.0))
def test_binomial_median_is_a_median(n: int, p: float) -> None:
    median = Binomial(n=n, p=p).median
    assert scipy.stats.binom.cdf(median, n, p) >= 0.5
    assert scipy.stats.binom.sf(median - 1, n, p) >= 0.5


@pytest.mark.parametrize("lam", [1.0, 2.0, 7.0, 100.0])
def test_poisson_mode_integer_lambda(lam: float) -> None:
    mode = Poisson(lam=lam).mode
    assert mode == lam
    # λ and λ - 1 are equally likely, and both beat every other value.
    pmf = scipy.stats.poisson.pmf(np.arange(int(lam) + 10), lam)
    assert isclose(pmf[int(mode)], pmf.max(), rel_tol=1e-12)


@given(st.floats(min_value=0.001, max_value=1000.0))
def test_poisson_mode_and_median(lam: float) -> None:
    x = Poisson(lam=lam)
    pmf = scipy.stats.poisson.pmf(np.arange(int(lam) + 10), lam)
    assert isclose(pmf[int(x.mode)], pmf.max(), rel_tol=1e-12)
    # The old approximation went negative for small λ.
    assert x.median >= 0
    assert scipy.stats.poisson.cdf(x.median, lam) >= 0.5
    assert scipy.stats.poisson.sf(x.median - 1, lam) >= 0.5


@pytest.mark.parametrize(
    "x", [Normal(mean=3, var=2), Lognormal(mean=3, var=2)], ids=["normal", "lognormal"]
)
@pytest.mark.parametrize("zero", [0, 0.0])
def test_multiply_by_zero_is_point_mass_at_zero(
    x: Normal | Lognormal, zero: float
) -> None:
    for product in (x * zero, zero * x):
        assert isinstance(product, VectorizedDistribution)
        assert (product.sample == 0).all()
        assert product.var == 0
        assert not product.is_continuous


@pytest.mark.parametrize("zero", [0, 0.0])
def test_lognormal_power_zero_is_point_mass_at_one(zero: float) -> None:
    result = Lognormal(mean=3, var=2) ** zero
    assert isinstance(result, VectorizedDistribution)
    assert (result.sample == 1).all()
    assert not result.is_continuous


def test_point_mass_is_discrete() -> None:
    x = point_mass(3)
    assert not x.is_continuous
    assert x.sample.dtype == np.int_
    assert (x.sample == 3).all()
    # Mixing with a float makes the result continuous, as for any discrete sample.
    assert (x + 0.5).is_continuous
    assert ((x + 0.5).sample == 3.5).all()


def test_lognormal_times_negative_still_raises() -> None:
    with pytest.raises(ValueError):
        _ = Lognormal(mean=3, var=2) * -1


@given(named_distributions())
@with_every_named_distribution()
def test_mean_and_variance_match_scipy(named: tuple[Any, Any]) -> None:
    dist, reference = named
    if isnan(reference.mean()):  # A Cauchy has neither a mean nor a variance.
        assert isnan(dist.mean)
        assert isnan(dist.var)
        return
    if isinf(reference.mean()):  # A heavy Pareto has neither one finite.
        assert dist.mean == reference.mean()
        assert dist.var == inf
        return
    # scipy's variance can come out a rounding error below 0 when it should be 0.
    std = sqrt(max(reference.var(), 0.0))
    assert abs(dist.mean - reference.mean()) <= 1e-9 * (abs(reference.mean()) + std)
    assert isclose(dist.var, reference.var(), rel_tol=1e-6, abs_tol=1e-12 * max(1, dist.mean**2))


@given(named_distributions())
@with_every_named_distribution()
def test_mode_is_a_peak(named: tuple[Any, Any]) -> None:
    dist, reference = named
    mode = float(dist.mode)
    assume(not isnan(mode))  # Undefined for Beta with both shapes at most 1.
    low, high = (float(end) for end in dist.support)
    assert low <= mode <= high
    if dist.is_continuous:
        # Compare with points that are not within rounding error of the mode, and move
        # a mode at an end of the support inside it, where scipy's density is not 0.
        step = rounding(dist, mode)
        inside = min(max(mode, low + step), high - step)
        quantiles = [float(dist.quantile(q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)]
        others = [x for x in quantiles if abs(x - mode) > 2 * step]
        # scipy's Weibull density divides by zero a rounding step from its infinite peak.
        with np.errstate(divide="ignore", over="ignore"):
            assert all(reference.pdf(inside) >= reference.pdf(x) * (1 - 1e-9) for x in others)
    else:
        neighbors = reference.pmf([mode - 1, mode + 1])
        assert reference.pmf(mode) >= max(neighbors) * (1 - 1e-9)
