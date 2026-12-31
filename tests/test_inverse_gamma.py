#!/usr/bin/env python3
"""Tests for the inverse gamma distribution and the reciprocal rules."""

from math import inf
from typing import Any

import numpy as np
import pytest
import scipy.integrate
import scipy.stats
from hypothesis import assume, example, given
from hypothesis import strategies as st

from distribution_algebra import (
    ChiSquared,
    Exponential,
    Gamma,
    InverseGamma,
    VectorizedDistribution,
    Weibull,
    best_fit,
    best_fit_brackets,
    config_context,
    truncate,
)
from tests.conftest import scales, shapes

levels = st.floats(min_value=0.001, max_value=0.999)
factors = st.floats(min_value=0.01, max_value=100)


@given(shapes, scales, factors, levels)
@example(3.0, 2.0, 5.0, 0.5)
def test_reciprocal_of_a_gamma_maps_every_quantile(
    shape: float, scale: float, c: float, q: float
) -> None:
    gamma = Gamma(shape=shape, scale=scale)
    for result, factor in ((c / gamma, c), (gamma**-1, 1.0)):
        assert isinstance(result, InverseGamma)
        assert result.quantile(q) == pytest.approx(factor / gamma.quantile(1 - q), rel=1e-6)


@given(shapes, scales, factors)
@example(3.0, 2.0, 5.0)
def test_reciprocal_and_scaling_rules(shape: float, scale: float, c: float) -> None:
    dist = InverseGamma(shape=shape, scale=scale)
    assert c / dist == Gamma(shape=shape, scale=c / scale)
    assert dist**-1 == Gamma(shape=shape, scale=1 / scale)
    assert c * dist == InverseGamma(shape=shape, scale=c * scale)
    assert dist * c == InverseGamma(shape=shape, scale=scale * c)
    assert dist / c == InverseGamma(shape=shape, scale=scale / c)


def test_every_exponential_and_chi_squared_has_an_inverse_gamma_reciprocal() -> None:
    assert 3 / ChiSquared(df=5) == InverseGamma(shape=2.5, scale=1.5)
    assert ChiSquared(df=2) ** -1 == InverseGamma(shape=1, scale=0.5)
    assert 3 / Exponential(rate=2) == InverseGamma(shape=1, scale=6)
    assert 3 / Weibull(shape=1, scale=2) == InverseGamma(shape=1, scale=1.5)
    assert Weibull(shape=1, scale=2) ** -1 == InverseGamma(shape=1, scale=0.5)


@pytest.mark.parametrize(
    "dist",
    [
        Gamma(shape=2, scale=1),
        InverseGamma(shape=3, scale=2),
        ChiSquared(df=3),
        Weibull(shape=1, scale=2),
        Weibull(shape=2, scale=1),
    ],
)
@config_context(rng=0, sample_size=1_000)
def test_other_quotients_and_powers_are_sampled(dist: Any) -> None:
    for result in (-1 / dist, dist / -2, dist**-2):
        assert isinstance(result, VectorizedDistribution)


@config_context(rng=0, sample_size=1_000)
def test_other_operations_are_sampled() -> None:
    dist = InverseGamma(shape=3, scale=2)
    for result in (dist * -1, dist + 1, dist * InverseGamma(shape=3, scale=2)):
        assert isinstance(result, VectorizedDistribution)
    assert np.all((dist * 0).sample == 0)


def test_heavy_tails_have_infinite_moments() -> None:
    assert InverseGamma(shape=1, scale=2).mean == inf
    assert InverseGamma(shape=2, scale=2).var == inf


@given(st.floats(min_value=2.5, max_value=30), scales, levels)
@example(3.0, 2.0, 0.5)
@example(30.0, 2.0, 0.999)
def test_truncated_below_moments_match_integration(shape: float, scale: float, q: float) -> None:
    base = InverseGamma(shape=shape, scale=scale)
    low = float(base.quantile(q))
    dist = truncate(base, low=low)
    reference = scipy.stats.invgamma(shape, scale=scale)

    def moment(n: int) -> float:
        # Over u = low / x, on (0, 1], so that the heavy tail is a finite interval.
        def integrand(u: float) -> float:
            return float(reference.pdf(low / u)) * (low / u) ** n * low / u**2 if u else 0.0

        return scipy.integrate.quad(integrand, 0, 1, epsabs=0, limit=200)[0] / reference.sf(low)

    assert dist.mean == pytest.approx(moment(1), rel=1e-6)
    # The variance is a difference, which loses digits when the spread is small.
    assert dist.var + dist.mean**2 == pytest.approx(moment(2), rel=1e-6)


def test_truncated_below_keeps_an_infinite_tail() -> None:
    assert truncate(InverseGamma(shape=1, scale=2), low=1).mean == inf
    assert truncate(InverseGamma(shape=2, scale=2), low=1).var == inf
    whole = InverseGamma(shape=4, scale=2)
    assert truncate(whole, low=0).mean == pytest.approx(whole.mean)


@given(st.floats(min_value=0.3, max_value=20), scales)
@example(3.0, 2.0)
def test_from_quantiles_recovers_the_parameters(shape: float, scale: float) -> None:
    dist = InverseGamma(shape=shape, scale=scale)
    low, high = float(dist.quantile(0.2)), float(dist.quantile(0.8))
    assume(high < 1e100)
    found = InverseGamma.from_quantiles((0.2, low), (0.8, high))
    assert found.shape == pytest.approx(shape, rel=1e-6)
    assert found.scale == pytest.approx(scale, rel=1e-6)


@given(st.floats(min_value=2.1, max_value=50), scales)
def test_from_moments_matches_the_moments(shape: float, scale: float) -> None:
    dist = InverseGamma(shape=shape, scale=scale)
    found = InverseGamma.from_moments(dist.mean, dist.var)
    assert found.shape == pytest.approx(shape)
    assert found.scale == pytest.approx(scale)


def test_fit_recovers_the_parameters() -> None:
    truth = InverseGamma(shape=5, scale=4)
    data = truth.draw(size=20_000, rng=0)
    by_likelihood = InverseGamma.fit(data)
    by_moments = InverseGamma.fit(data, method="moments")
    for fit in (by_likelihood, by_moments):
        assert fit.distribution.mean == pytest.approx(truth.mean, rel=0.02)
        assert fit.ks < 0.02
    assert by_likelihood.log_likelihood >= by_moments.log_likelihood
    assert best_fit(data, [Gamma, InverseGamma])[0].distribution == by_likelihood.distribution


def test_fit_brackets_recovers_the_parameters() -> None:
    truth = InverseGamma(shape=3, scale=2)
    edges = [0, 0.3, 0.5, 0.8, 1.2, 2.0, inf]
    counts = 10_000 * np.diff(scipy.stats.invgamma.cdf(edges, 3, scale=2))
    found = InverseGamma.fit_brackets(edges, counts).distribution
    assert found.shape == pytest.approx(truth.shape, rel=1e-3)
    assert found.scale == pytest.approx(truth.scale, rel=1e-3)
    best = best_fit_brackets(edges, counts, [Gamma, InverseGamma])[0]
    assert best.distribution == found


def test_fit_needs_positive_data() -> None:
    with pytest.raises(ValueError, match="needs values in"):
        InverseGamma.fit([1.0, 0.0])
