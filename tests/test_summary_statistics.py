#!/usr/bin/env python3
"""Check medians, modes, supports and degenerate operations of named distributions."""

from math import isclose, isnan

import numpy as np
import pytest
import scipy
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.distribution import VectorizedDistribution, point_mass
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson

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


@given(st.integers(min_value=0, max_value=500), st.floats(min_value=0.0, max_value=1.0))
def test_binomial_support_stops_at_n(n: int, p: float) -> None:
    assert tuple(map(int, Binomial(n=n, p=p).support)) == (0, n)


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


def test_point_mass_rejects_non_integer() -> None:
    with pytest.raises(TypeError):
        point_mass(2.5)  # ty: ignore[invalid-argument-type]


def test_lognormal_times_negative_still_raises() -> None:
    with pytest.raises(ValueError):
        _ = Lognormal(mean=3, var=2) * -1
