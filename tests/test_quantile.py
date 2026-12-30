#!/usr/bin/env python3
"""Check the exact `quantile` and `ci` of named distributions."""

from math import isclose
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.normal import Normal
from tests.conftest import (
    EVERY_NAMED,
    named_distributions,
    probabilities,
    rounding,
    tail_probabilities,
    with_every_named_distribution,
)

# Smallest normal float. Below it floats lose precision, and so does scipy's cdf.
TINY = float(np.finfo(np.float64).tiny)


def test_normal_quantile_known_values() -> None:
    x = Normal(mean=1.0, var=4.0)
    assert isclose(x.quantile(0.5), 1.0)
    assert isclose(x.quantile(0.975), 1.0 + 2.0 * 1.959963984540054, rel_tol=1e-12)
    low, high = x.ci(0.95)
    assert isclose(low, 1.0 - 2.0 * 1.959963984540054, rel_tol=1e-12)
    assert isclose(high, 1.0 + 2.0 * 1.959963984540054, rel_tol=1e-12)


def test_beta4_quantile_is_rescaled_beta() -> None:
    x = Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0)
    assert isclose(x.quantile(0.3), -3.0 + 10.0 * Beta(alpha=2.0, beta=5.0).quantile(0.3))


@given(named_distributions(), probabilities)
# scipy's inverse cdf returns nan this far into a Beta's lower tail...
@example(named=(Beta(alpha=3.0, beta=3.0), None), q=1e-200)
# ...and returns a value 1e5 times too small here.
@example(named=(Beta(alpha=0.5, beta=2.0), None), q=1e-9)
# scipy's betaincinv is 56 times too small here.
@example(named=(Beta(alpha=25.75, beta=1.5), None), q=1e-280)
# scipy's Binomial inverse cdf is one too small here.
@example(named=(Binomial(n=20, p=0.999999999), None), q=1e-180)
@with_every_named_distribution(q=0.3)
def test_quantile_inverts_cdf(named: tuple[Any, Any], q: float) -> None:
    # The q-quantile is the smallest x with P(X <= x) >= q.
    dist, _ = named
    low, high = (float(end) for end in dist.support)
    x = float(dist.quantile(q))
    assert low <= x <= high
    if not dist.is_continuous:
        assert float(dist.cdf(x)) >= q * (1 - 1e-12)
        assert x in (low, high) or float(dist.cdf(x - 1)) < q + 1e-12
    elif low < x < high and abs(x) >= TINY:  # The cdf crosses q at x, up to rounding.
        step = rounding(dist, x)
        assert float(dist.cdf(x - step)) <= q * (1 + 1e-9)
        assert float(dist.cdf(x + step)) >= q * (1 - 1e-9)


@given(named_distributions(), probabilities, probabilities)
@with_every_named_distribution(p=0.2, q=0.7)
def test_quantile_is_monotone(named: tuple[Any, Any], p: float, q: float) -> None:
    dist, _ = named
    p, q = sorted((p, q))
    assert dist.quantile(p) <= dist.quantile(q)


@given(named_distributions())
@with_every_named_distribution()
def test_quantile_ends_are_support(named: tuple[Any, Any]) -> None:
    dist, _ = named
    low, high = dist.support
    assert dist.quantile(0.0) == low
    assert dist.quantile(1.0) == high


@given(named_distributions())
@with_every_named_distribution()
def test_median_quantile_agrees_with_median(named: tuple[Any, Any]) -> None:
    dist, _ = named
    assert isclose(dist.quantile(0.5), dist.median, rel_tol=1e-9, abs_tol=1e-12)


@given(named_distributions(), st.floats(min_value=0.01, max_value=0.99))
@with_every_named_distribution(level=0.9)
def test_ci_holds_its_level(named: tuple[Any, Any], level: float) -> None:
    dist, _ = named
    low, high = dist.ci(level)
    assert low <= high
    # Each tail outside [low, high] holds at most (1 - level) / 2.
    # For a continuous distribution, allow for rounding the ends to floats.
    if dist.is_continuous:
        below, high = low - rounding(dist, low), high + rounding(dist, high)
    else:
        below = low - 1
    tail = (1 - level) / 2
    assert float(dist.cdf(below)) <= tail * (1 + 1e-9)
    assert float(dist.cdf(high)) >= (1 - tail) * (1 - 1e-9)


@pytest.mark.parametrize("named", EVERY_NAMED, ids=lambda named: type(named[0]).__name__)
def test_exact_ci_close_to_sampled_ci(named: tuple[Any, Any]) -> None:
    dist, _ = named
    exact = dist.ci(0.9)
    sample = dist.to_vectorized(size=200_000, rng=0)
    sampled = sample.ci(0.9)
    scale = float(sample.std)
    for e, s in zip(exact, sampled, strict=True):
        assert abs(e - s) <= 0.05 * scale + 1.0 * (not dist.is_continuous)


@given(
    st.one_of(
        st.floats(max_value=0.0, exclude_max=True, allow_nan=False),
        st.floats(min_value=1.0, exclude_min=True, allow_nan=False),
    )
)
def test_quantile_rejects_out_of_range(q: float) -> None:
    with pytest.raises(ValueError, match="Quantile"):
        Normal(mean=0.0, var=1.0).quantile(q)


@given(
    st.one_of(
        st.floats(max_value=0.0, allow_nan=False),
        st.floats(min_value=1.0, allow_nan=False),
    )
)
def test_ci_rejects_out_of_range(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        Normal(mean=0.0, var=1.0).ci(level)


@given(
    st.floats(min_value=0.2, max_value=50.0),
    st.floats(min_value=0.2, max_value=50.0),
    tail_probabilities.filter(lambda q: q < 0.5),  # Near 1 the cdf is steep at float spacing.
)
@example(alpha=25.75, beta=1.5, q=1e-280)
@example(alpha=19.0, beta=19.0, q=1e-294)  # scipy's betainc is off by 4e-4 near here.
def test_beta_quantile_matches_cdf_in_the_tail(alpha: float, beta: float, q: float) -> None:
    # The cdf at the quantile is q, even where scipy's inverse is wrong.
    dist = Beta(alpha=alpha, beta=beta)
    x = float(dist.quantile(q))
    assume(x >= TINY)  # Below it floats lose precision.
    assert isclose(float(dist.cdf(x)), q, rel_tol=1e-4)


def test_symmetric_beta_median_is_one_half() -> None:
    dist = Beta(alpha=1.117466526426536, beta=1.117466526426536)
    assert isclose(dist.median, 0.5, rel_tol=1e-12)
