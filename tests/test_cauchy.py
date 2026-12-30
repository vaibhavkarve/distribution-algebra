"""Closed-form rules, summary statistics and fallbacks of the Cauchy distribution."""

from collections.abc import Iterator
from math import atan, inf, isclose, isnan, log1p, pi, sqrt
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from distribution_algebra import Cauchy, Normal, P, truncate
from distribution_algebra.config import config_context
from distribution_algebra.distribution import VectorizedDistribution

SEED = 20261213

locations = st.floats(min_value=-1e3, max_value=1e3)
scales = st.floats(min_value=0.01, max_value=100.0)
nonzero = st.floats(min_value=-1e3, max_value=1e3).filter(lambda c: abs(c) > 1e-3)
cauchys = st.builds(Cauchy, loc=locations, scale=scales)


def same(x: Any, loc: float, scale: float) -> bool:
    return (
        isinstance(x, Cauchy)
        and isclose(x.loc, loc, rel_tol=1e-12, abs_tol=1e-12 * scale)
        and isclose(x.scale, scale, rel_tol=1e-12)
    )


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED, sample_size=100_000):
        yield


# ---- Exact rules -----------------------------------------------------------------


@given(cauchys, cauchys)
@example(Cauchy(loc=1.0, scale=2.0), Cauchy(loc=-3.0, scale=0.5))
def test_independent_cauchys_add_and_subtract(x: Cauchy, y: Cauchy) -> None:
    assert same(x + y, x.loc + y.loc, x.scale + y.scale)
    assert same(x - y, x.loc - y.loc, x.scale + y.scale)


@given(cauchys, nonzero, locations)
@example(Cauchy(loc=1.0, scale=2.0), -2.5, 4.0)
def test_affine_map_is_cauchy(x: Cauchy, a: float, b: float) -> None:
    assert same(a * x + b, a * x.loc + b, abs(a) * x.scale)
    assert same(x * a - b, a * x.loc - b, abs(a) * x.scale)
    assert same(b - x, b - x.loc, x.scale)
    assert same(x / a, x.loc / a, x.scale / abs(a))
    assert same(-x, -x.loc, x.scale)


@given(cauchys, nonzero, st.floats(min_value=-1e3, max_value=1e3))
@example(Cauchy(loc=1.0, scale=2.0), 3.0, 0.5)
@example(Cauchy(loc=1.0, scale=2.0), -3.0, -0.5)
def test_number_over_cauchy_has_the_right_cdf(x: Cauchy, c: float, t: float) -> None:
    # Checked against probabilities of X itself, not against the formula: for c > 0,
    # c / X <= t means X < 0 or X >= c / t when t > 0, and c / t <= X < 0 when t < 0.
    # For c < 0 use c / X = (-c) / (-X).
    ratio = c / x
    assert isinstance(ratio, Cauchy)
    base = scipy.stats.cauchy(x.loc if c > 0 else -x.loc, x.scale)
    assume(abs(t) > 1e-200)  # So that c / t is a finite float.
    if t > 0:
        expected = base.cdf(0.0) + base.sf(abs(c) / t)
    else:
        expected = base.cdf(0.0) - base.cdf(abs(c) / t)
    assert isclose(float(ratio.cdf(t)), expected, rel_tol=1e-9, abs_tol=1e-12)


@given(scales)
@example(2.0)
def test_reciprocal_of_a_centered_cauchy(scale: float) -> None:
    assert same(1 / Cauchy(loc=0.0, scale=scale), 0.0, 1 / scale)


@given(cauchys, st.integers(min_value=1, max_value=200))
@example(Cauchy(loc=1.0, scale=2.0), 100)
def test_average_of_independent_copies_is_as_spread_as_one(x: Cauchy, n: int) -> None:
    copies = [Cauchy(loc=x.loc, scale=x.scale) for _ in range(n)]
    assert same(sum(copies) / n, x.loc, x.scale)


@given(scales, scales)
@example(4.0, 0.25)
def test_ratio_of_centered_normals_is_cauchy(var1: float, var2: float) -> None:
    ratio = Normal(mean=0.0, var=var1) / Normal(mean=0.0, var=var2)
    assert same(ratio, 0.0, sqrt(var1) / sqrt(var2))


def test_ratio_of_standard_normals_matches_sampling() -> None:
    ratio = Normal(mean=0.0, var=1.0) * (1 / Normal(mean=0.0, var=1.0))
    assert isinstance(ratio, VectorizedDistribution)
    exact = Normal(mean=0.0, var=1.0) / Normal(mean=0.0, var=1.0)
    for t in (-3.0, -1.0, 0.0, 0.5, 2.0):
        assert abs(float(ratio.cdf(t)) - float(exact.cdf(t))) < 0.01


def test_ratio_of_normals_off_center_is_sampled() -> None:
    assert isinstance(Normal(mean=1.0, var=1.0) / Normal(mean=0.0, var=1.0), VectorizedDistribution)


@pytest.mark.parametrize("zero", [0, 0.0])
def test_times_zero_is_zero(zero: float) -> None:
    product = Cauchy(loc=1.0, scale=2.0) * zero
    assert isinstance(product, VectorizedDistribution)
    assert not product.sample.any()


@pytest.mark.parametrize(
    "make",
    [
        lambda x: x + Normal(mean=0.0, var=1.0),
        lambda x: x - Normal(mean=0.0, var=1.0),
        lambda x: x * Cauchy(loc=0.0, scale=1.0),
        lambda x: x / Cauchy(loc=0.0, scale=1.0),
        lambda x: 0 / x,
        lambda x: x**2,
    ],
    ids=["+Normal", "-Normal", "*Cauchy", "/Cauchy", "0/", "**2"],
)
def test_other_operations_are_sampled(make: Any) -> None:
    with np.errstate(divide="ignore", invalid="ignore"):
        assert isinstance(make(Cauchy(loc=1.0, scale=2.0)), VectorizedDistribution)


# ---- One variable used more than once --------------------------------------------


@given(cauchys)
@example(Cauchy(loc=1.0, scale=2.0))
def test_same_variable_twice_is_one_variable(x: Cauchy) -> None:
    # X + X is 2X, twice as wide; two independent copies would be the same width.
    assert same(x + x, 2 * x.loc, 2 * x.scale)
    assert not (x - x).sample.any()
    # (X + 1) - X is the number 1, not a wider Cauchy.
    np.testing.assert_allclose(((x + 1) - x).sample, 1.0, atol=1e-9 * abs(x.loc) + 1e-12)


# ---- Summaries ----------------------------------------------------------------------


@given(cauchys)
@example(Cauchy(loc=1.0, scale=2.0))
def test_mean_and_variance_are_undefined(x: Cauchy) -> None:
    assert isnan(x.mean)
    assert isnan(x.var)
    assert x.median == x.mode == x.loc


@given(cauchys)
@example(Cauchy(loc=1.0, scale=2.0))
def test_half_the_probability_lies_within_one_scale(x: Cauchy) -> None:
    low, high = x.ci(0.5)
    assert isclose(float(low), x.loc - x.scale, rel_tol=1e-9, abs_tol=1e-9 * x.scale)
    assert isclose(float(high), x.loc + x.scale, rel_tol=1e-9, abs_tol=1e-9 * x.scale)
    assert isclose(P(x > x.loc + x.scale), 0.25, rel_tol=1e-9)


@given(cauchys)
@example(Cauchy(loc=1.0, scale=2.0))
def test_extreme_quantiles_clip_to_the_support(x: Cauchy) -> None:
    low, high = x.support
    assert x.quantile(0.0) == low
    assert x.quantile(1.0) == high
    assert x.quantile(1e-310) == low


# ---- Truncation --------------------------------------------------------------------


def test_truncation_to_one_unbounded_side_has_an_infinite_mean() -> None:
    x = Cauchy(loc=1.0, scale=2.0)
    assert truncate(x, low=0.0).mean == inf
    assert truncate(x, low=0.0).var == inf
    assert truncate(x, high=0.0).mean == -inf
    assert truncate(x, high=0.0).var == inf
    assert isnan(truncate(x).mean)
    assert isnan(truncate(x).var)


def _log1p_square(z: float) -> float:
    """log(1 + z**2), without overflow for large z."""
    return 2 * np.log(abs(z)) + log1p(z**-2) if abs(z) > 1 else log1p(z * z)


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(cauchys, st.floats(min_value=-1e6, max_value=1e6), st.floats(min_value=1e-2, max_value=1e6))
@example(Cauchy(loc=1.0, scale=2.0), -1.0, 5.0)
def test_truncation_to_an_interval_matches_the_closed_form(
    x: Cauchy, low: float, width: float
) -> None:
    # On the standardized scale z = (x - x0) / scale, the truncated Cauchy has
    # E[Z] = log((1 + b^2) / (1 + a^2)) / (2 pi M) and
    # E[Z^2] = ((b - atan b) - (a - atan a)) / (pi M), with M = (atan b - atan a) / pi.
    a, b = (low - x.loc) / x.scale, (low + width - x.loc) / x.scale
    # atan(b) - atan(a), without cancellation when a and b are far out on one side.
    mass = (atan((b - a) / (1 + a * b)) if a * b > -1 else atan(b) - atan(a)) / pi
    assume(mass > 1e-9 and b - a > 1e-6 * max(abs(a), abs(b)))
    mean_z = (_log1p_square(b) - _log1p_square(a)) / (2 * pi * mass)
    var_z = ((b - atan(b)) - (a - atan(a))) / (pi * mass) - mean_z**2
    # The closed form for the variance subtracts two nearly equal numbers when the
    # interval is narrow and far out, so it is only a check where it keeps precision.
    assume(var_z > 1e-3 * mean_z**2)
    t = truncate(x, low, low + width)
    assert isclose(t.mean, x.loc + x.scale * mean_z, rel_tol=1e-6, abs_tol=1e-6 * width)
    assert isclose(t.var, x.scale**2 * var_z, rel_tol=1e-5)
