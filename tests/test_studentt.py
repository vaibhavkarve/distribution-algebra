"""Closed-form rules, summary statistics and fallbacks of Student's t distribution."""

import warnings
from collections.abc import Iterator
from math import inf, isclose, isnan, sqrt
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from distribution_algebra import Cauchy, ChiSquared, Gamma, Lognormal, Normal, P, StudentT, truncate
from distribution_algebra.config import config_context
from distribution_algebra.distribution import VectorizedDistribution

SEED = 20261225

dfs = st.floats(min_value=0.2, max_value=100.0).filter(lambda df: df != 1)
locations = st.floats(min_value=-1e3, max_value=1e3)
scales = st.floats(min_value=0.01, max_value=100.0)
nonzero = st.floats(min_value=-1e3, max_value=1e3).filter(lambda c: abs(c) > 1e-3)
students = st.builds(StudentT, df=dfs, loc=locations, scale=scales)
shapes = st.floats(min_value=0.2, max_value=50.0)


def same(x: Any, df: float, loc: float, scale: float) -> bool:
    return (
        isinstance(x, StudentT)
        and isclose(x.df, df, rel_tol=1e-12)
        and isclose(x.loc, loc, rel_tol=1e-12, abs_tol=1e-12 * scale)
        and isclose(x.scale, scale, rel_tol=1e-12)
    )


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED, sample_size=100_000):
        yield


# ---- Construction -----------------------------------------------------------------


@given(locations, scales)
@example(1.0, 2.0)
def test_one_degree_of_freedom_is_cauchy(loc: float, scale: float) -> None:
    assert StudentT(df=1, loc=loc, scale=scale) == Cauchy(loc=loc, scale=scale)
    assert StudentT(df=1.0) == Cauchy(loc=0.0, scale=1.0)


def test_defaults_are_standard() -> None:
    assert StudentT(df=3.0) == StudentT(df=3.0, loc=0.0, scale=1.0)


# ---- Exact rules -----------------------------------------------------------------


@given(students, nonzero, locations)
@example(StudentT(df=4.0, loc=1.0, scale=2.0), -2.5, 4.0)
def test_affine_map_is_student_t(x: StudentT, a: float, b: float) -> None:
    assert same(a * x + b, x.df, a * x.loc + b, abs(a) * x.scale)
    assert same(x * a - b, x.df, a * x.loc - b, abs(a) * x.scale)
    assert same(b - x, x.df, b - x.loc, x.scale)
    assert same(x / a, x.df, x.loc / a, x.scale / abs(a))
    assert same(-x, x.df, -x.loc, x.scale)


@pytest.mark.parametrize("zero", [0, 0.0])
def test_times_zero_is_zero(zero: float) -> None:
    product = StudentT(df=3.0, loc=1.0, scale=2.0) * zero
    assert isinstance(product, VectorizedDistribution)
    assert not product.sample.any()


@given(shapes, st.floats(min_value=0.01, max_value=100.0), scales)
@example(2.0, 0.5, 1.0)
def test_normal_over_root_of_gamma_is_student_t(shape: float, theta: float, var: float) -> None:
    ratio = Normal(mean=0.0, var=var) / Gamma(shape=shape, scale=theta) ** 0.5
    assume(shape != 0.5)  # df = 1 is a Cauchy, covered below.
    assert same(ratio, 2 * shape, 0.0, sqrt(var / (shape * theta)))


@given(shapes, scales)
@example(2.0, 1.0)
def test_normal_over_root_of_scaled_chi_squared_is_student_t(k: float, var: float) -> None:
    # sqrt(chi2(k) / k) is the standard divisor, giving t_k with the Normal's own scale.
    assume(k != 1)
    ratio = Normal(mean=0.0, var=var) / (ChiSquared(df=k) / k) ** 0.5
    assert same(ratio, k, 0.0, sqrt(var))
    assert same(Normal(mean=0.0, var=var) / ChiSquared(df=k) ** 0.5, k, 0.0, sqrt(var / k))
    scaled = Normal(mean=0.0, var=var) / (2 * ChiSquared(df=k)) ** 0.5
    assert same(scaled, k, 0.0, sqrt(var / (2 * k)))


def test_normal_over_root_of_chi_squared_one_is_cauchy() -> None:
    ratio = Normal(mean=0.0, var=4.0) / ChiSquared(df=1) ** 0.5
    assert ratio == Cauchy(loc=0.0, scale=2.0)


def test_normal_over_root_of_chi_squared_matches_sampling() -> None:
    exact = Normal(mean=0.0, var=1.0) / (ChiSquared(df=5) / 5) ** 0.5
    sampled = (
        Normal(mean=0.0, var=1.0).to_vectorized() / (ChiSquared(df=5).to_vectorized() / 5) ** 0.5
    )
    for t in (-3.0, -1.0, 0.0, 0.5, 2.0):
        assert abs(float(exact.cdf(t)) - float(sampled.cdf(t))) < 0.01


def _deeply_scaled_chi_squared() -> Any:
    """A Chi-squared scaled 40 times in a row, deeper than the rules look."""
    x: Any = ChiSquared(df=3)
    for _ in range(40):
        x = x / 1.01
    return x


@pytest.mark.parametrize(
    "make",
    [
        lambda: Normal(mean=1.0, var=1.0) / ChiSquared(df=3) ** 0.5,
        lambda: Normal(mean=0.0, var=1.0) / ChiSquared(df=3) ** 2,
        lambda: Normal(mean=0.0, var=1.0) / (ChiSquared(df=3) - 1) ** 0.5,
        lambda: Normal(mean=0.0, var=1.0) / (ChiSquared(df=3) / -1) ** 0.5,
        lambda: Normal(mean=0.0, var=1.0) / (Normal(mean=0.0, var=1.0) ** 2 + 1) ** 0.5,
        lambda: Normal(mean=0.0, var=1.0) / (2 * Lognormal(mean=1.0, var=1.0)) ** 0.5,
        lambda: Normal(mean=0.0, var=1.0) / _deeply_scaled_chi_squared() ** 0.5,
    ],
    ids=["off-centre", "square", "shifted", "negative scale", "not a Gamma", "scaled non-Gamma", "too deep"],
)
def test_other_ratios_are_sampled(make: Any) -> None:
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")  # Square roots of negative samples warn.
        assert isinstance(make(), VectorizedDistribution)


@pytest.mark.parametrize(
    "make",
    [
        lambda x: x + StudentT(df=4.0),
        lambda x: x + Normal(mean=0.0, var=1.0),
        lambda x: x - Normal(mean=0.0, var=1.0),
        lambda x: x * StudentT(df=4.0),
        lambda x: x / StudentT(df=4.0),
        lambda x: 1 / x,
    ],
    ids=["+t", "+Normal", "-Normal", "*t", "/t", "1/"],
)
def test_other_operations_are_sampled(make: Any) -> None:
    with np.errstate(divide="ignore", invalid="ignore"):
        assert isinstance(make(StudentT(df=3.0, loc=1.0, scale=2.0)), VectorizedDistribution)


@given(students)
@example(StudentT(df=4.0, loc=1.0, scale=2.0))
def test_same_variable_twice_is_one_variable(x: StudentT) -> None:
    assert same(x + x, x.df, 2 * x.loc, 2 * x.scale)
    assert not (x - x).sample.any()


# ---- Summaries ----------------------------------------------------------------------


@given(students)
@example(StudentT(df=0.5, loc=1.0, scale=2.0))
@example(StudentT(df=1.5, loc=1.0, scale=2.0))
@example(StudentT(df=2.0, loc=1.0, scale=2.0))
@example(StudentT(df=5.0, loc=1.0, scale=2.0))
def test_moments_follow_the_degrees_of_freedom(x: StudentT) -> None:
    assert x.median == x.mode == x.loc
    if x.df > 1:
        assert x.mean == x.loc
    else:
        assert isnan(x.mean)
    if x.df > 2:
        assert isclose(x.var, x.scale**2 * x.df / (x.df - 2), rel_tol=1e-12)
    elif x.df > 1:
        assert x.var == inf
    else:
        assert isnan(x.var)


@given(dfs, locations, scales)
@example(4.0, 1.0, 2.0)
def test_cdf_and_density_match_scipy(df: float, loc: float, scale: float) -> None:
    x = StudentT(df=df, loc=loc, scale=scale)
    reference = scipy.stats.t(df, loc, scale)
    points = np.array([loc - 3 * scale, loc, loc + 0.5 * scale, loc + 4 * scale])
    np.testing.assert_allclose(x.pdf(points), reference.pdf(points), rtol=1e-12)
    np.testing.assert_allclose(x.cdf(points), reference.cdf(points), rtol=1e-12)


def test_ci_is_wider_than_a_normal_with_the_same_scale() -> None:
    low, high = StudentT(df=3.0, scale=1.0).ci(0.95)
    assert isclose(float(high), scipy.stats.t(3).ppf(0.975), rel_tol=1e-12)
    assert float(high) > scipy.stats.norm.ppf(0.975)
    assert isclose(float(low), -float(high), rel_tol=1e-12)


# ---- Truncation --------------------------------------------------------------------


@given(st.floats(min_value=1.05, max_value=2.0), locations, scales)
@example(1.5, 1.0, 2.0)
@example(2.0, 1.0, 2.0)
def test_heavy_student_t_truncated_to_one_unbounded_side(
    df: float, loc: float, scale: float
) -> None:
    x = StudentT(df=df, loc=loc, scale=scale)
    cut = loc + 0.3 * scale
    reference = scipy.stats.t(df, loc, scale)
    for low, high in ((cut, inf), (-inf, cut)):
        t = truncate(x, low=low, high=high)
        assert t.var == inf
        # E[X; X > cut] numerically, from the tail integral of the survival function.
        if low == cut:
            tail = reference.sf(cut)
            expected = cut + scipy.integrate.quad(reference.sf, cut, inf, epsabs=1e-12)[0] / tail
        else:
            tail = reference.cdf(cut)
            expected = cut - scipy.integrate.quad(reference.cdf, -inf, cut, epsabs=1e-12)[0] / tail
        assert isclose(t.mean, expected, rel_tol=1e-4, abs_tol=1e-4 * scale)


def test_very_heavy_student_t_truncated_to_one_unbounded_side() -> None:
    x = StudentT(df=0.5, loc=1.0, scale=2.0)
    assert truncate(x, low=0.0).mean == inf
    assert truncate(x, low=0.0).var == inf
    assert truncate(x, high=0.0).mean == -inf
    assert truncate(x, high=0.0).var == inf
    assert isnan(truncate(x).mean)
    assert isnan(truncate(x).var)
    assert truncate(StudentT(df=1.5), low=-1.0, high=1.0).var < inf


# ---- Far tails -----------------------------------------------------------------------


@given(st.floats(min_value=1.05, max_value=60.0), st.floats(min_value=-300.0, max_value=-1.0))
@example(1.05, -163.0)
@example(1.5, -300.0)
@example(3.0, -300.0)
def test_quantile_and_cdf_agree_far_into_the_tails(df: float, exponent: float) -> None:
    # scipy's t.ppf stops near 7e153 and its cdf underflows past that, so they are
    # checked against each other, on both sides.
    x = StudentT(df=df, loc=1.0, scale=2.0)
    q = 10.0**exponent
    low = float(x.quantile(q))
    assert isclose(float(x.cdf(low)), q, rel_tol=1e-9)
    assert isclose(float(x.cdf(2 * x.loc - low)), 1 - q, rel_tol=1e-9)
    assert isclose(P(x > 2 * x.loc - low), q, rel_tol=1e-9)


@given(students, st.floats(min_value=-1e3, max_value=1e3))
@example(StudentT(df=4.0, loc=1.0, scale=2.0), 0.5)
def test_survival_function_complements_the_cdf(x: StudentT, point: float) -> None:
    assert isclose(float(x.cdf(point)) + P(x > point), 1.0, rel_tol=1e-12)


# The two sides of a cut put the whole distribution back together, whose variance
# is known. This pins the moments where the tail is too heavy to integrate.
@given(st.floats(min_value=2.000001, max_value=30.0), locations, scales, st.floats(-20.0, 20.0))
@example(2.00001, 2.00001, 2.00001, 0.0)
@example(2.5, 1.0, 2.0, 3.0)
@example(20.0, 1.0, 2.0, -1.0)
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_truncated_halves_add_up_to_the_variance(
    df: float, loc: float, scale: float, a: float
) -> None:
    x = StudentT(df=df, loc=loc, scale=scale)
    cut = loc + scale * a
    below, above = truncate(x, high=cut), truncate(x, low=cut)
    p = float(x.cdf(cut))
    mean = p * below.mean + (1 - p) * above.mean
    assert mean == pytest.approx(x.mean, abs=1e-6 * scale + 1e-12 * abs(loc))
    spread = p * (below.var + (below.mean - x.mean) ** 2)
    spread += (1 - p) * (above.var + (above.mean - x.mean) ** 2)
    assert spread == pytest.approx(x.var, rel=1e-5)


def test_truncating_a_barely_finite_variance_to_the_whole_line() -> None:
    x = StudentT(df=2.00001)
    whole = truncate(x, low=x.support[0], high=x.support[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (whole.mean, whole.var) == (x.mean, x.var)
