#!/usr/bin/env python3
"""Check `truncate`, the `Truncated` distribution and every `cdf`."""

from collections.abc import Iterator
from math import exp, inf, isclose, isinf, isnan, sqrt
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    ChiSquared,
    Exponential,
    Gamma,
    Lognormal,
    Normal,
    Pareto,
    Poisson,
    StudentT,
    Truncated,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
    Weibull,
    truncate,
)
from distribution_algebra.config import config_context
from tests.conftest import (
    inner_probabilities,
    named_distributions,
    rounding,
    with_every_named_distribution,
)

SEED = 20261212

# The two properties that integrate a truncated distribution are slow, so they try
# 30% of the profile's examples: 30 by default, 1,500 with the thorough profile.
slow_property = settings(max_examples=max(10, settings().max_examples * 3 // 10))


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED):
        yield

@given(named_distributions(), inner_probabilities)
@with_every_named_distribution(q=0.3)
def test_cdf_matches_scipy(named: tuple[Any, Any], q: float) -> None:
    dist, reference = named
    x = float(dist.quantile(q))
    # Up to rounding x, which matters where the density is steep.
    step = rounding(dist, x) if dist.is_continuous else 0.0
    cdf = float(dist.cdf(x))
    assert float(reference.cdf(x - step)) - 1e-12 <= cdf <= float(reference.cdf(x + step)) + 1e-12


@given(named_distributions(), st.floats(min_value=0.5, max_value=0.999))
@with_every_named_distribution(p=0.9)
def test_upper_tail_truncation_matches_scipy(named: tuple[Any, Any], p: float) -> None:
    # X given X > its p-quantile, checked against scipy's conditional cdf.
    dist, reference = named
    low = float(dist.quantile(p))
    if not dist.is_continuous:
        low += 1  # P(X >= q) can exceed 1/2 at a discrete quantile q; start above it.
    above = reference.sf(low) if dist.is_continuous else reference.sf(low - 1)
    # Some probability must be left above `low`.
    assume(above > 0 and low < float(dist.support[1]))
    kept = truncate(dist, low=low)
    for q in (0.2, 0.5, 0.9):
        x = float(kept.quantile(q))
        step = rounding(dist, x) if dist.is_continuous else 0.0
        smallest = 1 - reference.sf(x - step) / above
        largest = 1 - reference.sf(x + step) / above
        assert smallest - 1e-9 <= float(kept.cdf(x)) <= largest + 1e-9
        if dist.is_continuous:  # And x is the right quantile.
            assert smallest - 1e-9 <= q <= largest + 1e-9


@slow_property
@given(named_distributions())
# Densities infinite at an end of the support, which numerical integration over x
# got wrong (an infinite mean, or a variance off by 0.02%).
@example(named=(Beta(alpha=2.0, beta=0.1), None))
@example(named=(Gamma(shape=0.2, scale=1.0), None))
# A narrow tail to infinity, far thinner than one unit.
@example(named=(Weibull(shape=15.0, scale=0.015625), None))
@with_every_named_distribution()
def test_truncating_to_the_whole_support_changes_nothing(named: tuple[Any, Any]) -> None:
    dist, _ = named
    whole = truncate(dist)
    assert isclose(whole.mass, 1.0, rel_tol=1e-12)
    if isnan(dist.mean):  # A Cauchy has neither a mean nor a variance, truncated or not.
        assert isnan(whole.mean)
        assert isnan(whole.var)
        return
    if isinf(dist.mean):  # A heavy Pareto has neither one finite.
        assert (whole.mean, whole.var) == (dist.mean, dist.var)
        return
    std = sqrt(dist.var)
    assert abs(whole.mean - dist.mean) <= 1e-5 * std
    assert isclose(whole.var, dist.var, rel_tol=1e-6)


@slow_property
@given(named_distributions(), inner_probabilities, inner_probabilities)
# A heavy upper tail, cut off far out, where the inverse cdf rises too steeply to
# integrate.
@example(named=(Lognormal(mean=1.0, var=11.0), None), p=0.5, q=0.9999999999999999)
# A tail so heavy that the last piece spans ten orders of magnitude, which numerical
# integration over x on a linear scale did not converge on.
@example(named=(StudentT(df=1.0625), None), p=0.5, q=0.9999999999999998)
# `quad` cannot reach its tolerance for rounding, and must not warn about it.
@example(named=(Beta(alpha=15.0, beta=1.0), None), p=0.75, q=10**-10.875)
@with_every_named_distribution(p=0.1, q=0.8)
def test_truncated_summaries_stay_in_the_interval(
    named: tuple[Any, Any], p: float, q: float
) -> None:
    dist, _ = named
    low, high = sorted((float(dist.quantile(p)), float(dist.quantile(q))))
    # Leave out intervals only a few thousand floats wide, where the inverse cdf is a
    # staircase that numerical integration cannot resolve.
    assume(high - low > 1e-6 * max(abs(low), abs(high), 1.0))
    # A Cauchy's quantiles reach 1e300 far in its tails. Numerical integration of
    # its moments copes with ends up to about 1e30, not with ends beyond 1e60.
    assume(max(abs(low), abs(high)) < 1e20)
    try:
        t = truncate(dist, low, high)
    except ValueError:  # A discrete distribution may have no value in [low, high].
        return
    assert low <= t.mean <= high
    assert low <= t.median <= high
    assert 0 <= t.var <= ((high - low) / 2) ** 2 * (1 + 1e-9)


def test_cdf_accepts_a_number_or_an_array() -> None:
    x = Normal(mean=0.0, var=1.0)
    assert float(x.cdf(0.0)) == 0.5
    assert x.cdf([0.0, 0.0]).shape == (2,)


# ---- Truncated: agreement with scipy where scipy has the answer ----------------


def test_truncated_normal_matches_scipy() -> None:
    t = truncate(Normal(mean=170.0, var=100.0), low=185.0)
    reference = scipy.stats.truncnorm(1.5, inf, loc=170.0, scale=10.0)
    assert isinstance(t, Truncated)
    assert isclose(t.mean, reference.mean(), rel_tol=1e-12)
    assert isclose(t.var, reference.var(), rel_tol=1e-12)
    assert isclose(t.median, reference.median(), rel_tol=1e-12)
    assert isclose(t.mass, scipy.stats.norm.sf(1.5), rel_tol=1e-12)
    np.testing.assert_allclose(t.cdf([186.0, 195.0]), reference.cdf([186.0, 195.0]))
    np.testing.assert_allclose(t.pdf(np.array([186.0, 195.0])), reference.pdf([186.0, 195.0]))
    assert t.mode == 185.0


@given(
    st.floats(min_value=-50.0, max_value=50.0),
    st.floats(min_value=0.5, max_value=5.0),
    st.floats(min_value=-45.0, max_value=45.0),
    st.floats(min_value=0.1, max_value=3.0),
    inner_probabilities,
)
@example(0.0, 1.0, -40.0, 2.0, 0.5)
@example(0.0, 1.0, 38.0, 2.0, 0.5)
@example(41.99999999999999, 0.5, 44.99999999999999, 1.0, 2.2250738585072014e-308)
def test_truncated_normal_cdf_is_exact_when_the_interval_has_no_base_mass(
    mean: float, std: float, z_low: float, width: float, q: float
) -> None:
    # Beyond about 38 standard deviations the base's cdf rounds to 0 or 1, so only the
    # truncated Normal's own formula still gives the right answer.
    low, high = mean + z_low * std, mean + (z_low + width) * std
    t = truncate(Normal(mean=mean, var=std**2), low=low, high=high)
    reference = scipy.stats.truncnorm(z_low, z_low + width, loc=mean, scale=std)
    x = float(reference.ppf(q))
    # x can only be a float, and the density is so high here that one unit in the last place
    # of x moves the cdf by more than 1e-12.
    slack = float(reference.pdf(x)) * rounding(t, x)
    assert isclose(float(t.cdf(x)), q, rel_tol=1e-9, abs_tol=1e-12 + slack)
    np.testing.assert_allclose(
        t.cdf([low, x, high]), reference.cdf([low, x, high]), rtol=1e-9, atol=1e-12
    )


def test_truncated_normal_far_in_the_tail_stays_exact() -> None:
    # P(Z > 40) underflows to 0, but the truncated Normal is still well defined.
    t = truncate(Normal(mean=0.0, var=1.0), low=40.0)
    assert isclose(t.mean, scipy.stats.truncnorm(40.0, inf).mean(), rel_tol=1e-12)
    assert t.to_vectorized(rng=SEED).sample.min() >= 40.0
    assert np.isfinite(t.pdf(np.array([40.0, 40.1]))).all()


def test_half_normal() -> None:
    t = truncate(Normal(mean=0.0, var=1.0), low=0.0)
    assert isclose(t.mean, sqrt(2 / np.pi), rel_tol=1e-12)
    assert isclose(t.var, 1 - 2 / np.pi, rel_tol=1e-12)


def test_truncated_exponential_is_memoryless() -> None:
    t = truncate(Exponential(rate=0.5), low=3.0)
    assert isclose(t.mean, 3.0 + 2.0, rel_tol=1e-9)
    assert isclose(t.var, 4.0, rel_tol=1e-9)


def test_truncated_exponential_far_in_the_tail() -> None:
    # 1 - cdf(50) is 0 in floating point, so this needs the survival function.
    t = truncate(Exponential(rate=1.0), low=50.0)
    assert isclose(t.mean, 51.0, rel_tol=1e-9)
    assert isclose(t.median, 50.0 + np.log(2), rel_tol=1e-9)


def test_truncated_uniform_is_uniform() -> None:
    t = truncate(Uniform(low=0.0, high=10.0), 2.0, 5.0)
    assert isclose(t.mean, 3.5)
    assert isclose(t.var, 9 / 12)
    assert isclose(t.quantile(0.25), 2.75)


def test_zero_truncated_poisson() -> None:
    lam = 3.0
    t = truncate(Poisson(lam=lam), low=1)
    mean = lam / (1 - exp(-lam))
    assert isclose(t.mean, mean, rel_tol=1e-12)
    assert isclose(t.var, mean * (1 + lam - mean), rel_tol=1e-12)
    assert t.support[0] == 1
    assert float(t.cdf(0)) == 0.0
    assert isclose(float(t.cdf(1)), lam * exp(-lam) / (1 - exp(-lam)), rel_tol=1e-12)
    assert t.quantile(0.0) == 1


def test_discrete_truncation_to_a_single_value() -> None:
    t = truncate(Binomial(n=10, p=0.5), 3, 3)
    assert t.mean == 3.0
    assert t.var == 0.0
    assert set(t.to_vectorized(rng=SEED).sample) == {3}


def test_discrete_truncation_far_in_the_tail() -> None:
    t = truncate(Poisson(lam=3.0), low=30)
    assert t.quantile(0.5) == 30
    assert 30.0 < t.mean < 30.2


def test_large_discrete_truncation_is_fast_and_right() -> None:
    t = truncate(Binomial(n=10**7, p=0.5), high=5 * 10**6)
    reference = scipy.stats.binom(10**7, 0.5)
    k = np.arange(4_990_000, 5_000_001)
    weights = reference.pmf(k)
    assert isclose(t.mean, np.dot(k, weights) / weights.sum(), rel_tol=1e-9)


# ---- Truncated: agreement with sampling for every named base --------------------

CASES: dict[str, tuple[UnivariateDistribution[Any], float, float]] = {
    "Normal two-sided": (Normal(mean=1.0, var=4.0), -1.0, 2.0),
    "Lognormal upper": (Lognormal(mean=2.0, var=3.0), -inf, 1.5),
    "Beta": (Beta(alpha=2.0, beta=5.0), 0.1, 0.4),
    "Beta4": (Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0), 0.0, inf),
    "Gamma": (Gamma(shape=2.0, scale=1.5), 1.0, 4.0),
    "Gamma far tail": (Gamma(shape=2.0, scale=1.5), 25.0, inf),
    "ChiSquared": (ChiSquared(df=3), 1.0, 6.0),
    "ChiSquared far tail": (ChiSquared(df=3), 80.0, inf),
    "Exponential": (Exponential(rate=0.5), 1.0, 3.0),
    "Uniform": (Uniform(low=-1.0, high=3.0), 0.0, 1.0),
    "Binomial": (Binomial(n=20, p=0.3), 2, 9),
    "Poisson": (Poisson(lam=4.5), 1.5, inf),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_moments_match_its_own_sample(name: str) -> None:
    base, low, high = CASES[name]
    t = truncate(base, low, high)
    sample = t.to_vectorized(size=200_000, rng=SEED).sample
    assert sample.min() >= low
    assert sample.max() <= high
    assert sample.dtype == base.to_vectorized(size=1).sample.dtype
    std = sqrt(t.var)
    assert abs(sample.mean() - t.mean) < 5 * std / sqrt(len(sample))
    assert isclose(sample.var(), t.var, rel_tol=0.03)
    for q in (0.1, 0.5, 0.9):
        x = t.quantile(q)
        if t.is_continuous:
            assert isclose(float(t.cdf(x)), q, abs_tol=1e-6)
        else:  # The smallest value whose cdf reaches q.
            assert float(t.cdf(x - 1)) < q <= float(t.cdf(x))


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_moments_match_conditioning_the_base_sample(name: str) -> None:
    base, low, high = CASES[name]
    if name.endswith("far tail"):
        pytest.skip("Too rare to condition on with a plain sample.")
    sample = base.to_vectorized(size=400_000, rng=SEED).sample
    kept = sample[(sample >= low) & (sample <= high)]
    t = truncate(base, low, high)
    assert isclose(len(kept) / len(sample), t.mass, rel_tol=0.02)
    assert abs(kept.mean() - t.mean) < 5 * sqrt(t.var / len(kept))


@pytest.mark.parametrize("name", sorted(CASES))
def test_truncated_pdf_integrates_to_one(name: str) -> None:
    base, low, high = CASES[name]
    t = truncate(base, low, high)
    support_low, support_high = (float(end) for end in t.support)
    if not t.is_continuous:
        values = np.arange(int(support_low), min(int(support_high), 1000) + 1)
        assert isclose(t.pdf(values).sum(), 1.0, rel_tol=1e-9)
        return
    upper = min(support_high, float(t.quantile(1 - 1e-12)))
    total = scipy.integrate.quad(lambda x: float(t.pdf(np.array(x))), support_low, upper)[0]
    assert isclose(total, 1.0, rel_tol=1e-6)


def test_pdf_is_zero_outside_the_interval() -> None:
    t = truncate(Normal(mean=0.0, var=1.0), -1.0, 1.0)
    assert list(t.pdf(np.array([-2.0, 2.0]))) == [0.0, 0.0]
    assert list(t.cdf([-2.0, 2.0])) == [0.0, 1.0]


# ---- Truncated: algebra ----------------------------------------------------------


def test_affine_maps_of_a_truncated_normal_stay_exact() -> None:
    t = truncate(Normal(mean=0.0, var=1.0), low=0.0)
    assert 2 * t + 1 == Truncated(base=Normal(mean=1.0, var=4.0), low=1.0, high=inf)
    assert -t == Truncated(base=Normal(mean=0.0, var=1.0), low=-inf, high=0.0)
    assert t / 2 - 1 == Truncated(base=Normal(mean=-1.0, var=0.25), low=-1.0, high=inf)
    assert t + t == 2 * t


def test_affine_moments_agree_with_the_rule() -> None:
    t = truncate(Gamma(shape=2.0, scale=1.5), 1.0, 4.0)
    scaled = 3 * t
    assert isinstance(scaled, Truncated)
    assert isclose(scaled.mean, 3 * t.mean, rel_tol=1e-9)
    assert isclose(scaled.var, 9 * t.var, rel_tol=1e-9)


def test_affine_map_without_an_exact_rule_is_sampled() -> None:
    t = truncate(Poisson(lam=3.0), low=1)
    assert isinstance(t * 2, VectorizedDistribution)
    assert isinstance(t * 0, VectorizedDistribution)


def test_truncated_combines_with_other_distributions() -> None:
    t = truncate(Normal(mean=0.0, var=1.0), low=0.0)
    total = t + Normal(mean=0.0, var=1.0)
    assert isinstance(total, VectorizedDistribution)
    assert isclose(total.mean, sqrt(2 / np.pi), abs_tol=0.02)


def test_truncating_twice_narrows_the_interval() -> None:
    once = truncate(Normal(mean=0.0, var=1.0), low=-1.0, high=2.0)
    assert truncate(once, low=0.0, high=3.0) == Truncated(
        base=Normal(mean=0.0, var=1.0), low=0.0, high=2.0
    )


def test_truncated_equality_and_hashing() -> None:
    a = truncate(Normal(mean=0.0, var=1.0), low=0.0)
    b = truncate(Normal(mean=0.0, var=1.0), low=0)
    assert a == b
    assert hash(a) == hash(b)
    assert a != truncate(Normal(mean=0.0, var=1.0), low=1.0)


# ---- Truncated: validation -------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: truncate(Normal(mean=0.0, var=1.0), 1.0, 0.0),
        lambda: truncate(Normal(mean=0.0, var=1.0), 1.0, 1.0),
        lambda: truncate(Uniform(low=0.0, high=1.0), 2.0, 3.0),
        lambda: truncate(Poisson(lam=3.0), 1.2, 1.8),
        lambda: truncate(VectorizedDistribution(sample=np.zeros(5), is_continuous=True), low=1),
    ],
)
def test_impossible_truncations_raise(make: Any) -> None:
    with pytest.raises(ValueError):
        make()


# ---- truncate on samples ---------------------------------------------------------


def test_truncating_a_sample_conditions_it() -> None:
    total = Normal(mean=0.0, var=1.0) + Normal(mean=0.0, var=1.0)
    assert isinstance(total, Normal)
    sampled = total.to_vectorized(rng=SEED)
    positive = truncate(sampled, low=0.0)
    assert isinstance(positive, VectorizedDistribution)
    assert len(positive.sample) == len(sampled.sample)
    assert positive.sample.min() >= 0.0
    assert isclose(positive.mean, 2 / sqrt(np.pi), rel_tol=0.02)


def test_truncating_a_discrete_sample_keeps_it_discrete() -> None:
    sampled = Poisson(lam=3.0).to_vectorized(rng=SEED)
    kept = truncate(sampled, 1, 4)
    assert not kept.is_continuous
    assert set(kept.sample) <= {1, 2, 3, 4}


def test_truncated_chi_squared_matches_scipy() -> None:
    t = truncate(ChiSquared(df=3), 1.0, 6.0)
    reference = scipy.stats.chi2(3)
    mean = reference.expect(lb=1.0, ub=6.0, conditional=True)
    second = reference.expect(lambda x: x**2, lb=1.0, ub=6.0, conditional=True)
    assert isclose(t.mean, mean, rel_tol=1e-9)
    assert isclose(t.var, second - mean**2, rel_tol=1e-7)
    assert isclose(t.mass, reference.cdf(6.0) - reference.cdf(1.0), rel_tol=1e-12)


def test_truncated_moments_of_a_very_heavy_tail_far_out() -> None:
    t = StudentT(df=1.0625)
    kept = truncate(t, low=float(t.quantile(0.5)), high=float(t.quantile(0.9999999999999998)))
    # Reference values from 50-digit integration.
    assert isclose(kept.mean, 9.540594494106633, rel_tol=1e-9)
    assert isclose(kept.var, 17477063984711.24, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("low_q", "high_q", "mean", "var"),
    [
        (0.5, 0.9999999999999998, 1.2060290789141013, 3.539807488679568),
        (1e-12, 0.9999999, -9.208466348241293e-05, 4.831768160053537),
    ],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_student_t_moments_on_a_very_wide_interval(
    low_q: float, high_q: float, mean: float, var: float, sign: int
) -> None:
    """The reference values are 50-digit integrals."""
    t = StudentT(df=2.5)
    low, high = sorted((sign * float(t.quantile(low_q)), sign * float(t.quantile(high_q))))
    kept = truncate(t, low=low, high=high)
    assert kept.mean == pytest.approx(sign * mean, rel=1e-9)
    assert kept.var == pytest.approx(var, rel=1e-9)


@given(st.floats(min_value=1.2, max_value=6.0), st.floats(min_value=1.0, max_value=15.0))
@example(shape=1.5, digits=15.0)
def test_pareto_mean_far_into_the_tail(shape: float, digits: float) -> None:
    high = float(Pareto(shape=shape, scale=1.0).quantile(1.0 - 10.0**-digits))
    # The integrals of the Pareto density and of x times it, from 1 to `high`.
    mass = 1.0 - high**-shape
    first = shape / (shape - 1.0) * (1.0 - high ** (1.0 - shape))
    kept = truncate(Pareto(shape=shape, scale=1.0), high=high)
    assert kept.mean == pytest.approx(first / mass, rel=1e-9)


# So far from zero the draws land on few floats, and `quad` warns of roundoff.
@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_truncated_moments_of_a_narrow_distribution_far_from_zero() -> None:
    far = Beta4(alpha=0.05, beta=0.05, minimum=1e8, maximum=1e8 + 1.0)
    near = Beta4(alpha=0.05, beta=0.05, minimum=0.0, maximum=1.0)
    kept = truncate(far, high=1e8 + 0.5)
    reference = truncate(near, high=0.5)
    assert kept.mean - 1e8 == pytest.approx(reference.mean, rel=1e-5)
    assert kept.var == pytest.approx(reference.var, rel=1e-5)
