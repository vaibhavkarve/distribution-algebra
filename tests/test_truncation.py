#!/usr/bin/env python3
"""Check `truncate`, `clip`, the `Truncated` distribution and every `cdf`."""

from math import exp, inf, isclose, sqrt
from typing import Any

import numpy as np
import pytest
import scipy

from distribution_algebra import (
    Beta,
    Beta4,
    Binomial,
    Exponential,
    Gamma,
    Lognormal,
    Normal,
    Poisson,
    Truncated,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
    clip,
    truncate,
)
from distribution_algebra.config import Config

SEED = 20261212


@pytest.fixture(autouse=True)
def large_sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other tests shrink the library-wide sample size; these checks need a real one.
    monkeypatch.setattr(Config, "sample_size", 100_000)
    monkeypatch.setattr(Config, "rng", np.random.default_rng(SEED))

NAMED: dict[str, tuple[UnivariateDistribution[Any], Any]] = {
    "Normal": (Normal(mean=1.0, var=4.0), scipy.stats.norm(loc=1.0, scale=2.0)),
    "Lognormal": (Lognormal(mean=2.0, var=3.0), None),
    "Beta": (Beta(alpha=2.0, beta=5.0), scipy.stats.beta(2.0, 5.0)),
    "Beta4": (
        Beta4(alpha=2.0, beta=5.0, minimum=-3.0, maximum=7.0),
        scipy.stats.beta(2.0, 5.0, loc=-3.0, scale=10.0),
    ),
    "Gamma": (Gamma(shape=2.0, scale=1.5), scipy.stats.gamma(2.0, scale=1.5)),
    "Exponential": (Exponential(rate=0.5), scipy.stats.expon(scale=2.0)),
    "Uniform": (Uniform(low=-1.0, high=3.0), scipy.stats.uniform(loc=-1.0, scale=4.0)),
    "Binomial": (Binomial(n=20, p=0.3), scipy.stats.binom(20, 0.3)),
    "Poisson": (Poisson(lam=4.5), scipy.stats.poisson(4.5)),
}
LOGNORMAL = NAMED["Lognormal"][0]
assert isinstance(LOGNORMAL, Lognormal)
NAMED["Lognormal"] = (
    LOGNORMAL,
    scipy.stats.lognorm(s=sqrt(LOGNORMAL.normal_var), scale=exp(LOGNORMAL.normal_mean)),
)


# ---- cdf of every named distribution ---------------------------------------------


@pytest.mark.parametrize("name", sorted(NAMED))
def test_cdf_matches_scipy(name: str) -> None:
    dist, reference = NAMED[name]
    points = np.array([dist.quantile(q) for q in (0.05, 0.3, 0.5, 0.8, 0.99)])
    np.testing.assert_allclose(dist.cdf(points), reference.cdf(points), rtol=1e-12)
    np.testing.assert_allclose(dist._sf(points), reference.sf(points), rtol=1e-9)
    assert isclose(dist._isf(0.2), reference.isf(0.2), rel_tol=1e-12)


@pytest.mark.parametrize("name", sorted(NAMED))
def test_default_cdf_estimates_the_exact_one(name: str) -> None:
    dist, _ = NAMED[name]
    median = dist.median
    estimate = UnivariateDistribution.cdf(dist, median)
    assert isclose(float(estimate), float(dist.cdf(median)), abs_tol=0.01)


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
    if name == "Gamma far tail":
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


def test_truncate_rejects_other_types() -> None:
    with pytest.raises(TypeError):
        truncate(3.0, low=0.0)  # ty: ignore[invalid-argument-type]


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


# ---- clip ------------------------------------------------------------------------


def test_clip_puts_point_masses_at_the_ends() -> None:
    x = Normal(mean=0.0, var=1.0)
    clipped = clip(x, -1.0, 1.0)
    assert clipped.sample.min() == -1.0
    assert clipped.sample.max() == 1.0
    assert isclose(np.mean(clipped.sample == 1.0), scipy.stats.norm.sf(1.0), abs_tol=0.01)
    assert isclose(clipped.mean, 0.0, abs_tol=0.01)


def test_insurance_payout() -> None:
    # Loss ~ Exponential with mean 1000, deductible 250, limit 1500.
    loss = Exponential(rate=1 / 1000)
    payout = clip(loss - 250, low=0, high=1500)
    # E[min(max(L - d, 0), u)] = mean * (exp(-d / mean) - exp(-(d + u) / mean)).
    expected = 1000 * (exp(-0.25) - exp(-1.75))
    assert isclose(payout.mean, expected, rel_tol=0.02)


def test_clip_with_one_end() -> None:
    x = Normal(mean=0.0, var=1.0).to_vectorized(rng=SEED)
    assert clip(x, low=0.0).sample.min() == 0.0
    assert clip(x, high=0.0).sample.max() == 0.0
    assert clip(x) is x


def test_clip_keeps_integer_bounds_discrete() -> None:
    capped = clip(Poisson(lam=3.0), high=4)
    assert not capped.is_continuous
    assert capped.sample.max() == 4
    assert clip(Poisson(lam=3.0), high=4.0).sample.dtype == np.int_


def test_clip_with_a_fractional_bound_becomes_continuous() -> None:
    capped = clip(Poisson(lam=3.0), high=4.5)
    assert capped.is_continuous
    assert capped.sample.max() == 4.5


def test_clip_validation() -> None:
    with pytest.raises(ValueError):
        clip(Normal(mean=0.0, var=1.0), 1.0, 0.0)
    with pytest.raises(TypeError):
        clip(3.0, 0.0, 1.0)  # ty: ignore[invalid-argument-type]
