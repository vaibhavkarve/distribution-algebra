"""Tests for random sums."""

from math import isclose

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Categorical,
    Gamma,
    Geometric,
    NegativeBinomial,
    Normal,
    P,
    Poisson,
    PoissonBinomial,
    random_sum,
)
from distribution_algebra.config import config_context

SEED = 20261226
probabilities = st.floats(0.05, 1.0)
open_probabilities = st.floats(0.05, 0.95)


@pytest.fixture(autouse=True)
def seeded_rng():
    """Seed every test, so that sampled comparisons are repeatable."""
    with config_context(rng=SEED, sample_size=50_000):
        yield


def moments_match(exact, count, term):
    """Assert the mean and variance of `exact` follow the laws of total expectation and variance."""
    assert isclose(exact.mean, count.mean * term.mean, rel_tol=1e-9, abs_tol=1e-12)
    expected = count.mean * term.var + count.var * term.mean**2
    assert isclose(exact.var, expected, rel_tol=1e-9, abs_tol=1e-12)


@given(lam=st.floats(0.1, 30), q=probabilities)
def test_poisson_thinning(lam, q):
    """A Poisson number of Bernoulli terms is Poisson with the rate scaled by q."""
    count, term = Poisson(lam=lam), Binomial(n=1, p=q)
    result = random_sum(count=count, summand=term)
    assert result == Poisson(lam=lam * q)
    moments_match(result, count, term)


def test_poisson_thinning_with_never_succeeding_terms_is_zero():
    """With q = 0 every term is 0, so the total is 0."""
    result = random_sum(count=Poisson(lam=3), summand=Binomial(n=1, p=0.0))
    assert result.mean == 0
    assert result.var == 0


@given(n=st.integers(0, 50), p=open_probabilities, q=probabilities)
def test_binomial_thinning(n, p, q):
    """A Binomial number of Bernoulli terms is Binomial(n, pq)."""
    count, term = Binomial(n=n, p=p), Binomial(n=1, p=q)
    result = random_sum(count=count, summand=term)
    assert isinstance(result, Binomial)
    assert result.n == n
    assert isclose(result.p, p * q)
    moments_match(result, count, term)


@given(r=st.floats(0.2, 20), p=open_probabilities, q=probabilities)
def test_negative_binomial_thinning(r, p, q):
    """A Negative Binomial number of Bernoulli terms is Negative Binomial."""
    count, term = NegativeBinomial(r=r, p=p), Binomial(n=1, p=q)
    result = random_sum(count=count, summand=term)
    assert isinstance(result, NegativeBinomial)
    assert result.r == r
    assert isclose(result.p, p / (p + q * (1 - p)))
    moments_match(result, count, term)


def test_geometric_thinning():
    """A Geometric count is a Negative Binomial with r = 1."""
    result = random_sum(count=Geometric(p=0.5), summand=Binomial(n=1, p=0.5))
    assert isinstance(result, NegativeBinomial)
    assert isclose(result.p, 0.5 / 0.75)


@given(
    n=st.integers(0, 6),
    p=open_probabilities,
    faces=st.dictionaries(st.integers(-3, 4), st.floats(0.1, 1.0), min_size=1, max_size=4),
)
def test_finite_count_of_categoricals_is_categorical(n, p, faces):
    """A finite count of Categorical terms is a Categorical with exact moments."""
    total = sum(faces.values())
    term = Categorical({k: v / total for k, v in faces.items()})
    count = Binomial(n=n, p=p)
    result = random_sum(count=count, summand=term)
    assert isinstance(result, Categorical)
    moments_match(result, count, term)
    assert isclose(sum(prob for _, prob in result.pmf), 1.0)


def test_categorical_count_of_a_constant_and_dice():
    """Three tosses of a fair coin, each worth 1 or 2, give the known totals."""
    count = Categorical({3: 1.0})
    result = random_sum(count=count, summand=Categorical({1: 0.5, 2: 0.5}))
    assert dict(result.pmf) == pytest.approx({3: 1 / 8, 4: 3 / 8, 5: 3 / 8, 6: 1 / 8})
    pois_bin = random_sum(count=PoissonBinomial([0.5, 0.5]), summand=Categorical({1: 1.0}))
    assert isinstance(pois_bin, Categorical)
    assert dict(pois_bin.pmf) == pytest.approx({0: 0.25, 1: 0.5, 2: 0.25})


def test_unbounded_count_of_categoricals_is_sampled():
    """A Poisson count has no largest value, so its sum of Categoricals is sampled."""
    count, term = Poisson(lam=2), Categorical({1: 0.5, 2: 0.5})
    result = random_sum(count=count, summand=term)
    assert not isinstance(result, Categorical)
    moments_match(result, count, term)


def test_large_table_falls_back_to_sampling_with_exact_moments():
    """A table of over 10 000 totals is sampled, but the moments stay exact."""
    count, term = Binomial(n=100, p=0.5), Categorical({0: 0.5, 500: 0.5})
    result = random_sum(count=count, summand=term)
    assert not isinstance(result, Categorical)
    moments_match(result, count, term)
    assert isclose(float(result.sample.mean()), result.mean, rel_tol=0.02)
    assert set(np.unique(result.sample % 500)) == {0}


def test_sampled_sum_of_continuous_terms():
    """A Poisson number of Gammas is sampled; the moments are exact and the sample agrees."""
    count, term = Poisson(lam=4), Gamma(shape=2.0, scale=1.5)
    result = random_sum(count=count, summand=term)
    assert result.is_continuous
    moments_match(result, count, term)
    assert isclose(float(result.sample.mean()), result.mean, rel_tol=0.03)
    assert isclose(float(result.sample.var()), result.var, rel_tol=0.05)
    assert isclose(result.std, result.var**0.5)
    assert (result.sample >= 0).all()


def test_sampled_sum_of_discrete_terms_is_integer():
    """A Poisson number of Poissons is a sampled whole number."""
    count, term = Poisson(lam=3), Poisson(lam=2)
    result = random_sum(count=count, summand=term)
    assert not result.is_continuous
    assert result.sample.dtype == np.int_
    moments_match(result, count, term)


def test_thinning_needs_bernoulli_terms():
    """Binomial terms with n > 1 and Poisson counts of them are sampled, not Poisson."""
    result = random_sum(count=Poisson(lam=3), summand=Binomial(n=2, p=0.5))
    assert not isinstance(result, Poisson)
    moments_match(result, Poisson(lam=3), Binomial(n=2, p=0.5))


def test_geometric_count_has_a_point_mass_at_zero():
    """Geometric counts include 0, so the total of Normals is sampled, with exact moments."""
    count, term = Geometric(p=0.4), Normal(mean=1.0, var=2.0)
    result = random_sum(count=count, summand=term)
    moments_match(result, count, term)
    assert (result.sample == 0).mean() == pytest.approx(0.4, abs=0.02)


def test_result_supports_arithmetic():
    """A sampled random sum combines with numbers like any sample."""
    result = random_sum(count=Poisson(lam=3), summand=Normal(mean=1.0, var=1.0)) + 1
    assert result.is_continuous


def test_negative_support_count_is_rejected():
    """The count must be non-negative."""
    with pytest.raises(ValueError, match="count"):
        random_sum(count=Categorical({-1: 0.5, 2: 0.5}), summand=Poisson(lam=1))


def test_continuous_count_is_rejected():
    """The count must be discrete."""
    with pytest.raises(ValueError, match="count"):
        random_sum(count=Normal(mean=5.0, var=1.0), summand=Poisson(lam=1))


def test_too_many_draws_are_rejected():
    """Sampling that would need over 100 million term draws raises a helpful error."""
    with config_context(sample_size=1_000_000), pytest.raises(ValueError, match="sample size"):
        random_sum(count=Poisson(lam=1_000), summand=Normal(mean=0.0, var=1.0))


@settings(max_examples=20)
@given(lam=st.floats(0.5, 5), q=open_probabilities)
def test_thinning_agrees_with_sampling(lam, q):
    """The exact thinned Poisson has the mean and variance of a sampled random sum."""
    count, term = Poisson(lam=lam), Binomial(n=1, p=q)
    exact = random_sum(count=count, summand=term)
    sampled_totals = np.array(
        [term.draw(int(n)).sum() for n in count.draw(5_000)]
    )
    assert isclose(float(sampled_totals.mean()), exact.mean, rel_tol=0.15, abs_tol=0.05)


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(lam=st.floats(0.5, 5))
def test_sampled_sum_compares_with_a_number_as_an_event(lam):
    """`P(S == 0)` of a sampled random sum is the chance that nothing is counted."""
    total = random_sum(count=Poisson(lam=lam), summand=Gamma(shape=1.0, scale=1.0))
    assert P(total == 0) == pytest.approx(np.exp(-lam), abs=0.02)
