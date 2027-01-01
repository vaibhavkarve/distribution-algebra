"""Tests for random sums."""

from copy import copy
from math import isclose

import attr
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Categorical,
    Cauchy,
    ChiSquared,
    Exponential,
    Gamma,
    Geometric,
    Lognormal,
    NegativeBinomial,
    Normal,
    P,
    Pareto,
    Poisson,
    PoissonBinomial,
    Uniform,
    UnivariateDistribution,
    Weibull,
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


@attr.frozen
class EstimatedQuantiles(UnivariateDistribution[np.float64]):
    """A user-defined standard Uniform with no exact cdf or quantile."""

    mean: float = 0.5
    var: float = 1 / 12
    median: float = 0.5
    mode: float = 0.5

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The unit interval."""
        return np.float64(0), np.float64(1)

    def draw(self, size, rng=None):
        """Draw uniform values."""
        return Uniform(low=0, high=1).draw(size, rng)

    def pdf(self, linspace):
        """Return the uniform density."""
        return Uniform(low=0, high=1).pdf(linspace)


def test_a_count_that_is_always_zero_is_an_atom():
    """With no terms at all, the total is exactly 0."""
    total = random_sum(count=Categorical({0: 1.0}), summand=Gamma(shape=2.0, scale=1.0))
    assert total.cdf(np.array([-1.0, 0.0, 1.0])) == pytest.approx([0, 1, 1])
    assert total.pdf(np.array([1.0])) == pytest.approx([0])
    assert total.quantile(0.5) == 0


def test_grid_far_from_zero():
    """A large count puts the whole grid far from the atom at 0."""
    total = random_sum(count=Poisson(lam=1000), summand=Uniform(low=1.0, high=2.0))
    assert total.error_bound is not None
    assert total.cdf(0.0) == pytest.approx(0, abs=1e-12)
    assert total.quantile(0.5) == pytest.approx(total.mean, rel=0.001)


def geometric_of_exponentials(x, p, scale):
    """Return the exact cdf of a Geometric number of Exponential terms, for x >= 0."""
    return 1 - (1 - p) * np.exp(-p * np.asarray(x) / scale)


@given(p=st.floats(0.05, 0.9), scale=st.floats(0.01, 100.0))
@example(p=0.4, scale=2.0)
def test_series_of_exponentials_matches_the_closed_form(p, scale):
    """A Geometric number of Exponentials is an atom at 0 plus an Exponential."""
    with config_context(sample_size=100):
        total = random_sum(count=Geometric(p=p), summand=Exponential(rate=1 / scale))
    x = scale / p * np.array([0.0, 0.1, 1.0, 3.0])
    assert total.error_bound < 1e-7
    assert total.cdf(x) == pytest.approx(geometric_of_exponentials(x, p, scale), abs=1e-7)
    density = (1 - p) * p / scale * np.exp(-p * x[1:] / scale)
    assert total.pdf(x[1:]) == pytest.approx(density, rel=1e-6)
    assert total.atom_at_zero == pytest.approx(p)
    assert total.cdf(-1.0) == 0


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(p=st.floats(0.2, 0.9), scale=st.floats(0.1, 10.0))
@example(p=0.4, scale=2.0)
def test_grid_is_within_its_error_bound(p, scale):
    """A Weibull with shape 1 is an Exponential with no named n-fold sum, so uses the grid."""
    with config_context(sample_size=100):
        total = random_sum(count=Geometric(p=p), summand=Weibull(shape=1.0, scale=scale))
    x = scale / p * np.array([0.0, 0.1, 1.0, 3.0, 8.0])
    exact = geometric_of_exponentials(x, p, scale)
    assert total.error_bound is not None and total.error_bound <= 1e-3
    assert np.abs(total.cdf(x) - exact).max() <= total.error_bound
    assert np.abs(total._sf(x) - (1 - exact)).max() <= total.error_bound
    density = (1 - p) * p / scale * np.exp(-p * x[2:4] / scale)
    assert total.pdf(x[2:4]) == pytest.approx(density, rel=0.01)
    assert P(total == 0) == pytest.approx(p)
    assert P(total > 0) == pytest.approx(1 - p, abs=total.error_bound)
    assert P(total <= 0) == pytest.approx(p, abs=total.error_bound)
    assert P(total < 0) == pytest.approx(0, abs=total.error_bound)
    assert P(total >= 0) == pytest.approx(1, abs=total.error_bound)


@pytest.mark.parametrize(
    "term",
    [
        Normal(mean=1.0, var=2.0),
        Cauchy(loc=1.0, scale=2.0),
        Gamma(shape=0.5, scale=2.0),
        ChiSquared(df=3),
        Poisson(lam=2.5),
        Binomial(n=4, p=0.3),
        NegativeBinomial(r=1.5, p=0.4),
    ],
    ids=repr,
)
def test_two_terms_match_the_named_two_fold_sum(term):
    """With exactly two terms, the series is the law of the sum of two independent copies."""
    total = random_sum(count=Categorical({2: 1.0}), summand=term)
    two = term + copy(term)
    x = np.array([0.0, 1.0, 4.0, 9.0])
    assert total.cdf(x) == pytest.approx(two.cdf(x), abs=1e-7)
    assert total.pdf(x[1:]) == pytest.approx(two.pdf(x[1:]), rel=1e-6)
    assert total.quantile(0.8) == pytest.approx(two.quantile(0.8), rel=1e-6)


@pytest.mark.parametrize(
    "count",
    [
        Poisson(lam=3),
        Binomial(n=12, p=0.4),
        NegativeBinomial(r=2.5, p=0.4),
        PoissonBinomial([0.2, 0.9, 0.5]),
    ],
    ids=repr,
)
@pytest.mark.parametrize(
    "term",
    [Uniform(low=-1.0, high=2.0), Categorical({-2: 0.3, 5: 0.7})],
    ids=repr,
)
def test_grid_agrees_with_sampling(count, term):
    """The grid matches a large sample of totals, for every kind of count."""
    total = random_sum(count=count, summand=term)
    rng = np.random.default_rng(SEED)
    numbers = count.draw(200_000, rng=rng)
    owner = np.repeat(np.arange(len(numbers)), numbers)
    sample = np.bincount(owner, weights=term.draw(len(owner), rng=rng), minlength=len(numbers))
    x = np.array([-3.5, -0.5, 0.0, 0.5, 2.0, 6.5, 11.0])
    empirical = [(sample <= point).mean() for point in x]
    assert total.cdf(x) == pytest.approx(empirical, abs=5e-3)
    assert total.quantile(0.9) == pytest.approx(np.quantile(sample, 0.9), abs=0.1)
    assert P(total > 0.5) == pytest.approx((sample > 0.5).mean(), abs=5e-3)
    if not term.is_continuous:
        assert total.pdf(np.array([0, 3, 5])) == pytest.approx(
            [(sample == value).mean() for value in (0, 3, 5)], abs=5e-3
        )
        assert P(total == 5) == pytest.approx((sample == 5).mean(), abs=5e-3)
        assert P(total == 0.5) == 0


def test_discrete_series_has_the_zero_count_in_its_mass():
    """P(S = 0) of a Geometric number of Poissons counts both no terms and empty terms."""
    total = random_sum(count=Geometric(p=0.4), summand=Poisson(lam=1.0))
    zero = 0.4 / (1 - 0.6 * np.exp(-1.0))
    assert total.pdf(np.array([0, 1.5])) == pytest.approx([zero, 0.0])
    assert P(total == 0) == pytest.approx(zero)
    assert total.quantile(0.3) == 0
    assert total.support == (0.0, np.inf)


@pytest.mark.parametrize("term", [Gamma(shape=2.0, scale=3.0), Lognormal(mean=4.0, var=9.0)], ids=repr)
def test_quantiles_invert_the_cdf(term):
    """Quantiles come back out of the cdf, with the atom at 0 below them."""
    total = random_sum(count=Poisson(lam=2), summand=term)
    assert total.quantile(0.1) == 0  # P(N = 0) = 0.135
    for q in (0.2, 0.5, 0.99):
        assert total.cdf(total.quantile(q)) == pytest.approx(q, abs=1e-6)
    assert total.median == total.quantile(0.5)
    assert total.ci(0.9) == (total.quantile(0.5 - 0.45), total.quantile(0.5 + 0.45))
    assert (total.quantile(0), total.quantile(1)) == total.support
    with pytest.raises(ValueError, match="Quantile"):
        total.quantile(1.5)


def test_negative_terms_give_negative_quantiles_and_support():
    """A sum of negative terms lies below its atom at 0."""
    total = random_sum(count=Poisson(lam=3), summand=Uniform(low=-2.0, high=-1.0))
    assert total.support == (-np.inf, 0.0)
    assert total.quantile(0.5) < 0
    assert total.cdf(0.0) == 1
    normals = random_sum(count=Poisson(lam=3), summand=Normal(mean=0.0, var=1.0))
    assert normals.support == (-np.inf, np.inf)
    assert normals.quantile(0.02) < 0 < normals.quantile(0.98)
    zeros = random_sum(count=Poisson(lam=3), summand=Categorical({0: 1.0}))
    assert zeros.support == (0.0, 0.0)


def test_heavy_tailed_terms_still_meet_the_tolerance():
    """A long tail is cut further, within the tolerance, so that the grid stays fine."""
    total = random_sum(count=Poisson(lam=3), summand=Pareto(shape=3.0, scale=1.0))
    assert total.error_bound is not None and total.error_bound <= 1e-3


def test_the_grid_does_not_depend_on_the_seed():
    """Two sums built with different seeds give the same quantiles."""
    results = []
    for value in (1, 2):
        with config_context(rng=value, sample_size=100):
            loss = random_sum(count=Poisson(lam=3), summand=Lognormal(mean=10.0, var=25.0))
            results.append(loss.quantile(0.95))
    assert results[0] == results[1]


@pytest.mark.parametrize("term", [Gamma(shape=2.0, scale=1.0), Uniform(low=0, high=1)])
def test_a_tolerance_nothing_meets_keeps_the_best_result(term) -> None:
    usual = random_sum(count=Poisson(lam=3), summand=term)
    with config_context(numeric_tolerance=0):
        strict = random_sum(count=Poisson(lam=3), summand=term)
    assert strict.error_bound is not None and usual.error_bound is not None
    assert 0 < strict.error_bound <= 1.25 * usual.error_bound
    x = np.linspace(0, 8, 41)
    assert strict.cdf(x) == pytest.approx(usual.cdf(x), abs=usual.error_bound + strict.error_bound)


@pytest.mark.parametrize(
    ("count", "term", "settings_"),
    [
        # Too many possible counts.
        (NegativeBinomial(r=0.5, p=1e-5), Gamma(shape=2.0, scale=1.0), {}),
        (NegativeBinomial(r=0.5, p=1e-5), Uniform(low=0, high=1), {}),
        # A count that is always 0, and terms that are always 0.
        (Categorical({0: 1.0}), Uniform(low=0, high=1), {}),
        (Poisson(lam=3), Categorical({0: 1.0}), {}),
        # The term has no exact quantile to cut its tails with.
        (Poisson(lam=3), EstimatedQuantiles(), {}),
        # A tail so heavy, or a grid so small, that the grid is too coarse.
        (Poisson(lam=3), Lognormal(mean=1.0, var=1e6), {}),
        (Poisson(lam=3), Uniform(low=0, high=1), {"grid_points": 64}),
        (Poisson(lam=50), Categorical({0: 0.5, 1000: 0.5}), {"grid_points": 1500}),
        (Poisson(lam=50), Categorical({0: 0.5, 1000: 0.5}), {"grid_points": 500}),
    ],
)
def test_sums_out_of_reach_use_the_sample(count, term, settings_):
    """Without a series or a grid, results come from the sample and there is no pdf."""
    with config_context(sample_size=200, **settings_):
        total = random_sum(count=count, summand=term)
    assert total.error_bound is None
    sample = total.sample
    assert total.cdf(1.0) == (sample <= 1.0).mean()
    assert total._sf(1.0) == pytest.approx((sample > 1.0).mean())
    assert total.quantile(0.5) == np.quantile(sample, 0.5)
    with pytest.raises(ValueError, match="no pdf"):
        total.pdf(np.array([1.0]))
