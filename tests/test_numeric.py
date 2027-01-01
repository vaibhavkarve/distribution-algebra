#!/usr/bin/env python3
"""Sums with no closed form, computed on a grid (`NumericSum`)."""

from collections.abc import Callable
from typing import Any

import attr
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, stats

from distribution_algebra import (
    Beta,
    Binomial,
    Categorical,
    Cauchy,
    Gamma,
    Lognormal,
    Mixture,
    NegativeBinomial,
    Normal,
    NumericSum,
    P,
    Poisson,
    Uniform,
    UnivariateDistribution,
    VectorizedDistribution,
    config_context,
    ks_distance,
    normal_approx,
    random_sum,
    truncate,
)
from tests.conftest import named_distributions, with_every_named_distribution


@pytest.fixture(autouse=True)
def small_samples() -> Any:
    """Keep the samples small and seeded: the grid does not depend on them."""
    with config_context(rng=1, sample_size=2_000):
        yield


def normal_plus_uniform(x: Any) -> Any:
    """Return the exact cdf of `Normal(0, 1) + Uniform(0, 1)`."""

    def antiderivative(z: Any) -> Any:
        """Return the integral of the standard Normal cdf up to `z`."""
        return z * stats.norm.cdf(z) + stats.norm.pdf(z)

    return antiderivative(x) - antiderivative(x - 1)


def test_cdf_sf_pdf_and_quantile_match_the_exact_answer() -> None:
    total = Normal(mean=0, var=1) + Uniform(low=0, high=1)
    assert isinstance(total, NumericSum)
    assert total.error_bound is not None and total.error_bound <= 1e-3
    x = np.linspace(-6, 7, 300)
    assert total.cdf(x) == pytest.approx(normal_plus_uniform(x), abs=1e-6)
    density = stats.norm.cdf(x) - stats.norm.cdf(x - 1)
    assert total.pdf(x) == pytest.approx(density, abs=1e-6)
    assert P(total > 5) == pytest.approx(1 - normal_plus_uniform(5.0), abs=1e-7)
    assert P(total <= 1) == pytest.approx(normal_plus_uniform(1.0), abs=1e-6)
    for q in (0.001, 0.3, 0.5, 0.9, 0.999):
        assert normal_plus_uniform(total.quantile(q)) == pytest.approx(q, abs=1e-6)
    assert total.median == total.quantile(0.5)
    assert total.ci(0.9) == (total.quantile((1 - 0.9) / 2), total.quantile(1 - (1 - 0.9) / 2))
    assert (total.quantile(0), total.quantile(1)) == total.support
    assert total.mean == 0.5
    assert total.var == pytest.approx(1 + 1 / 12)
    assert total.std == pytest.approx(np.sqrt(1 + 1 / 12))


def test_grid_agrees_with_a_known_law() -> None:
    # Scales that differ a little have no closed form, so the grid is used.
    total = Gamma(shape=2, scale=1) + Gamma(shape=3, scale=1 + 1e-9)
    x = np.linspace(0, 30, 200)
    assert total.cdf(x) == pytest.approx(stats.gamma(5).cdf(x), abs=1e-5)
    negated = -Gamma(shape=2, scale=3)
    assert negated.cdf(-x) == pytest.approx(stats.gamma(2, scale=3).sf(x), abs=1e-5)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Beta(alpha=2, beta=3) + Poisson(lam=4),
        lambda: 2 * Beta(alpha=2, beta=2) - Poisson(lam=3) + 1,
        lambda: Poisson(lam=4) / 2 + Normal(mean=0, var=1),
        lambda: (Gamma(shape=2, scale=1) + Lognormal(mean=1, var=0.5)) / 3,
        lambda: 5 - (Gamma(shape=2, scale=1) + Uniform(low=0, high=1)),
        lambda: Lognormal(mean=1, var=0.3) + Lognormal(mean=1, var=0.3) + Beta(alpha=2, beta=2),
        lambda: Lognormal(mean=1, var=0.5) * Lognormal(mean=1, var=0.5) / 10 + Uniform(low=0, high=1),
        lambda: Mixture([Normal(mean=0, var=1), Normal(mean=4, var=1)], [0.3, 0.7])
        + truncate(Gamma(shape=2, scale=1), high=5),
    ],
)
def test_sums_agree_with_sampling(make: Callable[[], Any]) -> None:
    with config_context(sample_size=200_000):
        total = make()
    assert isinstance(total, NumericSum)
    assert total.error_bound is not None and total.error_bound <= 1e-3
    points = np.quantile(total.sample, [0.01, 0.2, 0.5, 0.8, 0.99])
    empirical = VectorizedDistribution(sample=total.sample, is_continuous=True)
    assert total.cdf(points) == pytest.approx(empirical.cdf(points), abs=5e-3)
    assert total.mean == pytest.approx(total.sample.mean(), abs=0.05)
    assert total.var == pytest.approx(total.sample.var(), rel=0.05)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Binomial(n=10, p=0.3) + Poisson(lam=4),
        lambda: Poisson(lam=4) - Binomial(n=10, p=0.3) + 2,
        lambda: 3 * Categorical({-1: 0.5, 2: 0.5}) + Poisson(lam=1),
    ],
)
def test_sums_of_whole_numbers_are_exact(make: Callable[[], Any]) -> None:
    total = make()
    assert not total.is_continuous
    assert total.error_bound is not None and total.error_bound < 1e-7
    values = np.arange(-60, 80)
    mass = total.pdf(values)
    assert mass.sum() == pytest.approx(1)
    assert (mass * values).sum() == pytest.approx(total.mean)
    assert total.pdf(0.5) == 0
    assert total.cdf(values + 0.5) == pytest.approx(np.cumsum(mass))
    assert P(total < 3) == pytest.approx(mass[values < 3].sum())
    assert P(total >= 3) == pytest.approx(mass[values >= 3].sum())
    assert P(total == 3) == pytest.approx(mass[values == 3].sum())
    for q in (0.05, 0.5, 0.95):
        k = total.quantile(q)
        assert total.cdf(k - 1) < q <= total.cdf(k) + 1e-9


def test_binomial_plus_poisson_matches_the_convolution() -> None:
    total = Binomial(n=10, p=0.3) + Poisson(lam=4)
    k = np.arange(30)
    exact = np.convolve(stats.binom(10, 0.3).pmf(k), stats.poisson(4).pmf(k))[:30]
    assert total.pdf(k) == pytest.approx(exact, abs=1e-8)


def test_results_do_not_depend_on_the_seed() -> None:
    def build() -> Any:
        """Return a sum whose quantile is compared across seeds."""
        return Gamma(shape=2, scale=1) + Lognormal(mean=1, var=0.5)

    first = build()
    with config_context(rng=2):
        second = build()
    assert not np.array_equal(first.sample, second.sample)
    assert first.quantile(0.99) == second.quantile(0.99)


def test_many_equal_terms() -> None:
    total: Any = sum((Beta(alpha=2, beta=3) for _ in range(19)), Beta(alpha=2, beta=3))
    assert total.error_bound is not None
    assert total.mean == pytest.approx(8)
    assert total.quantile(0.5) == pytest.approx(total.sample.mean(), abs=0.1)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Cauchy(loc=0, scale=1) + Normal(mean=0, var=1),
        lambda: Beta(alpha=0.2, beta=0.2) + Gamma(shape=0.2, scale=1),
        lambda: NegativeBinomial(r=1, p=1e-6) + Binomial(n=3, p=0.5),
        lambda: Poisson(lam=1e-12) + Binomial(n=3, p=0),
        lambda: Poisson(lam=3) + Binomial(n=3, p=0.5) + 0.5,
        lambda: Normal(mean=0, var=1) + Uniform(low=0, high=1) + float("inf"),
        lambda: Unreliable(mean=0, var=1) + Uniform(low=0, high=1),
        lambda: Normal(mean=1e25, var=1) + Uniform(low=0, high=1),
    ],
)
def test_sums_the_grid_cannot_do_use_the_sample(make: Callable[[], Any]) -> None:
    # A large sample is more accurate than any grid these sums have.
    with np.errstate(invalid="ignore"), config_context(sample_size=100_000):
        total = make()
        assert total.error_bound is None
        plain = VectorizedDistribution(sample=total.sample, is_continuous=total.is_continuous)
        assert np.array_equal(total.quantile(0.9), plain.quantile(0.9), equal_nan=True)
        assert total.cdf(1.0) == plain.cdf(1.0)
        assert P(total > 1) == np.mean(total.sample > 1)
        near = Normal(mean=0, var=1)
        assert ks_distance(total, near) == ks_distance(plain, near)
    with pytest.raises(ValueError, match="numeric_tolerance"):
        total.pdf(0.0)


@attr.frozen
class Unreliable(UnivariateDistribution[np.float64]):
    """A user-defined distribution whose cdf is not a number."""

    mean: float
    var: float

    @property
    def median(self) -> float:
        """The median."""
        return self.mean

    @property
    def mode(self) -> float:
        """The mode."""
        return self.mean

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The whole line."""
        return np.float64(-np.inf), np.float64(np.inf)

    def draw(self, size: int, rng: Any = None) -> Any:
        """Draw Normal values."""
        return Normal(mean=self.mean, var=self.var).draw(size, rng)

    def pdf(self, linspace: Any) -> Any:
        """Return the Normal density."""
        return Normal(mean=self.mean, var=self.var).pdf(linspace)

    def cdf(self, x: Any) -> Any:
        """Return not-a-number everywhere."""
        return np.full(np.shape(x), np.nan)

    def _ppf(self, q: float) -> float:
        """Return the Normal quantile."""
        return float(Normal(mean=self.mean, var=self.var).quantile(q))


@pytest.mark.parametrize(
    "make",
    [
        lambda: Gamma(shape=2, scale=1) * Uniform(low=0, high=1),
        lambda: (Gamma(shape=2, scale=1) * Uniform(low=0, high=1)) + Normal(mean=0, var=1),
        lambda: Gamma(shape=2, scale=1) ** 2 + Uniform(low=0, high=1) * 0,
        lambda: random_sum(count=Poisson(lam=2), summand=Uniform(low=0, high=1)) + 1,
        lambda: VectorizedDistribution(sample=np.arange(2_000.0), is_continuous=True)
        + Uniform(low=0, high=1),
    ],
)
def test_other_combinations_are_still_plain_samples(make: Callable[[], Any]) -> None:
    assert type(make()) is VectorizedDistribution


def test_dependent_operands_are_not_convolved() -> None:
    x = Uniform(low=0, high=1)
    total = x + Gamma(shape=2, scale=1)
    assert type(total - x) is VectorizedDistribution
    assert type(total + x) is VectorizedDistribution
    doubled = total + total
    assert type(doubled) is VectorizedDistribution
    assert type(doubled + Normal(mean=0, var=1)) is VectorizedDistribution


def test_settings_are_those_in_force_when_the_sum_is_made() -> None:
    def build() -> Any:
        """Return a sum whose error bound shows the settings."""
        return Normal(mean=0, var=1) + Uniform(low=0, high=1)

    with config_context(numeric_tolerance=1e-4):
        tight = build()
    assert tight.error_bound is not None and tight.error_bound <= 1e-4
    # The grid misses the tolerance by far more than a large sample would.
    with config_context(numeric_tolerance=1e-6, grid_points=100, sample_size=1_000_000):
        assert build().error_bound is None
    with config_context(grid_points=10):
        assert (Binomial(n=100, p=0.5) + Poisson(lam=30)).error_bound is None


@pytest.mark.parametrize("tolerance", [1e-7, 0.0])
def test_a_tolerance_no_grid_meets_keeps_the_best_grid(tolerance: float) -> None:
    usual: Any = Uniform(low=0, high=1) + Uniform(low=0, high=2)
    with config_context(numeric_tolerance=tolerance):
        strict: Any = Uniform(low=0, high=1) + Uniform(low=0, high=2)
    assert tolerance < strict.error_bound <= usual.error_bound
    x = np.linspace(0, 3, 301)
    exact = np.where(x < 1, x**2 / 4, np.where(x < 2, (2 * x - 1) / 4, 1 - (3 - x) ** 2 / 4))
    assert np.abs(strict.cdf(x) - exact).max() <= strict.error_bound


def test_a_grid_too_fine_to_hold_is_made_coarser() -> None:
    # Far from 0, the finest grids can't number their points exactly.
    def build() -> Any:
        """Return a sum far from 0."""
        return Normal(mean=1e11, var=1) + Uniform(low=0, high=1)

    usual = build()
    with config_context(numeric_tolerance=0):
        strict = build()
    assert strict.error_bound <= usual.error_bound


@with_every_named_distribution()
@settings(max_examples=max(10, settings().max_examples // 5))
@given(named=named_distributions())
def test_a_stricter_tolerance_is_never_less_accurate(named: tuple[Any, Any]) -> None:
    dist, _ = named
    with config_context(sample_size=10_000, grid_points=2**14):
        with config_context(numeric_tolerance=1e-2):
            loose = dist + Uniform(low=0, high=1)
        with config_context(numeric_tolerance=1e-7):
            strict = dist + Uniform(low=0, high=1)
    # Past about 1 / sqrt(10_000), the sample is the better answer.
    if not isinstance(loose, NumericSum) or loose.error_bound is None or loose.error_bound > 1e-2:
        return
    assert isinstance(strict, NumericSum)
    assert strict.error_bound is not None
    assert strict.error_bound <= 1.25 * loose.error_bound


def test_comparisons_and_normal_approximation() -> None:
    total = Normal(mean=0, var=1) + Uniform(low=0, high=1)
    other = Gamma(shape=2, scale=1)
    assert P(total > other) == pytest.approx(
        integrate.quad(lambda y: (1 - normal_plus_uniform(y)) * stats.gamma(2).pdf(y), 0, 40)[0],
        abs=1e-6,
    )
    assert (total == 0.5).op == "=="
    near = normal_approx(total)
    x = np.linspace(-5, 6, 20_000)
    gap = np.abs(normal_plus_uniform(x) - near.cdf(x)).max()
    assert ks_distance(total, near) == pytest.approx(gap, abs=2e-5)


@with_every_named_distribution(shift=2.0)
@settings(max_examples=max(10, settings().max_examples // 5))
@given(named=named_distributions(), shift=st.floats(min_value=-10, max_value=10))
def test_cdf_stays_within_the_error_bound_of_a_sum(
    named: tuple[Any, Any], shift: float
) -> None:
    dist, _ = named
    term = Uniform(low=0, high=1)
    with config_context(sample_size=10):
        total = dist + term + shift
    if not isinstance(total, NumericSum) or total.error_bound is None:
        return
    # P(dist + U <= x) is the average of dist's cdf over [x - 1, x].
    u = (np.arange(4_000) + 0.5) / 4_000
    for q in (0.1, 0.5, 0.9):
        x = float(dist.quantile(q)) + shift + 0.5
        exact = np.mean(dist.cdf(x - shift - u))
        assert abs(float(total.cdf(x)) - exact) <= total.error_bound + 1e-3


def test_cdf_and_quantile_are_monotone_and_match_each_other() -> None:
    total = Beta(alpha=2, beta=3) + Poisson(lam=4)
    q = np.linspace(0, 1, 101)
    values = np.array([total.quantile(p) for p in q])
    assert np.all(np.diff(values) >= 0)
    assert total.cdf(values[1:-1]) == pytest.approx(q[1:-1], abs=1e-6)
    with pytest.raises(ValueError, match="Quantile"):
        total.quantile(1.5)


@pytest.mark.parametrize(("var", "count"), [(0.5, 50), (1.0, 100), (5.0, 2), (5.0, 10)])
def test_many_or_long_tailed_lognormals_meet_the_tolerance(var: float, count: int) -> None:
    terms = [Lognormal(mean=1, var=var) for _ in range(count)]
    total: Any = sum(terms[1:], terms[0])
    assert total.error_bound is not None and total.error_bound <= 1e-3
    rng = np.random.default_rng(3)
    sample = sum(term.draw(200_000, rng=rng) for term in terms)
    points = np.quantile(sample, [0.1, 0.5, 0.9, 0.99])
    assert total.cdf(points) == pytest.approx([0.1, 0.5, 0.9, 0.99], abs=4e-3)


@pytest.mark.parametrize(
    "make",
    [
        # The variance is infinite, so there is no telling which totals matter.
        lambda: Cauchy(loc=0, scale=1) + Normal(mean=0, var=1),
        # Too long a tail even for a grid over the likely totals.
        lambda: Lognormal(mean=1, var=1e4) + Lognormal(mean=1, var=1e4),
    ],
)
def test_sums_too_long_tailed_for_any_grid_are_sampled(make: Callable[[], Any]) -> None:
    assert make().error_bound is None


@pytest.mark.parametrize(
    ("shape", "count", "tolerance"),
    [
        # The likely totals take far more steps than the widest term does.
        (1e-7, 10, 0.05),
        # Singular densities on a coarse grid: rounding moves the mean a lot.
        (0.05, 30, 0.05),
    ],
)
def test_singular_terms_on_a_small_grid_are_sampled(shape: float, count: int, tolerance: float) -> None:
    with config_context(grid_points=64, numeric_tolerance=tolerance):
        terms = [Gamma(shape=shape, scale=1000 + i) for i in range(count)]
        total: Any = sum(terms[1:], terms[0])
        assert total.error_bound is None


def test_rounding_that_all_goes_one_way_is_not_averaged_away() -> None:
    # Each narrow term rounds down to the same grid point, so the errors don't cancel.
    with config_context(grid_points=64, numeric_tolerance=0.05):
        narrow = [Uniform(low=0, high=0.6) for _ in range(30)]
        total: Any = sum(narrow, Uniform(low=0, high=64))
        assert total.error_bound is None
