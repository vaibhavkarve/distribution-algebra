#!/usr/bin/env python3
"""Tests for fitting a `Mixture` to data and for exact arithmetic with mixtures."""

from collections.abc import Callable, Iterator
from math import inf

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Binomial,
    Categorical,
    Cauchy,
    ChiSquared,
    Fit,
    Gamma,
    Lognormal,
    Mixture,
    NegativeBinomial,
    Normal,
    Poisson,
    VectorizedDistribution,
)
from distribution_algebra.config import config_context
from distribution_algebra.mixture import CountFamily, Family

SEED = 20261218
FAMILIES = [Normal, Lognormal, Gamma]
# Counts per bracket of two clusters: a low one near 1,500 and a main one near 2,900.
EDGES = [0, 1_000, 1_500, 2_000, 3_000, 4_000, inf]
COUNTS = [80, 60, 120, 400, 250, 90]
SLOW = settings(max_examples=max(5, settings().max_examples * 3 // 10), deadline=None)


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    """Seed the library's generator for every test."""
    with config_context(rng=SEED):
        yield


def clusters(low: float, high: float, share: float, n: int = 400) -> np.ndarray:
    """Return `n` Normal draws, a `share` of them around `low` and the rest around `high`."""
    rng = np.random.default_rng(SEED)
    first = int(n * share)
    return np.concatenate([rng.normal(low, 1.0, first), rng.normal(high, 1.0, n - first)])


def means(fit: Fit[Mixture]) -> list[float]:
    """Return the components' means, in the order of the fit."""
    return [c.mean for c in fit.distribution.components]  # ty: ignore[missing-attribute]


def counts_around(low: float, high: float, share: float, n: int = 600) -> np.ndarray:
    """Return `n` Poisson counts, a `share` of them with mean `low` and the rest `high`."""
    rng = np.random.default_rng(SEED)
    first = int(n * share)
    return np.concatenate([rng.poisson(low, first), rng.poisson(high, n - first)])


@SLOW
@given(
    low=st.floats(5.0, 10.0),
    gap=st.floats(8.0, 20.0),
    share=st.floats(0.2, 0.8),
)
def test_separated_clusters_are_recovered(low: float, gap: float, share: float) -> None:
    """Two well-separated Normal clusters are found, with their weights."""
    fit = Mixture.fit(clusters(low, low + gap, share), Normal, components=2)
    first, second = fit.distribution.components
    assert abs(first.median - low) < 0.3
    assert abs(second.median - (low + gap)) < 0.3
    assert abs(fit.distribution.weights[0] - share) < 0.02
    assert fit.ks < 0.05


@SLOW
@given(family=st.sampled_from(FAMILIES), gap=st.floats(8.0, 20.0))
def test_two_components_fit_at_least_as_well_as_one(family: Family, gap: float) -> None:
    """The extra component never lowers the likelihood, and ks improves for bimodal data."""
    data = clusters(10.0, 10.0 + gap, 0.5)
    one = Mixture.fit(data, family, components=1)
    two = Mixture.fit(data, family, components=2)
    assert two.log_likelihood >= one.log_likelihood - 1e-6
    assert two.ks <= one.ks
    assert sum(two.distribution.weights) == pytest.approx(1.0)


def test_one_component_matches_the_family_fit() -> None:
    """A one-component mixture is the family's own fit."""
    data = clusters(10.0, 25.0, 0.5)
    mixture = Mixture.fit(data, Gamma, components=1).distribution
    single = Gamma.fit(data).distribution
    assert mixture.components[0].median == pytest.approx(single.median)
    assert mixture.weights == pytest.approx((1.0,))


def test_the_number_of_components_is_chosen_from_the_data() -> None:
    """The information criterion picks two for two clusters and one for a single cluster."""
    two = Mixture.fit(clusters(10.0, 30.0, 0.5), Normal, components=range(1, 4))
    one = Mixture.fit(clusters(10.0, 10.0, 1.0), Normal, components=range(1, 4))
    assert len(two.distribution.components) == 2
    assert len(one.distribution.components) == 1


def test_weighted_observations() -> None:
    """Weights count observations: heavier values pull the matching cluster's share."""
    data = np.array([1.0, 1.2, 0.8, 1.1, 9.0, 9.2, 8.8, 9.1])
    heavy = np.array([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0])
    fit = Mixture.fit(data, Normal, components=2, weights=heavy)
    assert fit.distribution.weights[0] == pytest.approx(0.75, abs=0.01)


def test_bracketed_data_finds_the_two_clusters() -> None:
    """Counts per range are fitted with a low and a main cluster."""
    fit = Mixture.fit_brackets(EDGES, COUNTS, Lognormal, components=2)
    low, main = fit.distribution.components
    assert low.median < 2_000 < main.median
    assert fit.n == sum(COUNTS)
    assert fit.ks < 0.02
    single = Mixture.fit_brackets(EDGES, COUNTS, Lognormal, components=1)
    assert fit.log_likelihood > single.log_likelihood
    assert fit.ks < single.ks


def test_bracketed_data_chooses_the_number_of_components() -> None:
    """A range of component counts is compared on bracketed data too."""
    fit = Mixture.fit_brackets(EDGES, COUNTS, Gamma, components=range(1, 3))
    assert len(fit.distribution.components) in (1, 2)


@pytest.mark.parametrize("family", [Beta, ChiSquared, Cauchy])
def test_bracketed_data_is_fitted_with_every_family(family: Family) -> None:
    """Every family with `fit_brackets` can be a mixture's component."""
    edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] if family is Beta else EDGES
    counts = [5, 30, 60, 30, 5, 5, 30, 60, 30, 5] if family is Beta else COUNTS
    fit = Mixture.fit_brackets(edges, counts, family, components=2)
    assert len(fit.distribution.components) == 2
    assert all(type(c) is family for c in fit.distribution.components)
    assert np.isfinite(fit.log_likelihood)


@SLOW
@given(
    shift=st.floats(-50.0, 50.0),
    scale=st.floats(0.1, 10.0),
    x=st.floats(-100.0, 100.0),
)
def test_shifting_and_scaling_a_mixture_is_exact(shift: float, scale: float, x: float) -> None:
    """`(m * a + b)` is a mixture whose cdf is the original's at `(x - b) / a`."""
    base = Mixture([Normal(mean=-2, var=1), Normal(mean=3, var=4)], [0.3, 0.7])
    moved = base * scale + shift
    assert isinstance(moved, Mixture)
    assert moved.weights == base.weights
    assert float(moved.cdf(x)) == pytest.approx(float(base.cdf((x - shift) / scale)), abs=1e-9)
    assert float((base - shift).cdf(x)) == pytest.approx(float(base.cdf(x + shift)), abs=1e-9)
    assert float((base / scale).cdf(x)) == pytest.approx(float(base.cdf(x * scale)), abs=1e-9)
    assert float((-base).cdf(x)) == pytest.approx(1 - float(base.cdf(-x)), abs=1e-9)


def test_sum_with_an_independent_distribution_is_exact() -> None:
    """Each component is added to the independent term, with the weights kept."""
    base = Mixture([Normal(mean=0, var=1), Normal(mean=10, var=1)], [0.4, 0.6])
    total = base + Normal(mean=5, var=4)
    assert isinstance(total, Mixture)
    assert total.mean == pytest.approx(base.mean + 5)
    assert total.var == pytest.approx(base.var + 4)
    difference = base - Normal(mean=5, var=4)
    assert isinstance(difference, Mixture)
    assert difference.mean == pytest.approx(base.mean - 5)


def test_sum_of_two_mixtures_has_a_component_per_pair() -> None:
    """Two independent mixtures add pair by pair, with the products of the weights."""
    first = Mixture([Normal(mean=0, var=1), Normal(mean=10, var=1)], [0.4, 0.6])
    second = Mixture([Normal(mean=0, var=1), Normal(mean=100, var=1)], [0.5, 0.5])
    total = first + second
    assert isinstance(total, Mixture)
    assert len(total.components) == 4
    assert sorted(total.weights) == pytest.approx([0.2, 0.2, 0.3, 0.3])
    assert total.mean == pytest.approx(first.mean + second.mean)


def test_arithmetic_that_leaves_the_components_closed_forms_is_sampled() -> None:
    """When a component has no closed form for the operation, the result is a sample."""
    base = Mixture([Gamma(shape=2, scale=1), Gamma(shape=5, scale=2)], [0.5, 0.5])
    assert isinstance(-base, VectorizedDistribution)
    assert isinstance(base + Normal(mean=0, var=1), VectorizedDistribution)
    assert isinstance(base + Mixture([Normal(mean=0, var=1)], [1.0]), VectorizedDistribution)
    assert isinstance(base * Normal(mean=1, var=1), VectorizedDistribution)
    assert isinstance(base * 2, Mixture)


def test_a_variable_added_to_a_mixture_that_contains_it_stays_dependent() -> None:
    """Adding a component to the mixture it belongs to doubles it when it is chosen."""
    low = Normal(mean=0, var=1)
    high = Normal(mean=100, var=1)
    total = Mixture([low, high], [0.5, 0.5]) + low
    assert total.mean == pytest.approx(0.5 * 0 + 0.5 * 100)
    assert total.var == pytest.approx(0.5 * 4 + 0.5 * (1 + 1) + 0.25 * 100**2, rel=0.05)


@pytest.mark.parametrize("order", [[Normal, Cauchy], [Cauchy, Normal]])
def test_each_cluster_gets_its_own_family(order: list[Family]) -> None:
    """A Normal bulk with a heavy-tailed cluster is fitted whatever the order of the list."""
    rng = np.random.default_rng(SEED)
    data = np.concatenate([rng.normal(100.0, 5.0, 600), 100.0 + 5.0 * rng.standard_cauchy(200)])
    fit = Mixture.fit(data, order)
    assert sorted(type(c).__name__ for c in fit.distribution.components) == ["Cauchy", "Normal"]
    assert fit.log_likelihood > Mixture.fit(data, Normal).log_likelihood


def test_bracketed_data_is_fitted_with_a_family_per_cluster() -> None:
    """Counts per range are fitted with the listed families, in the order that fits best."""
    fit = Mixture.fit_brackets(EDGES, COUNTS, [Lognormal, Gamma])
    assert sorted(type(c).__name__ for c in fit.distribution.components) == ["Gamma", "Lognormal"]
    assert fit.n == sum(COUNTS)
    assert fit.ks < 0.05


def test_a_list_of_families_with_a_component_count_is_rejected() -> None:
    """The list already says how many components there are."""
    with pytest.raises(ValueError, match="leave `components` out"):
        Mixture.fit([1.0, 2.0, 5.0, 6.0], [Normal, Normal], components=2)


def test_an_empty_list_of_families_is_rejected() -> None:
    """A mixture needs at least one family."""
    with pytest.raises(ValueError, match="at least one family"):
        Mixture.fit([1.0, 2.0, 5.0, 6.0], [])


@SLOW
@given(
    family=st.sampled_from([Poisson, NegativeBinomial]),
    low=st.floats(1.0, 4.0),
    high=st.floats(25.0, 40.0),
    share=st.floats(0.25, 0.75),
)
def test_two_clusters_of_counts_are_recovered(
    family: CountFamily, low: float, high: float, share: float
) -> None:
    """Two well-separated clusters of counts are found, with their means and weights."""
    data = counts_around(low, high, share)
    fit = Mixture.fit(data, family)
    first, second = sorted(means(fit))
    assert first == pytest.approx(low, abs=0.5)
    assert second == pytest.approx(high, rel=0.07)
    assert max(fit.distribution.weights) == pytest.approx(max(share, 1 - share), abs=0.03)
    assert fit.ks < 0.06
    assert fit.log_likelihood == pytest.approx(
        float(np.sum(np.log(fit.distribution.pdf(data))))
    )
    assert fit.log_likelihood > Mixture.fit(data, family, components=1).log_likelihood


def test_overdispersed_clusters_keep_their_spread() -> None:
    """Negative Binomial components match clusters that vary more than a Poisson's."""
    rng = np.random.default_rng(SEED)
    data = np.concatenate([rng.negative_binomial(3, 0.5, 400), rng.negative_binomial(40, 0.3, 400)])
    fit = Mixture.fit(data, NegativeBinomial)
    assert means(fit) == pytest.approx([3.0, 93.3], rel=0.15)
    assert all(c.var > 1.5 * c.mean for c in fit.distribution.components)  # ty: ignore[missing-attribute]


def test_two_binomial_clusters_are_recovered() -> None:
    """Binomial components share the number of tries and differ in their probability."""
    rng = np.random.default_rng(SEED)
    data = np.concatenate([rng.binomial(20, 0.15, 300), rng.binomial(20, 0.8, 200)])
    fit = Mixture.fit(data, Binomial, n=20, components=range(1, 4))
    assert means(fit) == pytest.approx([3.0, 16.0], abs=0.3)
    assert fit.distribution.weights == pytest.approx((0.6, 0.4), abs=0.02)


def test_a_binomial_cluster_can_succeed_every_time() -> None:
    """A cluster in which every try succeeds has probability 1."""
    fit = Mixture.fit([0, 1, 1, 2, 7, 7, 7, 7], Binomial, n=7)
    assert means(fit)[1] == pytest.approx(7.0)


def test_categorical_components_reproduce_the_frequencies() -> None:
    """A mixture of Categoricals gives every observed value its share of the data."""
    data = np.array([-1, -1, 0, 5, 5, 5, 6, 6])
    fit = Mixture.fit(data, Categorical)
    assert fit.ks == pytest.approx(0.0, abs=1e-9)
    assert fit.distribution.pdf(np.array([-1, 0, 5, 6])) == pytest.approx([0.25, 0.125, 0.375, 0.25])


def test_more_categorical_components_are_not_worth_their_parameters() -> None:
    """One Categorical already fits exactly, so the information criterion keeps one."""
    fit = Mixture.fit([1, 1, 2, 3, 3, 3], Categorical, components=range(1, 3))
    assert len(fit.distribution.components) == 1


def test_a_cluster_of_zeros_is_fitted() -> None:
    """Counts with many extra zeros get a component that is almost surely zero."""
    data = [0] * 100 + [20, 21, 22, 23, 24] * 20
    for family in (Poisson, NegativeBinomial):
        zeros, rest = means(Mixture.fit(data, family))
        assert zeros == pytest.approx(0.0, abs=1e-6)
        assert rest == pytest.approx(22.0, rel=1e-3)


@pytest.mark.parametrize(
    ("data", "family", "n", "message"),
    [
        ([1.5, 2, 8, 9], Poisson, None, "whole numbers"),
        ([-1, 2, 8, 9], NegativeBinomial, None, "whole numbers"),
        ([1, 2, 8, 9], Binomial, 5, "whole numbers"),
        ([1.5, 2, 8, 9], Categorical, None, "whole numbers"),
        ([1, 2, 8, 9], Binomial, None, "number of tries"),
        ([1, 2, 8, 9], Binomial, 0, "number of tries"),
        ([1, 2, 8, 9], Poisson, 5, "leave it out"),
        ([1, 2, 8, 9], [Poisson, Normal], None, "all continuous or all discrete"),
    ],
)
def test_invalid_count_fits_are_rejected(
    data: list[float], family: CountFamily, n: int | None, message: str
) -> None:
    """Data and settings that no count mixture can use raise an error."""
    with pytest.raises(ValueError, match=message):
        Mixture.fit(data, family, n=n)


def test_other_starting_splits_find_a_more_likely_fit() -> None:
    """A fit that an even split of the data misses is found from another start."""
    fit = Mixture.fit_brackets(EDGES, COUNTS, Normal)
    # Starting from two equal halves alone stops near -1572.
    assert fit.log_likelihood > -1561
    assert fit.converged


@SLOW
@given(rounds=st.integers(1, 30))
def test_more_rounds_never_make_a_fit_less_likely(rounds: int) -> None:
    """A larger iteration cap only improves the likelihood."""
    data = clusters(10.0, 12.0, 0.5)
    short = Mixture.fit(data, Normal, max_iterations=rounds)
    longer = Mixture.fit(data, Normal, max_iterations=rounds + 20)
    assert longer.log_likelihood >= short.log_likelihood - 1e-6


@pytest.mark.parametrize(
    "fit",
    [
        lambda: Mixture.fit(clusters(10.0, 12.0, 0.5), Normal, max_iterations=1),
        lambda: Mixture.fit_brackets(EDGES, COUNTS, Lognormal, max_iterations=1),
    ],
)
def test_a_search_stopped_at_the_iteration_cap_says_so(fit: Callable[[], Fit[Mixture]]) -> None:
    """`converged` is false when the likelihood was still improving."""
    assert not fit().converged


def test_other_fits_count_as_converged() -> None:
    """Only a mixture's search can stop early."""
    assert Normal.fit([1.0, 2.0, 4.0]).converged


@pytest.mark.parametrize("method", [Mixture.fit, Mixture.fit_brackets])
def test_an_iteration_cap_below_one_is_rejected(method: Callable[..., object]) -> None:
    """The search needs at least one round."""
    args = ([1.0, 2.0, 5.0, 6.0],) if method == Mixture.fit else (EDGES, COUNTS)
    with pytest.raises(ValueError, match="at least 1"):
        method(*args, Normal, max_iterations=0)


@SLOW
@given(outlier=st.floats(1e3, 1e6))
def test_a_component_left_on_a_single_outlier_is_rejected(outlier: float) -> None:
    """A continuous component on one value has no finite likelihood."""
    data = [1.0] * 30 + [outlier]
    with pytest.raises(ValueError, match="collapsed onto a single value"):
        Mixture.fit(data, Normal)


def test_a_component_inside_one_bracket_is_rejected() -> None:
    """Counts in a single range cannot fix a component's spread."""
    with pytest.raises(ValueError, match="collapsed onto a single value or bracket"):
        Mixture.fit_brackets([0, 1, 2, 100, 101, 102], [500, 0, 0, 0, 500], Normal)


def test_more_components_than_observations_are_rejected() -> None:
    """A component with almost no observations is an error, not a silent guess."""
    with pytest.raises(ValueError, match="almost no observations"):
        Mixture.fit([1, 2], Poisson, components=5)


def test_numbers_of_components_that_collapse_are_skipped() -> None:
    """A range of counts keeps those that can be fitted."""
    fit = Mixture.fit([1.0, 2.0, 3.0, 4.0], Normal, components=range(1, 8))
    assert 1 <= len(fit.distribution.components) <= 2


def test_an_empty_range_of_components_is_rejected() -> None:
    """There is nothing to choose from."""
    with pytest.raises(ValueError, match="empty range"):
        Mixture.fit([1.0, 2.0, 5.0, 6.0], Normal, components=range(0))


@SLOW
@given(seed=st.integers(0, 2**16))
def test_heavy_overlap_gives_a_fit_or_a_clear_error(seed: int) -> None:
    """Small samples with no clear clusters never give a degenerate component."""
    data = np.random.default_rng(seed).normal(0.0, 1.0, 12)
    try:
        fit = Mixture.fit(data, Normal, components=3)
    except ValueError as error:
        assert "Fit fewer components" in str(error)
    else:
        assert np.isfinite(fit.log_likelihood)
        assert all(c.var > 0 for c in fit.distribution.components)  # ty: ignore[missing-attribute]


def test_empty_brackets_between_clusters_are_allowed() -> None:
    """A range with no observations is fitted like any other."""
    fit = Mixture.fit_brackets([0, 8, 10, 12, 30, 48, 50, 52, 60], [5, 40, 5, 0, 0, 5, 40, 5], Normal)
    low, high = fit.distribution.components
    assert low.median == pytest.approx(9.0, abs=0.5)
    assert high.median == pytest.approx(51.0, abs=0.5)
