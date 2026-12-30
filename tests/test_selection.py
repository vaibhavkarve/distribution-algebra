"""Choosing the best family for data with `best_fit` and `best_fit_brackets`."""

from math import inf
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Cauchy,
    Fit,
    Gamma,
    Lognormal,
    NegativeBinomial,
    Normal,
    Poisson,
    best_fit,
    best_fit_brackets,
)
from distribution_algebra.selection import Criterion

CRITERIA: list[Criterion] = ["aic", "ks", "log_likelihood"]

positive = st.lists(st.floats(0.1, 1_000), min_size=3, max_size=40, unique=True)
unit = st.lists(st.floats(0.01, 0.99), min_size=3, max_size=40, unique=True)
whole = st.lists(st.integers(0, 60), min_size=3, max_size=40, unique=True)
real = st.lists(st.floats(-100, 100), min_size=3, max_size=40, unique=True).filter(
    lambda xs: any(x <= 0 for x in xs)
)


def families_of(fits: list[Fit[Any]]) -> set[type]:
    """Return the classes of the fitted distributions."""
    return {type(fit.distribution) for fit in fits}


def is_ranked(fits: list[Fit[Any]], by: Criterion) -> bool:
    """Whether `fits` run from best to worst under `by`."""
    if by == "ks":
        scores = [fit.ks for fit in fits]
    elif by == "log_likelihood":
        scores = [-fit.log_likelihood for fit in fits]
    else:
        scores = [
            2 * len(type(fit.distribution).__attrs_attrs__) - 2 * fit.log_likelihood
            for fit in fits
        ]
    return scores == sorted(scores)


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(data=positive, by=st.sampled_from(CRITERIA))
def test_fits_are_ranked_best_first(data: list[float], by: Criterion) -> None:
    """Each criterion orders the fits from best to worst."""
    fits = best_fit(data, [Lognormal, Gamma, Normal, Cauchy], by=by)
    assert is_ranked(fits, by)
    assert families_of(fits) == {Lognormal, Gamma, Normal, Cauchy}


@settings(max_examples=max(10, settings().max_examples * 3 // 10))
@given(data=positive)
def test_each_fit_is_the_fit_of_its_class(data: list[float]) -> None:
    """A ranked fit is the same `Fit` that the class's own `fit` returns."""
    for fit in best_fit(data, [Lognormal, Gamma]):
        own = type(fit.distribution).fit(data)
        assert fit.distribution == own.distribution
        assert fit.ks == own.ks
        assert fit.log_likelihood == own.log_likelihood


@example(data=[1.0, 2.0, 4.0])
@given(data=positive)
def test_default_families_for_positive_data(data: list[float]) -> None:
    """Positive data is compared between `Lognormal` and `Gamma`."""
    assert families_of(best_fit([x + 1.5 for x in data])) == {Lognormal, Gamma}


@example(data=[0.2, 0.5, 0.9])
@given(data=unit)
def test_default_family_for_data_in_the_unit_interval(data: list[float]) -> None:
    """Data strictly inside (0, 1) is fitted with a `Beta`."""
    assert families_of(best_fit(data)) == {Beta}


@example(data=[1, 2, 3])
@given(data=whole)
def test_default_families_for_whole_numbers(data: list[int]) -> None:
    """Whole numbers from 0 up are compared between `Poisson` and `NegativeBinomial`."""
    fits = best_fit([*data, 0, 100])
    assert families_of(fits) <= {Poisson, NegativeBinomial}
    assert Poisson in families_of(fits)


@example(data=[-3.0, 2.0, 7.0])
@given(data=real)
def test_default_families_for_real_data(data: list[float]) -> None:
    """Data that is neither positive nor whole is compared between `Normal` and `Cauchy`."""
    families = families_of(best_fit([x + 0.5 for x in data] + [-0.5]))
    assert Normal in families
    assert families <= {Normal, Cauchy}


def test_penalizes_extra_parameters() -> None:
    """A tie in likelihood goes to the family with fewer parameters under AIC."""
    data = [0, 1, 1, 2, 2, 2, 3, 3, 4, 5]
    assert isinstance(best_fit(data)[0].distribution, Poisson)


def test_picks_the_generating_family() -> None:
    """With plenty of data, the family that produced it ranks first."""
    rng = np.random.default_rng(7)
    assert isinstance(
        best_fit(rng.lognormal(3, 0.5, 2_000), [Gamma, Lognormal])[0].distribution, Lognormal
    )
    assert isinstance(
        best_fit(rng.gamma(2.0, 3.0, 2_000), [Lognormal, Gamma])[0].distribution, Gamma
    )


def test_skips_a_family_that_cannot_be_fitted() -> None:
    """A negative value rules out `Lognormal`, which is left out instead of raising."""
    fits = best_fit([-1.0, 2.0, 3.0, 5.0], [Lognormal, Normal])
    assert families_of(fits) == {Normal}


def test_raises_when_no_family_fits() -> None:
    """The error says why each family failed."""
    with pytest.raises(ValueError, match="Lognormal"):
        best_fit([-1.0, 2.0, 3.0], [Lognormal])


def test_rejects_mixing_whole_number_and_continuous_families() -> None:
    """A mass function and a density cannot be compared."""
    with pytest.raises(ValueError, match="whole-number"):
        best_fit([1, 2, 3, 5], [Poisson, Gamma])


def test_rejects_invalid_data() -> None:
    """Empty data and bad weights fail up front, not once per family."""
    with pytest.raises(ValueError, match="no data"):
        best_fit([])
    with pytest.raises(ValueError, match="one weight per value"):
        best_fit([1.0, 2.0, 3.0], weights=[1, 1])


def test_weights_are_passed_to_each_fit() -> None:
    """Weights change the fitted parameters, as they do for `fit`."""
    data = [1.0, 2.0, 3.0, 4.0, 10.0]
    weights = [1, 1, 1, 1, 5]
    for fit in best_fit(data, [Gamma, Lognormal], weights=weights):
        assert fit.distribution == type(fit.distribution).fit(data, weights=weights).distribution


EDGES = [0, 25_000, 50_000, 100_000, 200_000, inf]


@example(counts=[120, 180, 300, 280, 120], by="aic")
@given(
    counts=st.lists(st.integers(1, 500), min_size=5, max_size=5).filter(
        lambda c: 3 * c[-1] < sum(c[:-1])  # The 75% quantile lies below the open-ended range.
    ),
    by=st.sampled_from(CRITERIA),
)
def test_brackets_are_ranked_best_first(counts: list[int], by: Criterion) -> None:
    """Bracketed fits are ordered by each criterion, with the default positive families."""
    fits = best_fit_brackets(EDGES, counts, by=by)
    assert families_of(fits) == {Lognormal, Gamma}
    assert is_ranked(fits, by)


def test_bracket_fits_are_the_class_fits() -> None:
    """A ranked bracket fit equals the class's own `fit_brackets`."""
    counts = [120, 180, 300, 280, 120]
    for fit in best_fit_brackets(EDGES, counts, [Gamma, Lognormal]):
        own = type(fit.distribution).fit_brackets(EDGES, counts)
        assert fit.distribution == own.distribution


def test_bracket_default_families_by_range() -> None:
    """Brackets inside [0, 1] use `Beta`, ones from 0 or above use `Lognormal` and `Gamma`, and ones reaching below 0 use `Normal` and `Cauchy`."""
    assert families_of(best_fit_brackets([0, 0.2, 0.5, 1], [10, 30, 20])) == {Beta}
    assert families_of(best_fit_brackets([-10, -1, 0, 3, 9], [5, 20, 30, 8])) == {Normal, Cauchy}
    assert families_of(best_fit_brackets([10, 20, 50, 200], [5, 20, 30])) == {Lognormal, Gamma}
    assert families_of(best_fit_brackets([0, 20, 50, 200], [5, 20, 30])) == {Lognormal, Gamma}


def test_bracket_family_that_cannot_be_fitted_is_skipped_or_raises() -> None:
    """Invalid brackets raise, and a family the brackets rule out is skipped."""
    with pytest.raises(ValueError, match="at least two"):
        best_fit_brackets([0, 1, 2], [5, 0])
    assert families_of(best_fit_brackets([-5, 0, 5, 10], [10, 20, 5], [Normal, Gamma])) == {Normal}
    with pytest.raises(ValueError, match="Gamma"):
        best_fit_brackets([-5, 0, 5, 10], [10, 20, 5], [Gamma])
