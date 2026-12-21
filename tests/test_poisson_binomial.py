#!/usr/bin/env python3
"""Tests for `PoissonBinomial`: the exact pmf, its algebra with Binomials, and fallbacks."""

from itertools import product
from math import isclose, prod
from typing import Any

import numpy as np
import pytest
import scipy.stats
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Mixture,
    Normal,
    PoissonBinomial,
    VectorizedDistribution,
)
from distribution_algebra.config import config_context
from distribution_algebra.poisson_binomial import MAX_TRIALS
from tests.conftest import trial_probabilities

trials = st.lists(trial_probabilities, max_size=8)


def brute_force_pmf(probabilities: list[float]) -> list[float]:
    """Return the law of the success count by listing every outcome of every trial."""
    mass = [0.0] * (len(probabilities) + 1)
    for outcome in product([0, 1], repeat=len(probabilities)):
        mass[sum(outcome)] += prod(p if hit else 1 - p for p, hit in zip(probabilities, outcome, strict=True))
    return mass


@given(trials)
def test_pmf_lists_every_outcome(probabilities: list[float]) -> None:
    dist = PoissonBinomial(probabilities)
    expected = brute_force_pmf(probabilities)
    actual = dist.pdf(np.arange(len(expected)))
    assert np.allclose(actual, expected, rtol=1e-9, atol=1e-15)
    assert isclose(float(actual.sum()), 1.0, rel_tol=1e-12)


@given(trials)
def test_moments_match_the_pmf(probabilities: list[float]) -> None:
    dist = PoissonBinomial(probabilities)
    k = np.arange(len(probabilities) + 1)
    mass = dist.pdf(k)
    mean = float(k @ mass)
    assert isclose(dist.mean, mean, rel_tol=1e-9, abs_tol=1e-12)
    assert isclose(dist.var, float(((k - mean) ** 2) @ mass), rel_tol=1e-9, abs_tol=1e-9)


@given(st.integers(0, 40), trial_probabilities)
def test_equal_probabilities_are_binomial(n: int, p: float) -> None:
    dist = PoissonBinomial([p] * n)
    binomial = scipy.stats.binom(n, p)
    k = np.arange(-1, n + 3)
    assert np.allclose(dist.pdf(k), binomial.pmf(k), rtol=1e-9, atol=1e-15)
    assert np.allclose(dist.cdf(k), binomial.cdf(k), rtol=1e-9, atol=1e-15)
    assert tuple(dist.support) == (0, n if p > 0 else 0)


@given(trials, trials)
def test_binomials_with_different_p_add_exactly(first: list[float], second: list[float]) -> None:
    left = PoissonBinomial(first)
    right = PoissonBinomial(second)
    total = left + right
    assert isinstance(total, PoissonBinomial)
    assert sorted(total.probabilities) == sorted(first + second)


@given(
    st.integers(0, 5),
    st.floats(0.01, 0.99),
    st.integers(0, 5),
    st.floats(0.01, 0.99),
)
def test_binomials_with_different_p_add_to_poisson_binomial(
    n: int, p: float, m: int, q: float
) -> None:
    first, second = Binomial(n=n, p=p), Binomial(n=m, p=q)
    expected = PoissonBinomial([p] * n + [q] * m)
    total = first + second
    if p == q:
        assert total == Binomial(n=n + m, p=p)
        return
    for result in (total, first + PoissonBinomial([q] * m), PoissonBinomial([p] * n) + second):
        assert isinstance(result, PoissonBinomial)
        assert np.allclose(result.pdf(np.arange(n + m + 1)), expected.pdf(np.arange(n + m + 1)))


@given(trials)
def test_sum_of_bernoullis(probabilities: list[float]) -> None:
    total = sum((Binomial(n=1, p=p) for p in probabilities), start=Binomial(n=0, p=0.5))
    expected = PoissonBinomial(probabilities)
    assert np.allclose(
        total.pdf(np.arange(len(probabilities) + 1)),
        expected.pdf(np.arange(len(probabilities) + 1)),
    )


@given(trials, st.floats(0.0, 1.0, exclude_max=True))
def test_quantiles_and_tails_agree_with_the_cdf(probabilities: list[float], q: float) -> None:
    dist = PoissonBinomial(probabilities)
    k = float(dist.quantile(q))
    assert dist.cdf(k) >= q or isclose(float(dist.cdf(k)), q, rel_tol=1e-12)
    assert k == 0 or dist.cdf(k - 1) < q
    assert np.allclose(
        dist.cdf(np.arange(len(probabilities) + 1)) + dist._sf(np.arange(len(probabilities) + 1)),
        1.0,
    )


def test_mean_and_variance_of_draws() -> None:
    dist = PoissonBinomial([0.1, 0.4, 0.9, 0.5])
    with config_context(rng=1):
        sample = dist.draw(200_000)
    assert sample.mean() == pytest.approx(dist.mean, abs=0.01)
    assert sample.var() == pytest.approx(dist.var, abs=0.01)


def test_median_and_mode() -> None:
    dist = PoissonBinomial([0.9, 0.9, 0.9, 0.1])
    assert dist.mode == 3
    assert dist.median == 3


def test_empty_is_zero() -> None:
    dist = PoissonBinomial([])
    assert dist.pdf(np.array([0, 1])).tolist() == [1.0, 0.0]
    assert dist.mean == 0
    assert repr(dist) == "PoissonBinomial([])"


def test_fractional_counts_have_no_mass() -> None:
    assert PoissonBinomial([0.5, 0.5]).pdf(np.array([0.5, 1.0])).tolist() == [0.0, 0.5]


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_probabilities_must_be_between_0_and_1(bad: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        PoissonBinomial([0.5, bad])


def test_other_operands_are_sampled() -> None:
    with config_context(rng=1):
        result: Any = PoissonBinomial([0.2, 0.7]) + Normal(mean=0, var=1)
    assert isinstance(result, VectorizedDistribution)


def test_very_many_trials_are_sampled() -> None:
    with config_context(rng=1):
        result: Any = PoissonBinomial([0.3] * MAX_TRIALS) + Binomial(n=1, p=0.6)
    assert isinstance(result, VectorizedDistribution)
    assert float(result.mean) == pytest.approx(0.3 * MAX_TRIALS + 0.6, rel=1e-3)


@given(st.floats(0.0, 1.0))
def test_mixture_quantiles_are_exact(q: float) -> None:
    first, second = PoissonBinomial([0.1, 0.4, 0.4]), PoissonBinomial([0.9] * 5)
    mixture = Mixture([first, second], [0.3, 0.7])
    k = float(mixture.quantile(q))
    assert k in range(6)
    assert mixture.cdf(k) >= q or isclose(float(mixture.cdf(k)), q, rel_tol=1e-12)
    assert k == 0 or mixture.cdf(k - 1) < q


@given(st.lists(st.sampled_from([0.0, 0.3, 0.75, 1.0]), max_size=8), st.integers(0, 3))
def test_certain_failures_do_not_extend_the_support(probabilities: list[float], extra: int) -> None:
    """Trials that never succeed add nothing: the support, cdf and tail stop where the mass does."""
    dist = PoissonBinomial([*probabilities, *([0.0] * extra)])
    top = int(dist.support[1])
    assert top == sum(p > 0 for p in probabilities)
    assert float(dist.cdf(top)) == 1.0
    assert float(dist.pdf(np.array([top]))[0]) > 0 or top == 0
    assert float(dist.quantile(1.0)) == top
