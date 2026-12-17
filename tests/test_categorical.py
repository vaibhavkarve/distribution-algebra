#!/usr/bin/env python3
"""Tests for `Categorical` and `Die`: exact pmfs, exact algebra, and sampled fallbacks."""

from collections.abc import Callable
from itertools import product
from math import isclose
from typing import Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Categorical,
    Die,
    Normal,
    P,
    VectorizedDistribution,
    maximum,
    minimum,
    truncate,
)
from distribution_algebra.config import config_context
from tests.conftest import categoricals

whole_numbers = st.integers(min_value=-20, max_value=20)


def pmf_of(dist: Categorical) -> dict[int, float]:
    """Return the outcomes of `dist` and their probabilities."""
    return dict(dist.pmf)


def listed(
    left: Categorical, right: Categorical, operation: Callable[[int, int], int]
) -> dict[int, float]:
    """Return the law of `operation(X, Y)` for independent X and Y, by listing every pair."""
    result: dict[int, float] = {}
    for (x, p), (y, q) in product(left.pmf, right.pmf):
        result[operation(x, y)] = result.get(operation(x, y), 0.0) + p * q
    return result


def assert_same_law(actual: Any, expected: dict[int, float]) -> None:
    """Check that `actual` is a Categorical with the `expected` probabilities."""
    assert isinstance(actual, Categorical)
    law = pmf_of(actual)
    expected = {x: p for x, p in expected.items() if p > 0}  # Underflowed masses vanish.
    assert law.keys() == expected.keys()
    for outcome, p in expected.items():
        assert isclose(law[outcome], p, rel_tol=1e-9, abs_tol=1e-12)


@given(left=categoricals, right=categoricals)
def test_sums_differences_and_products_list_every_pair(
    left: Categorical, right: Categorical
) -> None:
    assert_same_law(left + right, listed(left, right, lambda x, y: x + y))
    assert_same_law(left - right, listed(left, right, lambda x, y: x - y))
    assert_same_law(left * right, listed(left, right, lambda x, y: x * y))


@given(left=categoricals, right=categoricals)
def test_minimum_and_maximum_list_every_pair(left: Categorical, right: Categorical) -> None:
    assert_same_law(minimum(left, right), listed(left, right, min))
    assert_same_law(maximum(left, right), listed(left, right, max))


@given(dist=categoricals, number=whole_numbers)
def test_whole_numbers_act_on_every_outcome(dist: Categorical, number: int) -> None:
    point = Categorical({number: 1.0})
    assert_same_law(dist + number, listed(dist, point, lambda x, y: x + y))
    assert_same_law(number + dist, listed(dist, point, lambda x, y: x + y))
    assert_same_law(dist - number, listed(dist, point, lambda x, y: x - y))
    assert_same_law(number - dist, listed(point, dist, lambda x, y: x - y))
    assert_same_law(dist * number, listed(dist, point, lambda x, y: x * y))
    assert_same_law(maximum(dist, number), listed(dist, point, max))
    assert_same_law(minimum(number, dist), listed(dist, point, min))


@given(dist=categoricals)
def test_negation_and_absolute_value(dist: Categorical) -> None:
    assert_same_law(-dist, {-x: p for x, p in dist.pmf})
    folded: dict[int, float] = {}
    for x, p in dist.pmf:
        folded[abs(x)] = folded.get(abs(x), 0.0) + p
    assert_same_law(abs(dist), folded)


@given(dist=categoricals)
def test_a_variable_added_to_itself_is_twice_itself(dist: Categorical) -> None:
    assert_same_law(dist + dist, {2 * x: p for x, p in dist.pmf})


@given(dist=categoricals)
def test_moments_and_mode_come_from_the_probabilities(dist: Categorical) -> None:
    mean = sum(x * p for x, p in dist.pmf)
    assert isclose(dist.mean, mean, rel_tol=1e-9, abs_tol=1e-9)
    assert isclose(
        dist.var, sum((x - mean) ** 2 * p for x, p in dist.pmf), rel_tol=1e-9, abs_tol=1e-9
    )
    assert dist.pdf(np.array([dist.mode]))[0] == max(p for _, p in dist.pmf)
    assert dist.support == (min(x for x, _ in dist.pmf), max(x for x, _ in dist.pmf))


@given(dist=categoricals, points=st.lists(st.integers(min_value=-60, max_value=60), min_size=1))
def test_pdf_is_zero_off_the_list(dist: Categorical, points: list[int]) -> None:
    expected = [pmf_of(dist).get(point, 0.0) for point in points]
    assert list(dist.pdf(np.array(points))) == expected


@given(dist=categoricals)
def test_pdf_adds_to_one(dist: Categorical) -> None:
    low, high = dist.support
    assert isclose(dist.pdf(np.arange(low, high + 1)).sum(), 1.0, rel_tol=1e-9)


def test_draws_follow_the_probabilities() -> None:
    dist = Categorical({-1: 0.2, 4: 0.5, 9: 0.3})
    with config_context(rng=7):
        sample = dist.draw(size=100_000)
    for outcome, p in dist.pmf:
        # Six standard errors of a share.
        assert abs((sample == outcome).mean() - p) < 6 * (p * (1 - p) / 100_000) ** 0.5


def test_a_die_is_a_categorical_with_equal_faces() -> None:
    assert Die() == Die(6)
    assert Die(1) == Categorical({1: 1.0})
    assert_same_law(Die(4), {face: 0.25 for face in range(1, 5)})


def test_two_dice_add_to_the_triangular_distribution() -> None:
    two_dice = Die(6) + Die(6)
    assert_same_law(two_dice, {total: (6 - abs(total - 7)) / 36 for total in range(2, 13)})
    assert isclose(P(two_dice >= 10), 6 / 36)
    assert isclose(P(two_dice > 12), 0.0, abs_tol=1e-15)


def test_zero_probabilities_are_dropped_and_rounding_is_absorbed() -> None:
    assert Categorical({1: 0.5, 2: 0.0, 3: 0.5}) == Categorical({1: 0.5, 3: 0.5})
    nearly = Categorical({1: 0.3, 2: 0.7000000001})
    assert isclose(sum(p for _, p in nearly.pmf), 1.0, rel_tol=1e-15)


def test_equal_dictionaries_give_equal_distributions() -> None:
    assert Categorical({3: 0.5, 1: 0.5}) == Categorical({1: 0.5, 3: 0.5})
    assert repr(Die(2)) == "Categorical({1: 0.5, 2: 0.5})"


def test_truncation_conditions_on_a_range_of_outcomes() -> None:
    upper = truncate(Die(6), low=3)
    assert isclose(upper.mean, 4.5)
    assert isclose(P(upper <= 4), 0.5)


def test_non_whole_numbers_and_other_distributions_are_sampled() -> None:
    with config_context(rng=3):
        assert isinstance(Die(6) + 0.5, VectorizedDistribution)
        assert isinstance(Die(6) * 1.5, VectorizedDistribution)
        assert isinstance(Die(6) - Normal(mean=0, var=1), VectorizedDistribution)
        assert isinstance(maximum(Die(6), 2.5), VectorizedDistribution)


def test_tables_too_large_to_list_are_sampled() -> None:
    huge = Die(1_001)  # Pairing two of them needs more than a million entries.
    with config_context(rng=5, sample_size=1_000):
        assert isinstance(huge + Die(1_001), VectorizedDistribution)
        assert isinstance(maximum(huge, Die(1_001)), VectorizedDistribution)


@settings(max_examples=30)
@given(dist=categoricals, q=st.floats(min_value=0.0, max_value=1.0))
def test_quantile_is_the_smallest_outcome_reaching_q(dist: Categorical, q: float) -> None:
    result = int(dist.quantile(q))
    assert result in pmf_of(dist)
    assert float(dist.cdf(result)) >= q or result == dist.support[1]
    below = [x for x, _ in dist.pmf if x < result]
    assert not below or float(dist.cdf(max(below))) < q


def test_outcomes_far_apart_can_be_sampled_after_truncation() -> None:
    # The values span ten million whole numbers, too many to tabulate, and the kept
    # share is under a tenth of a percent, far up the tail.
    dist = Categorical({0: 1 - 3e-4, 10_000_000: 1e-4, 20_000_000: 2e-4})
    rare = truncate(dist, low=1)
    with config_context(rng=11):
        sample = rare.draw(size=30_000)
    assert set(np.unique(sample)) == {10_000_000, 20_000_000}
    assert abs((sample == 20_000_000).mean() - 2 / 3) < 0.02
