#!/usr/bin/env python3
"""Check `given`, observations with `==`, conditional `P`, `covariance` and `correlation`."""

import operator
from collections.abc import Callable, Iterator
from itertools import product
from math import erf, exp, floor, pi, sqrt
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Binomial,
    Categorical,
    Die,
    Event,
    Gamma,
    Normal,
    P,
    Poisson,
    Truncated,
    VectorizedDistribution,
    correlation,
    covariance,
    maximum,
    minimum,
)
from distribution_algebra import given as given_
from distribution_algebra.config import config_context
from tests.conftest import named_distributions, with_every_named_distribution

SEED = 20261214

# Properties that draw a sample per example try a share of the profile's examples.
sampled_property = settings(max_examples=max(10, settings().max_examples * 3 // 10))

middle = st.floats(min_value=0.2, max_value=0.8)
finite = st.floats(min_value=-5, max_value=5)
variances = st.floats(min_value=0.1, max_value=10)
nonzero = st.floats(min_value=0.2, max_value=5) | st.floats(min_value=-5, max_value=-0.2)
OPERATORS: dict[str, Callable[[Any, Any], Event]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED):
        yield


def _normal(mean: float, var: float) -> Normal:
    return Normal(mean=mean, var=var)


# --- An event about the variable itself is a truncation. ---


@given(named_distributions(), middle, st.sampled_from(sorted(OPERATORS)))
@with_every_named_distribution(q=0.4, op=">")
@with_every_named_distribution(q=0.6, op="<=")
@with_every_named_distribution(q=0.4, op=">=")
@with_every_named_distribution(q=0.6, op="<")
def test_event_about_the_variable_is_a_truncation(
    named: tuple[Any, Any], q: float, op: str
) -> None:
    dist, _ = named
    bound = float(dist.quantile(q))
    event = OPERATORS[op](dist, bound)
    assume(P(event) > 0)
    result = given_(dist, event)
    assert isinstance(result, Truncated)
    assert result.base is dist
    if dist.is_continuous:
        # Strict and non-strict agree for a continuous variable.
        expected = {">": (bound, np.inf), ">=": (bound, np.inf)}
        assert (result.low, result.high) == expected.get(op, (-np.inf, bound))
    else:
        # Whole-number bounds: `X > 3` is `X >= 4`, and `X < 3` is `X <= 2`.
        expected = {
            ">": (floor(bound) + 1, np.inf),
            ">=": (np.ceil(bound), np.inf),
            "<": (-np.inf, np.ceil(bound) - 1),
            "<=": (-np.inf, floor(bound)),
        }
        assert (result.low, result.high) == expected[op]


@given(named_distributions(), middle, middle)
@with_every_named_distribution(p=0.2, q=0.8)
def test_several_events_about_the_variable_give_an_interval(
    named: tuple[Any, Any], p: float, q: float
) -> None:
    dist, _ = named
    low, high = sorted((float(dist.quantile(p)), float(dist.quantile(q))))
    assume(P(dist <= high) - P(dist < low) > 1e-3)
    result = given_(dist, dist >= low, dist <= high)
    assert (result.low, result.high) == (low, high)


# --- Independent variables are not changed. ---


@given(named_distributions(), named_distributions())
@with_every_named_distribution(other=_normal(0, 1))
def test_an_independent_event_changes_nothing(named: tuple[Any, Any], other: Any) -> None:
    dist, _ = named
    event_variable = other if isinstance(other, Normal) else other[0]
    assert given_(dist, event_variable > 0) is dist
    assert P(dist > 0, given=event_variable > 0) == P(dist > 0)


# --- Variables with finitely many values are listed exactly. ---


def _brute_force(
    sides: tuple[int, int], keep: Callable[[int, int], bool]
) -> dict[int, float]:
    """The first die's distribution given `keep(first, second)`, by counting pairs."""
    counts: dict[int, int] = {}
    for first, second in product(range(1, sides[0] + 1), range(1, sides[1] + 1)):
        if keep(first, second):
            counts[first] = counts.get(first, 0) + 1
    total = sum(counts.values())
    return {face: count / total for face, count in counts.items()}


@given(st.integers(2, 8), st.integers(2, 8), st.integers(2, 16))
@example(sides_first=6, sides_second=6, total=10)
def test_dice_given_their_total_match_counting(
    sides_first: int, sides_second: int, total: int
) -> None:
    assume(total <= sides_first + sides_second)
    first, second = Die(sides_first), Die(sides_second)
    result = given_(first, first + second >= total)
    expected = _brute_force(
        (sides_first, sides_second), lambda a, b: a + b >= total
    )
    assert isinstance(result, Categorical)
    assert dict(result.pmf) == pytest.approx(expected)
    p_big_first = P(first >= sides_first, given=first + second >= total)
    assert p_big_first == pytest.approx(expected.get(sides_first, 0.0))


@given(st.integers(2, 8), st.integers(2, 8), st.integers(2, 8))
@example(sides=6, low=2, high=11)
def test_several_events_must_all_hold(sides: int, low: int, high: int) -> None:
    assume(low <= high <= 2 * sides)
    first, second = Die(sides), Die(sides)
    total = first + second
    result = given_(total, total >= low, total <= high)
    assert (result.low, result.high) == (low, high)
    # Every outcome that survives lies in the interval.
    assert result.support[0] >= max(low, 2)
    assert result.support[1] <= min(high, 2 * sides)


def test_two_children() -> None:
    older, younger = Binomial(n=1, p=0.5), Binomial(n=1, p=0.5)
    boys = older + younger
    assert P(boys >= 2, given=boys >= 1) == pytest.approx(1 / 3)
    assert P(younger >= 1, given=older >= 1) == pytest.approx(1 / 2)


def test_boy_born_on_a_tuesday() -> None:
    first = Categorical({kind: 1 / 14 for kind in range(14)})
    second = Categorical({kind: 1 / 14 for kind in range(14)})
    both = P(
        maximum(first, second) <= 6,
        given=minimum(first, second) <= 0,
    )
    assert both == pytest.approx(13 / 27)


def test_a_positive_test_for_a_rare_condition() -> None:
    sick = Binomial(n=1, p=0.01)
    positive = sick * Binomial(n=1, p=0.9) + (1 - sick) * Binomial(n=1, p=0.05)
    assert P(sick >= 1, given=positive >= 1) == pytest.approx(0.009 / (0.009 + 0.0495))


def test_impossible_events_raise() -> None:
    first, second = Die(6), Die(6)
    with pytest.raises(ValueError, match="cannot happen"):
        given_(first, first + second > 12)


def test_a_variable_that_is_not_whole_is_sampled_from_the_listing() -> None:
    die = Die(6)
    half = die / 2  # Not a whole number, so not a Categorical.
    result = given_(half, die >= 5)
    assert isinstance(result, VectorizedDistribution)
    assert result.mean == pytest.approx(2.75, abs=0.02)


def test_several_variables_given_together_keep_their_pairing() -> None:
    first, second = Die(6), Die(6)
    low, high = given_((first, second), first + second >= 11)
    assert np.all(low.sample + high.sample >= 11)
    assert not low.is_continuous
    assert low.mean == pytest.approx(17 / 3, abs=0.05)


def test_values_beyond_listing_size_are_sampled() -> None:
    huge = Binomial(n=2_000_000, p=0.5)  # Too many values to list.
    coin = Binomial(n=1, p=0.5)
    with config_context(sample_size=5_000):
        result = given_(huge + coin, huge + coin > 1_000_000)
    assert isinstance(result, VectorizedDistribution)
    assert float(result.sample.min()) > 1_000_000


def test_a_product_of_tables_beyond_listing_size_is_sampled() -> None:
    first, second = Die(1_500), Die(1_500)
    with config_context(sample_size=5_000):
        result = given_(first, first + second > 3_000 - 100)
    assert isinstance(result, VectorizedDistribution)
    assert float(result.sample.min()) >= 1_400 - 1


def test_a_variable_with_infinitely_many_values_is_sampled() -> None:
    first, second = Poisson(lam=2.0), Poisson(lam=2.0)
    result = given_(first, first + second >= 4)
    assert isinstance(result, VectorizedDistribution)
    assert not result.is_continuous
    assert float(result.sample.min()) >= 0


# --- Continuous variables are sampled. ---


@sampled_property
@given(finite, variances, finite, variances, st.floats(-1, 1))
@example(m1=0, v1=1, m2=0, v2=1, level=0)
def test_mean_given_a_large_sum_is_sampled_correctly(
    m1: float, v1: float, m2: float, v2: float, level: float
) -> None:
    first, second = _normal(m1, v1), _normal(m2, v2)
    mean_sum, var_sum = m1 + m2, v1 + v2
    threshold = mean_sum + level * sqrt(var_sum)
    alpha = (threshold - mean_sum) / sqrt(var_sum)
    pdf = exp(-(alpha**2) / 2) / sqrt(2 * pi)
    tail = 0.5 * (1 - erf(alpha / sqrt(2)))
    mean_of_sum = mean_sum + sqrt(var_sum) * pdf / tail
    expected = m1 + v1 / var_sum * (mean_of_sum - mean_sum)
    with config_context(sample_size=20_000):
        result = given_(first, first + second > threshold)
    assert abs(result.mean - expected) <= 0.1 * sqrt(v1)


def test_sampled_conditional_probability() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    # For independent standard Normals, P(X > Y | X > 0) = 3/4.
    assert P(first > second, given=first > 0) == pytest.approx(0.75, abs=0.01)


def test_sampled_variables_are_conditioned_entry_by_entry() -> None:
    sample = _normal(0, 1).to_vectorized()
    result = given_(sample, sample > 0)
    assert float(result.sample.min()) > 0
    assert len(result.sample) == len(sample.sample)
    with pytest.raises(ValueError, match="too rare"):
        given_(sample, sample > 1e9)


def test_events_that_almost_never_hold_raise() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    with config_context(sample_size=1_000), pytest.raises(ValueError, match="too rare"):
        given_(first, first + second > 1e9)


def test_berkson_paradox() -> None:
    talent, looks = _normal(0, 1), _normal(0, 1)
    assert correlation(talent, looks) == 0
    admitted_talent, admitted_looks = given_((talent, looks), talent + looks > 0)
    assert correlation(admitted_talent, admitted_looks) == pytest.approx(
        -1 / (pi - 1), abs=0.02
    )


# --- Observing a value with `==`. ---


@given(finite, variances, finite, variances, nonzero, finite)
@example(m1=100, v1=225, m2=0, v2=100, slope=1, observed=130)
def test_observed_normals_update_exactly(
    m1: float, v1: float, m2: float, v2: float, slope: float, observed: float
) -> None:
    skill, luck = _normal(m1, v1), _normal(m2, v2)
    score = slope * skill + luck
    var_score = slope**2 * v1 + v2
    result = given_(skill, score == observed)
    assert isinstance(result, Normal)
    mean = m1 + slope * v1 / var_score * (observed - (slope * m1 + m2))
    assert result.mean == pytest.approx(mean, abs=1e-9)
    assert result.var == pytest.approx(v1 - slope**2 * v1**2 / var_score, rel=1e-9)


@given(finite, variances, finite, variances, nonzero, finite)
def test_observing_a_variable_that_does_not_involve_it_changes_nothing(
    m1: float, v1: float, m2: float, v2: float, slope: float, observed: float
) -> None:
    first, second = _normal(m1, v1), _normal(m2, v2)
    assert given_(first, slope * second == observed) is first


def test_observing_a_constant_or_the_variable_itself_raises() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    constant = (first + second) - first - second
    with pytest.raises(ValueError, match="never varies"):
        given_(first, constant == 0)
    with pytest.raises(ValueError, match="no spread"):
        given_(first + second, first + second == 1)


@given(
    st.floats(min_value=0.01, max_value=100.0),
    st.floats(min_value=-5, max_value=5),
    st.floats(min_value=-12.0, max_value=-6.0),
)
@example(4.0, 0.0, -12.5)
@example(0.25, 0.0, -12.5)
@example(4.0, 0.0, -11.5)
@example(0.25, 0.0, -11.5)
def test_an_observation_that_almost_determines_the_variable_leaves_a_spread_or_raises(
    var: float, observed: float, log_noise: float
) -> None:
    # Y = X + noise leaves X a spread of about `noise_share * var` once Y is seen. Below
    # one part in 10**12 of the prior variance it counts as no spread at all.
    noise_share = 10.0**log_noise
    first = _normal(0, var)
    second = first + _normal(0, noise_share * var)
    if noise_share < 0.5e-12:
        with pytest.raises(ValueError, match="no spread"):
            given_(first, second == observed)
    elif noise_share > 2e-12:
        assert given_(first, second == observed).var > 0


@given(st.integers(min_value=-(10**9), max_value=10**9))
@example(0)
@example(2_000_000)
@example(-5_000_000)
def test_a_support_is_listed_only_up_to_a_million_values_wide(low: int) -> None:
    # An exact `Categorical` comes back whenever every possible value can be listed.
    for width, listed in ((999_999, True), (1_000_000, False)):
        x = Categorical({low: 0.5, low + width: 0.5})
        result = given_(x, x + Binomial(n=1, p=0.5) >= low + 1)
        assert isinstance(result, Categorical) == listed


def test_a_whole_number_observation_is_listed() -> None:
    first, second = Die(6), Die(6)
    result = given_(first, first + second == 8)
    assert dict(result.pmf) == pytest.approx({face: 1 / 5 for face in range(2, 7)})


def test_a_whole_number_observation_is_sampled_when_values_are_unbounded() -> None:
    first, second = Poisson(lam=2.0), Poisson(lam=2.0)
    result = given_(first, first + second == 5)
    assert result.mean == pytest.approx(2.5, abs=0.05)


def test_observing_a_continuous_variable_that_is_not_jointly_normal_raises() -> None:
    first, second = Gamma(shape=2.0, scale=1.0), Gamma(shape=3.0, scale=1.0)
    with pytest.raises(ValueError, match="probability zero"):
        given_(first, first + second == 4.0)


# --- Normals that share a variable stay exact. ---


@given(finite, variances, finite, variances, nonzero, nonzero, finite)
@example(m1=0, v1=1, m2=0, v2=1, a=2, b=3, c=1)
def test_sums_of_dependent_normals_stay_normal(
    m1: float, v1: float, m2: float, v2: float, a: float, b: float, c: float
) -> None:
    first, second = _normal(m1, v1), _normal(m2, v2)
    # Every operator in one expression: it is  c - (a X + Z) / b  =  -a/b X - 1/b Z + c.
    other = 2 + (c - (a * first + second) / b) - 1
    total = first + other
    assert isinstance(total, Normal)
    # X + other  has X-coefficient  1 - a/b  and Z-coefficient  -1/b.
    cx, cz = 1 - a / b, -1 / b
    assert total.mean == pytest.approx(cx * m1 + cz * m2 + c + 1, abs=1e-9)
    assert total.var == pytest.approx(cx**2 * v1 + cz**2 * v2, rel=1e-9)
    difference = -first - other
    assert isinstance(difference, Normal)
    assert covariance(first, other) == pytest.approx(-a / b * v1, abs=1e-9)


def test_dependent_normals_that_cancel_leave_a_constant() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    nothing = (first + second) - first - second
    assert nothing.var == pytest.approx(0, abs=1e-20)
    assert nothing.mean == pytest.approx(0, abs=1e-12)


def test_dependent_normals_under_other_operations_are_sampled() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    product = first * (first + second)
    assert isinstance(product, VectorizedDistribution)
    assert product.mean == pytest.approx(1, abs=0.05)  # E[X^2 + X Z] = 1.


def test_long_chains_of_dependent_normals_are_still_correct() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    other = first + second
    for _ in range(40):
        other = other + 1
    total = first + other
    assert total.mean == pytest.approx(40, abs=0.05)
    assert total.var == pytest.approx(5, abs=0.1)


# --- Covariance and correlation. ---


@given(finite, variances, finite, variances, nonzero)
@example(m1=0, v1=1, m2=0, v2=1, slope=1)
def test_correlation_of_normals_is_exact(
    m1: float, v1: float, m2: float, v2: float, slope: float
) -> None:
    first, second = _normal(m1, v1), _normal(m2, v2)
    other = slope * first + second
    assert covariance(first, other) == pytest.approx(slope * v1)
    expected = slope * v1 / sqrt(v1 * (slope**2 * v1 + v2))
    assert correlation(first, other) == pytest.approx(expected)
    assert correlation(first, first) == pytest.approx(1)
    assert correlation(first, -first * 3) == pytest.approx(-1)
    assert correlation(first, second) == 0


@sampled_property
@given(named_distributions(), st.floats(0.2, 5), finite)
@with_every_named_distribution(slope=2.0, shift=1.0)
def test_an_increasing_line_of_a_variable_has_correlation_one(
    named: tuple[Any, Any], slope: float, shift: float
) -> None:
    dist, _ = named
    assume(np.isfinite(dist.var) and dist.var > 0)
    with config_context(sample_size=2_000):
        other = slope * dist + shift
        with np.errstate(invalid="ignore"):  # A sample that never varies gives nan.
            value = correlation(dist, other)
        assert np.isnan(value) or value == pytest.approx(1, abs=1e-6)
        assert covariance(dist, Beta(alpha=2.0, beta=2.0)) == 0
        assert correlation(dist, Beta(alpha=2.0, beta=2.0)) == 0


def test_correlation_of_sampled_sums() -> None:
    first, second = Poisson(lam=1.0), Poisson(lam=3.0)
    total = first + second
    assert covariance(first, total) == pytest.approx(1.0, abs=0.05)
    assert correlation(first, total) == pytest.approx(0.5, abs=0.02)


# --- A conditioned variable cannot be combined with what it was conditioned on. ---


@given(finite, variances, finite, variances)
@example(m1=0, v1=1, m2=0, v2=1)
def test_a_conditioned_variable_refuses_the_variables_of_its_event(
    m1: float, v1: float, m2: float, v2: float
) -> None:
    first, second = _normal(m1, v1), _normal(m2, v2)
    kept = given_(first, first + second > m1 + m2)
    for combine in (
        lambda: kept + second,
        lambda: second * kept,
        lambda: (kept + 1) - second,  # Passed on through later operations.
        lambda: P(kept > second),
    ):
        with pytest.raises(ValueError, match="Condition them together"):
            combine()
    # Variables that were not part of the event combine freely.
    other = _normal(m2, v2)
    assert (kept + other).mean == pytest.approx(kept.mean + m2, abs=0.05 * sqrt(v1 + v2))


def test_an_observation_and_an_event_on_the_variable_itself_are_also_guarded() -> None:
    skill = _normal(100, 225)
    score = skill + _normal(0, 100)
    after = given_(skill, score == 130)
    with pytest.raises(ValueError, match="Condition them together"):
        after + score
    retest = after + _normal(0, 100)  # Fresh luck is independent of the observation.
    assert retest.mean == pytest.approx(100 + 225 / 325 * 30)
    positive = given_(skill, skill > 100)
    with pytest.raises(ValueError, match="Condition them together"):
        positive + skill


def test_variables_conditioned_together_combine() -> None:
    first, second = Die(6), Die(6)
    low, high = given_((first, second), first + second >= 11)
    assert float((low + high).mean) >= 11
    discrete = given_(first, first + second == 8)
    with pytest.raises(ValueError, match="Condition them together"):
        discrete + second


# --- `==` against a number is an event; against a distribution it compares parameters. ---


@given(named_distributions(), st.integers(-3, 20))
@with_every_named_distribution(k=2)
def test_equals_a_number_is_an_event_with_the_right_probability(
    named: tuple[Any, Any], k: int
) -> None:
    dist, reference = named
    event = dist == k
    assert isinstance(event, Event)
    if dist.is_continuous:
        assert P(event) == 0
    else:
        assert P(event) == pytest.approx(float(reference.pmf(k)), abs=1e-12)
        assert P(dist == k + 0.5) == 0


@given(named_distributions())
@with_every_named_distribution()
def test_equals_another_distribution_still_compares_parameters(named: tuple[Any, Any]) -> None:
    dist, _ = named
    assert (dist == dist) is True
    assert (dist == 3) is not True


def test_equals_a_number_on_a_sample_is_an_event() -> None:
    sample = Die(6).to_vectorized()
    assert P(sample == 3) == pytest.approx(1 / 6, abs=0.01)


def test_a_whole_number_variable_given_one_of_its_values() -> None:
    die = Die(6)
    result = given_(die, die == 4)
    assert P(result == 4) == pytest.approx(1)
    assert P(result == 3) == 0


def test_an_observation_of_a_continuous_variable_stands_alone() -> None:
    first, second = _normal(0, 1), _normal(0, 1)
    total = first + second
    with pytest.raises(ValueError, match="cannot be combined"):
        given_(first, total == 1, total > 0)
    with pytest.raises(ValueError, match="cannot be combined"):
        given_((first, second), total == 1)


def test_samples_compare_by_entries_and_not_with_other_kinds() -> None:
    sample = Die(6).to_vectorized()
    assert sample == VectorizedDistribution(sample=sample.sample.copy(), is_continuous=False)
    assert not sample == Die(6).to_vectorized()
    assert (sample == "3") is False
