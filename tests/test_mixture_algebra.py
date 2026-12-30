#!/usr/bin/env python3
"""Tests for the operations that keep a `Mixture` exact: arithmetic, functions, extrema, truncation."""

from collections.abc import Iterator
from math import inf, isclose
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Beta,
    Binomial,
    Categorical,
    Exponential,
    Gamma,
    Lognormal,
    Mixture,
    Normal,
    Poisson,
    Truncated,
    Uniform,
    VectorizedDistribution,
    exp,
    log,
    maximum,
    minimum,
    sin,
    truncate,
)
from distribution_algebra import (
    given as given_event,
)
from distribution_algebra.config import config_context
from tests.test_mixture import CONTINUOUS, DISCRETE, mixtures

SEED = 20261222
SAMPLE = 20_000
EXAMPLES = [CONTINUOUS, DISCRETE]

LOGNORMALS = Mixture([Lognormal(mean=1.0, var=0.5), Lognormal(mean=3.0, var=1.0)], [0.3, 0.7])
CENTERED = Mixture([Normal(mean=0.0, var=1.0), Normal(mean=0.0, var=4.0)], [0.4, 0.6])
EXPONENTIALS = Mixture([Exponential(rate=1.0), Exponential(rate=4.0)], [0.4, 0.6])
DICE = Mixture([Categorical({1: 0.5, 2: 0.5}), Categorical({3: 0.25, 6: 0.75})], [0.5, 0.5])


@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    """Seed every test, so that sampled comparisons are repeatable."""
    with config_context(rng=SEED):
        yield


def sampled_quantiles_agree(exact: Any, reference: Any) -> None:
    """Assert that `exact` has the quantiles of the sample `reference`, within sampling noise."""
    assert isinstance(exact, Mixture)
    for q in (0.1, 0.5, 0.9):
        spread = float(reference.quantile(0.95) - reference.quantile(0.05))
        assert isclose(float(exact.quantile(q)), float(reference.quantile(q)), abs_tol=0.05 * spread)


def test_the_product_of_a_mixture_and_an_independent_variable_is_exact() -> None:
    other = Lognormal(mean=1.2, var=0.3)
    product = LOGNORMALS * other
    assert isinstance(product, Mixture)
    assert product.weights == LOGNORMALS.weights
    assert product.components == tuple(c * other for c in LOGNORMALS.components)
    sampled_quantiles_agree(product, LOGNORMALS.to_vectorized() * other.to_vectorized())


def test_the_quotient_of_a_mixture_by_an_independent_variable_is_exact() -> None:
    other = Lognormal(mean=1.2, var=0.3)
    quotient = LOGNORMALS / other
    assert isinstance(quotient, Mixture)
    assert quotient.components == tuple(c / other for c in LOGNORMALS.components)
    sampled_quantiles_agree(quotient, LOGNORMALS.to_vectorized() / other.to_vectorized())


def test_the_product_of_two_mixtures_lists_every_pair_of_components() -> None:
    other = Mixture([Lognormal(mean=1.0, var=1.0), Lognormal(mean=2.0, var=0.5)], [0.2, 0.8])
    product = LOGNORMALS * other
    assert isinstance(product, Mixture)
    assert len(product.components) == 4
    assert product.weights == pytest.approx((0.06, 0.24, 0.14, 0.56))
    assert product.mean == pytest.approx(LOGNORMALS.mean * other.mean)


def test_a_mixture_to_a_power_is_exact() -> None:
    squared = LOGNORMALS**2
    assert isinstance(squared, Mixture)
    assert squared.components == tuple(c**2 for c in LOGNORMALS.components)
    assert float(squared.cdf(3.0)) == pytest.approx(float(LOGNORMALS.cdf(3.0**0.5)))
    assert isinstance(2**CENTERED, Mixture)
    assert isinstance(6 / LOGNORMALS, Mixture)
    assert isinstance(LOGNORMALS ** Lognormal(mean=1.0, var=0.1), VectorizedDistribution)


def test_the_square_of_a_centered_mixture_is_a_mixture_of_chi_squared() -> None:
    assert isinstance(CENTERED * CENTERED, Mixture)  # The same variable twice is its square.
    squared = CENTERED**2
    assert isinstance(squared, Mixture)
    assert squared.mean == pytest.approx(CENTERED.var)


def test_the_absolute_value_exp_and_log_of_a_mixture_are_exact() -> None:
    folded = abs(CENTERED)
    assert isinstance(folded, Mixture)
    assert folded.mean == pytest.approx(0.4 * (2 / np.pi) ** 0.5 + 0.6 * 2 * (2 / np.pi) ** 0.5)
    lognormal = exp(Mixture([Normal(mean=0.0, var=1.0), Normal(mean=1.0, var=2.0)], [0.5, 0.5]))
    assert isinstance(lognormal, Mixture)
    assert lognormal.components == tuple(exp(c) for c in (Normal(mean=0.0, var=1.0), Normal(mean=1.0, var=2.0)))
    back = log(LOGNORMALS)
    assert isinstance(back, Mixture)
    assert back.components == tuple(log(c) for c in LOGNORMALS.components)
    assert back.weights == LOGNORMALS.weights


def test_operations_without_an_exact_rule_are_sampled() -> None:
    mix = CONTINUOUS[0]
    assert isinstance(abs(mix), VectorizedDistribution)
    assert isinstance(sin(mix), VectorizedDistribution)
    assert isinstance(exp(mix), VectorizedDistribution)
    assert isinstance(mix * mix.components[0], VectorizedDistribution)


def test_log_of_a_mixture_that_can_be_negative_raises() -> None:
    with pytest.raises(ValueError):
        log(CONTINUOUS[0])


@given(
    st.lists(st.floats(0.1, 10.0), min_size=1, max_size=4),
    st.floats(0.1, 10.0),
    st.floats(0.0, 20.0),
)
def test_the_minimum_with_an_exponential_follows_the_survival_function(
    rates: list[float], other: float, x: float
) -> None:
    mix = Mixture([Exponential(rate=r) for r in rates], [1 / len(rates)] * len(rates))
    wait = Exponential(rate=other)
    smallest = minimum(mix, wait)
    assert isinstance(smallest, Mixture)
    assert float(smallest._sf(x)) == pytest.approx(float(mix._sf(x)) * float(wait._sf(x)), rel=1e-9)


@given(
    st.lists(st.floats(0.2, 10.0), min_size=1, max_size=4),
    st.floats(0.2, 10.0),
    st.floats(0.0, 1.0),
)
def test_the_maximum_with_a_beta_follows_the_cdf(shapes: list[float], other: float, x: float) -> None:
    mix = Mixture([Beta(alpha=a, beta=1.0) for a in shapes], [1 / len(shapes)] * len(shapes))
    best = Beta(alpha=other, beta=1.0)
    largest = maximum(best, mix)
    assert isinstance(largest, Mixture)
    assert float(largest.cdf(x)) == pytest.approx(float(mix.cdf(x)) * float(best.cdf(x)), rel=1e-9)


def test_the_extrema_of_mixtures_of_dice_are_exact() -> None:
    other = Mixture([Categorical({2: 0.5, 5: 0.5}), Categorical({1: 1.0})], [0.5, 0.5])
    for pair in (minimum(DICE, other), maximum(DICE, other), minimum(DICE, 3), maximum(4, DICE)):
        assert isinstance(pair, Mixture)
    top = maximum(DICE, other)
    for k in range(0, 8):
        assert float(top.cdf(k)) == pytest.approx(float(DICE.cdf(k)) * float(other.cdf(k)))
    assert float(minimum(DICE, 3).cdf(2)) == pytest.approx(float(DICE.cdf(2)))
    assert float(minimum(DICE, 3).cdf(3)) == 1.0


def test_an_extremum_that_is_not_exact_for_every_component_is_sampled() -> None:
    assert isinstance(maximum(EXPONENTIALS, Exponential(rate=2.0)), VectorizedDistribution)
    assert isinstance(minimum(EXPONENTIALS, 1.0), VectorizedDistribution)
    assert isinstance(minimum(EXPONENTIALS, Normal(mean=0, var=1).to_vectorized()), VectorizedDistribution)


def interval_for(mix: Mixture[Any], low_q: float, high_q: float) -> tuple[float, float]:
    """Return the `low_q` and `high_q` quantiles of `mix`, the ends of a truncation interval."""
    return float(mix.quantile(low_q)), float(mix.quantile(high_q))


@given(mixtures(), st.floats(0.05, 0.45), st.floats(0.55, 0.95), st.floats(0.0, 1.0))
@settings(max_examples=max(10, settings().max_examples * 3 // 10))
def test_truncating_a_mixture_conditions_its_cdf(
    mixed: Any, low_q: float, high_q: float, where: float
) -> None:
    mix = mixed[0]
    low, high = interval_for(mix, low_q, high_q)
    assume(low < high)
    below = float(mix.cdf(low if mix.is_continuous else low - 1))
    kept = float(mix.cdf(high)) - below
    assume(kept > 1e-6)
    cut = truncate(mix, low=low, high=high)
    assert isinstance(cut, Mixture)
    x = low + where * (high - low)
    expected = (float(mix.cdf(x)) - below) / kept
    assert float(cut.cdf(x)) == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("mixed", EXAMPLES)
def test_truncating_a_mixture_reweights_the_components(mixed: Any) -> None:
    mix = mixed[0]
    low, high = interval_for(mix, 0.2, 0.8)
    cut = truncate(mix, low=low, high=high)
    assert isinstance(cut, Mixture)
    assert sum(cut.weights) == pytest.approx(1.0)
    assert float(cut.quantile(0.0)) >= low
    assert float(cut.quantile(1.0)) <= high
    assert cut.mean == pytest.approx(float(truncate(mix.to_vectorized(), low, high).mean), rel=0.1)


def test_a_component_outside_the_interval_drops_out() -> None:
    mix = Mixture([Uniform(low=0, high=1), Uniform(low=10, high=11)], [0.5, 0.5])
    cut = truncate(mix, low=5)
    assert isinstance(cut, Mixture)
    assert cut.components == (Truncated(base=Uniform(low=10, high=11), low=5, high=inf),)
    assert cut.mean == pytest.approx(10.5)
    assert float(cut.cdf(10.5)) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        truncate(mix, low=20)


def test_given_an_event_about_a_mixture_is_exact() -> None:
    mix = Mixture([Poisson(lam=2.0), Binomial(n=10, p=0.5)], [0.5, 0.5])
    big = given_event(mix, mix >= 4)
    assert isinstance(big, Mixture)
    assert float(big.cdf(3)) == 0.0
    assert float(big.cdf(4)) == pytest.approx(float(mix.pdf(np.array([4]))[0]) / float(mix._sf(3)))
    far = given_event(LOGNORMALS, LOGNORMALS > 8.0)
    assert isinstance(far, Mixture)
    assert far.weights[1] > far.weights[0] > 0


def test_truncated_components_truncate_again_exactly() -> None:
    once = truncate(CENTERED, low=-1.0)
    twice = truncate(once, high=1.0)
    assert isinstance(twice, Mixture)
    assert sum(twice.weights) == pytest.approx(1.0)
    assert float(twice.quantile(1.0)) <= 1.0
    direct = truncate(CENTERED, low=-1.0, high=1.0)
    assert float(twice.cdf(0.3)) == pytest.approx(float(direct.cdf(0.3)))


def test_gamma_and_normal_components_agree_with_sampling() -> None:
    mix = Mixture([Gamma(shape=2.0, scale=1.0), Gamma(shape=5.0, scale=1.0)], [0.5, 0.5])
    scaled = mix * 2.5
    assert isinstance(scaled, Mixture)
    reference = mix.to_vectorized() * 2.5
    sampled_quantiles_agree(scaled, reference)
    big = truncate(mix, low=4.0)
    sample = mix.draw(SAMPLE)
    assert float(big.mean) == pytest.approx(float(sample[sample >= 4.0].mean()), rel=0.03)


def test_a_truncated_mixture_built_directly_stays_exact_in_its_upper_tail() -> None:
    mix = CONTINUOUS[0]
    cut = float(mix.quantile(0.9))
    truncated = Truncated(base=mix, low=cut)
    assert float(truncated.quantile(0.5)) == pytest.approx(float(mix.quantile(0.95)), rel=1e-9)
    assert float(truncated.quantile(1.0)) == float(mix.support[1])
