#!/usr/bin/env python3
"""Tests for exp, log, sin and cos of a random variable."""

from math import isclose
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from distribution_algebra import (
    Lognormal,
    Normal,
    P,
    Uniform,
    VectorizedDistribution,
    cos,
    exp,
    log,
    sin,
)
from distribution_algebra.config import Config
from tests.conftest import named_distributions, with_every_named_distribution

SEED = 86
SAMPLE_SIZE = 10_000
# Sampled probabilities are within this of the exact ones: 6 standard errors.
SAMPLED = 6 * 0.5 / SAMPLE_SIZE**0.5
# exp overflows a float above about 709.
EXP_LIMIT = 700.0
# Sampling properties draw a fresh sample per example, so they run fewer examples.
sampled = settings(max_examples=max(10, settings().max_examples * 3 // 10))


@pytest.fixture(autouse=True)
def sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other tests shrink the library-wide sample size; these checks need a real one.
    monkeypatch.setattr(Config, "sample_size", SAMPLE_SIZE)
    monkeypatch.setattr(Config, "rng", np.random.default_rng(SEED))


normal_parameters = st.tuples(
    st.floats(min_value=-300.0, max_value=300.0), st.floats(min_value=1e-6, max_value=50.0)
)


@given(normal_parameters)
def test_exp_of_normal_is_lognormal(parameters: tuple[float, float]) -> None:
    mean, var = parameters
    # Otherwise the Lognormal's variance is too large for a float.
    assume(2 * mean + 2 * var < EXP_LIMIT)
    result = exp(Normal(mean=mean, var=var))
    assert isinstance(result, Lognormal)
    assert isclose(result.normal_mean, mean, rel_tol=1e-9, abs_tol=1e-9)
    assert isclose(result.normal_var, var, rel_tol=1e-9)


@given(st.from_type(Lognormal))
def test_log_of_lognormal_is_normal(lognormal: Lognormal) -> None:
    result = log(lognormal)
    assert result == Normal(mean=lognormal.normal_mean, var=lognormal.normal_var)
    # And exp undoes it.
    back = exp(result)
    assert isclose(back.mean, lognormal.mean, rel_tol=1e-9)
    assert isclose(back.var, lognormal.var, rel_tol=1e-9)


@pytest.mark.parametrize(
    "normal",
    [
        Normal(mean=350.0, var=10.0),  # The Lognormal's variance overflows.
        Normal(mean=-1000.0, var=1.0),  # Its mean and variance underflow to 0.
    ],
)
def test_exp_of_normal_samples_when_lognormal_is_not_a_float(normal: Normal) -> None:
    result = exp(normal)
    assert isinstance(result, VectorizedDistribution)
    assert P(result >= 0) == 1


@given(named_distributions())
@with_every_named_distribution()
@sampled
def test_log_needs_a_positive_variable(named: tuple[Any, Any]) -> None:
    dist, _ = named
    if P(dist <= 0) > 0:
        with pytest.raises(ValueError, match="positive"):
            log(dist)
        return
    # log is increasing, so log(X) <= log(c) exactly when X <= c.
    c = float(dist.median)
    assert abs(P(log(dist) <= np.log(c)) - float(dist.cdf(c))) <= SAMPLED


def test_log_of_a_sample_with_values_at_most_zero_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        log(Normal(mean=0, var=1) * Uniform(low=1, high=2))


@given(named_distributions())
@with_every_named_distribution()
@sampled
def test_exp_minus_the_same_variable_is_at_least_one(named: tuple[Any, Any]) -> None:
    # exp(x) >= 1 + x for every x, so this holds only if both terms share one draw.
    dist, _ = named
    assume(dist.quantile(1 - 1e-9) < EXP_LIMIT)
    assert P(exp(dist) - dist >= 1 - 1e-9) == 1


@given(named_distributions())
@with_every_named_distribution()
@sampled
def test_log_of_exp_is_the_same_variable(named: tuple[Any, Any]) -> None:
    dist, _ = named
    assume(dist.quantile(1 - 1e-9) < EXP_LIMIT and dist.quantile(1e-9) > -EXP_LIMIT)
    difference = log(exp(dist)) - dist
    assert np.allclose(difference.sample, 0, atol=1e-9 * (1 + abs(dist.mean)))


@given(named_distributions())
@with_every_named_distribution()
@sampled
def test_sin_and_cos_of_the_same_variable(named: tuple[Any, Any]) -> None:
    dist, _ = named
    s, c = sin(dist), cos(dist)
    assert P(s <= 1) == 1 and P(s >= -1) == 1
    assert P(c <= 1) == 1 and P(c >= -1) == 1
    # sin² + cos² = 1 only if both are computed from one draw of the variable.
    assert np.allclose((s**2 + c**2).sample, 1)


@given(st.floats(min_value=-10.0, max_value=10.0), st.floats(min_value=0.0, max_value=2.0))
@sampled
def test_cos_of_a_normal_has_the_known_mean(mean: float, var: float) -> None:
    # E[cos X] = cos(mean) * exp(-var / 2) for X ~ Normal(mean, var).
    assume(var > 0)
    result = cos(Normal(mean=mean, var=var))
    assert abs(result.mean - np.cos(mean) * np.exp(-var / 2)) <= 6 / SAMPLE_SIZE**0.5
