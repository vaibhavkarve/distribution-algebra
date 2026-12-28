#!/usr/bin/env python3
"""Tests for the Pareto distribution and the rules that produce it."""

from math import inf
from typing import Any

import numpy as np
import pytest
import scipy.stats
from hypothesis import assume, example, given
from hypothesis import strategies as st

from distribution_algebra import (
    ChiSquared,
    Exponential,
    Gamma,
    Lomax,
    Mixture,
    Pareto,
    VectorizedDistribution,
    config_context,
    exp,
    log,
    minimum,
    truncate,
)
from tests.conftest import locations, scales, shapes

levels = st.floats(min_value=0.001, max_value=0.999)


@given(shapes, scales, locations, st.floats(min_value=0.01, max_value=100), locations, levels)
@example(2.5, 1.5, 1.0, 3.0, 2.0, 0.5)
def test_affine_maps_every_quantile(
    shape: float, scale: float, loc: float, factor: float, shift: float, q: float
) -> None:
    dist = Pareto(shape=shape, scale=scale, loc=loc)
    for result, expected in (
        (factor * dist + shift, factor * dist.quantile(q) + shift),
        (dist / factor - shift, dist.quantile(q) / factor - shift),
    ):
        assert isinstance(result, Pareto)
        assert result.quantile(q) == pytest.approx(expected, rel=1e-9, abs=1e-6)


@given(shapes, st.floats(min_value=0.1, max_value=10), st.floats(min_value=0.1, max_value=5), levels)
@example(2.5, 1.5, 2.0, 0.5)
def test_a_power_maps_every_quantile(shape: float, scale: float, power: float, q: float) -> None:
    assume(power != 1)
    dist = Pareto(shape=shape, scale=scale)
    result = dist**power
    assert isinstance(result, Pareto)
    assert result.quantile(q) == pytest.approx(dist.quantile(q) ** power, rel=1e-9)


@given(shapes, shapes, scales, locations, levels)
def test_minimum_multiplies_the_survival_functions(
    a: float, b: float, scale: float, loc: float, q: float
) -> None:
    x, y = Pareto(shape=a, scale=scale, loc=loc), Pareto(shape=b, scale=scale, loc=loc)
    smaller = minimum(x, y)
    assert smaller == Pareto(shape=a + b, scale=scale, loc=loc)
    t = smaller.quantile(q)
    assert (1 - x.cdf(t)) * (1 - y.cdf(t)) == pytest.approx(1 - smaller.cdf(t))


@given(st.floats(min_value=0.02, max_value=50))
def test_exp_and_log_of_an_exponential(rate: float) -> None:
    size = exp(Exponential(rate=rate))
    assert isinstance(size, Pareto)
    assert (size.shape, size.scale, size.loc) == (pytest.approx(rate), 1, 0)
    assert log(Pareto(shape=rate)) == Gamma(shape=1, scale=1 / rate)


def test_exp_of_chi_squared_with_two_degrees_of_freedom() -> None:
    assert exp(ChiSquared(df=2)) == Pareto(shape=0.5)


def test_log_stays_dependent_on_the_exponential_it_came_from() -> None:
    wait = Exponential(rate=3)
    with config_context(rng=0):
        gap = log(exp(wait)) - wait
    assert np.allclose(gap.sample, 0)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: Pareto(shape=2) + Pareto(shape=2),
        lambda: Pareto(shape=2) - Pareto(shape=2),
        lambda: Pareto(shape=2) * -1,
        lambda: Pareto(shape=2) / -1,
        lambda: Pareto(shape=2) ** -1,
        lambda: Lomax(shape=2) ** 2,
        lambda: Pareto(shape=2, scale=1e200) ** 2,
        lambda: log(Pareto(shape=2, scale=3)),
        lambda: exp(Gamma(shape=2, scale=0.1)),
        lambda: exp(ChiSquared(df=1) / 10),
        lambda: exp(ChiSquared(df=0.5)),
        lambda: minimum(Pareto(shape=2), Pareto(shape=2, scale=2)),
    ],
)
def test_operations_without_a_rule_are_sampled(operation: Any) -> None:
    with config_context(rng=0), np.errstate(over="ignore"):
        assert isinstance(operation(), VectorizedDistribution)


def test_multiplying_by_zero_gives_zero() -> None:
    assert np.all((0 * Pareto(shape=2)).sample == 0)


def test_log_refuses_a_pareto_that_can_be_negative() -> None:
    with pytest.raises(ValueError):
        log(Lomax(shape=2, scale=1) - 1)


@pytest.mark.parametrize(
    ("shape", "mean", "var"), [(0.5, inf, inf), (1.5, 3.0, inf), (3.0, 1.5, 0.75)]
)
def test_heavy_tails_have_infinite_moments(shape: float, mean: float, var: float) -> None:
    dist = Pareto(shape=shape)
    assert (dist.mean, dist.var) == (mean, var)


@given(shapes, scales, locations, st.floats(min_value=1.0, max_value=100))
def test_above_a_point_a_pareto_starts_over(
    shape: float, scale: float, loc: float, times: float
) -> None:
    dist = Pareto(shape=shape, scale=scale, loc=loc)
    cut = truncate(dist, low=loc + scale * times)
    expected = Pareto(shape=shape, scale=scale * times, loc=loc)
    assert cut.mean == pytest.approx(expected.mean, rel=1e-6)
    assert cut.var == pytest.approx(expected.var, rel=1e-6)


@pytest.mark.parametrize(("shape", "scale"), [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)])
def test_rejects_bad_parameters(shape: float, scale: float) -> None:
    with pytest.raises(ValueError):
        Pareto(shape=shape, scale=scale)


def test_a_mixture_with_an_infinite_mean_has_an_infinite_variance() -> None:
    mixed = Mixture([Pareto(shape=0.5), Pareto(shape=3)], [0.5, 0.5])
    assert (mixed.mean, mixed.var) == (inf, inf)


def test_density_is_zero_below_the_start() -> None:
    dist = Pareto(shape=2.5, scale=1.5, loc=1)
    points = np.array([0.0, 2.4, 2.5, 3.0, 50.0])
    expected = scipy.stats.pareto.pdf(points, 2.5, loc=1, scale=1.5)
    assert dist.pdf(points) == pytest.approx(expected)
