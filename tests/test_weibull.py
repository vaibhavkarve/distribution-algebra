#!/usr/bin/env python3
"""Tests for the Weibull distribution and the rules that produce it."""

from math import pi, sqrt
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, given
from hypothesis import strategies as st

from distribution_algebra import (
    ChiSquared,
    Exponential,
    Gamma,
    Laplace,
    Normal,
    Pareto,
    Rayleigh,
    StudentT,
    VectorizedDistribution,
    Weibull,
    config_context,
    exp,
    minimum,
    truncate,
)
from tests.conftest import scales, shapes

powers = st.floats(min_value=0.1, max_value=10.0)
levels = st.floats(min_value=0.001, max_value=0.999)


@given(shapes, scales, powers, levels)
def test_a_power_maps_every_quantile(shape: float, scale: float, power: float, q: float) -> None:
    dist = Weibull(shape=shape, scale=scale)
    result = dist**power
    assume(power != 1)
    assert isinstance(result, Weibull)
    assert result.quantile(q) == pytest.approx(dist.quantile(q) ** power, rel=1e-9)


@given(scales, powers)
def test_a_power_of_an_exponential_is_weibull(theta: float, power: float) -> None:
    assume(power != 1)
    expected = Weibull(shape=1 / power, scale=theta**power)
    assert Gamma(shape=1, scale=theta) ** power == expected
    assert ChiSquared(df=2) ** power == Weibull(shape=1 / power, scale=2**power)


@given(shapes, scales, st.floats(min_value=0.01, max_value=100.0))
def test_a_positive_factor_scales(shape: float, scale: float, factor: float) -> None:
    dist = Weibull(shape=shape, scale=scale)
    assert factor * dist == Weibull(shape=shape, scale=factor * scale)
    assert dist / factor == Weibull(shape=shape, scale=scale / factor)


def test_multiplying_by_zero_gives_zero() -> None:
    assert np.all((0 * Weibull(shape=2, scale=3)).sample == 0)


@given(shapes, scales, scales, levels)
def test_minimum_multiplies_the_survival_functions(k: float, a: float, b: float, q: float) -> None:
    x, y = Weibull(shape=k, scale=a), Weibull(shape=k, scale=b)
    smaller = minimum(x, y)
    assert isinstance(smaller, Weibull)
    t = smaller.quantile(q)
    assert 1 - (1 - x.cdf(t)) * (1 - y.cdf(t)) == pytest.approx(q, rel=1e-6)


@given(scales, scales)
def test_minimum_with_an_exponential_of_shape_one(a: float, b: float) -> None:
    expected = Gamma(shape=1, scale=1 / (1 / a + 1 / b))
    assert minimum(Weibull(shape=1, scale=a), Gamma(shape=1, scale=b)) == expected
    assert minimum(Gamma(shape=1, scale=b), Weibull(shape=1, scale=a)) == expected


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (Weibull(shape=2, scale=1), Weibull(shape=3, scale=1)),
        (Weibull(shape=1e-4, scale=1), Weibull(shape=1e-4, scale=1)),
    ],
)
def test_other_minima_are_sampled(x: Weibull, y: Weibull) -> None:
    with config_context(rng=0):
        assert isinstance(minimum(x, y), VectorizedDistribution)


def test_shape_one_follows_the_exponential_rules() -> None:
    def one(scale: float = 2.0) -> Weibull:
        return Weibull(shape=1, scale=scale)

    for total in (
        one() + Exponential(rate=0.5),
        Exponential(rate=0.5) + one(),
        one() + one(),
        ChiSquared(df=2) + one(),
        one() + ChiSquared(df=2),
    ):
        assert total == Gamma(shape=2, scale=2)
    for difference in (
        one() - Exponential(rate=0.5),
        Exponential(rate=0.5) - one(),
        one() - one(),
        ChiSquared(df=2) - one(),
    ):
        assert difference == Laplace(loc=0, scale=2)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: Weibull(shape=2, scale=1) + Weibull(shape=2, scale=1),
        lambda: Weibull(shape=2, scale=1) - 1,
        lambda: Weibull(shape=2, scale=1) * -1,
        lambda: Weibull(shape=2, scale=1) / -1,
        lambda: Weibull(shape=2, scale=1) ** -1,
        lambda: Weibull(shape=2, scale=1e200) ** 2,
        lambda: Gamma(shape=2, scale=1) ** 2,
        lambda: ChiSquared(df=3) ** 2,
    ],
)
def test_operations_without_a_rule_are_sampled(operation: Any) -> None:
    with config_context(rng=0), np.errstate(over="ignore"):
        assert isinstance(operation(), VectorizedDistribution)


def test_distance_of_a_two_dimensional_normal_error_is_rayleigh() -> None:
    distance = (Normal(mean=0, var=4) ** 2 + Normal(mean=0, var=4) ** 2) ** 0.5
    assert distance == Rayleigh(scale=2)
    assert distance.mean == pytest.approx(2 * sqrt(pi / 2))


def test_a_normal_over_a_root_exponential_is_still_student_t() -> None:
    ratio = Normal(mean=0, var=1) / Gamma(shape=1, scale=1) ** 0.5
    assert ratio == StudentT(df=2)


def test_a_reused_variable_stays_dependent() -> None:
    wait = Gamma(shape=1, scale=1)
    with config_context(rng=0):
        gap = wait**2 - wait * wait
    assert np.allclose(gap.sample, 0)


@given(shapes, scales)
def test_moments_and_mode_match_scipy(shape: float, scale: float) -> None:
    dist, reference = Weibull(shape=shape, scale=scale), scipy.stats.weibull_min(shape, scale=scale)
    assert dist.mean == pytest.approx(reference.mean(), rel=1e-9)
    assert dist.var == pytest.approx(reference.var(), rel=1e-6)
    assert dist.median == pytest.approx(reference.median(), rel=1e-9)
    if shape > 1:
        below, at, above = dist.pdf(dist.mode * np.array([0.99, 1.0, 1.01]))
        assert at >= max(below, above)
    else:
        assert dist.mode == 0


@pytest.mark.parametrize(("shape", "scale"), [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)])
def test_rejects_bad_parameters(shape: float, scale: float) -> None:
    with pytest.raises(ValueError):
        Weibull(shape=shape, scale=scale)


@given(scales)
def test_exp_of_a_weibull_with_shape_one_is_pareto(scale: float) -> None:
    assert exp(Weibull(shape=1, scale=scale)) == Pareto(shape=1 / scale)


def test_exp_of_other_weibulls_is_sampled() -> None:
    assert isinstance(exp(Weibull(shape=2, scale=0.5)), VectorizedDistribution)


def test_rayleigh_rejects_a_non_positive_scale() -> None:
    with pytest.raises(ValueError):
        Rayleigh(scale=0)


@given(st.floats(min_value=0.2, max_value=0.99), scales, st.floats(min_value=0.05, max_value=0.95))
def test_the_two_sides_of_a_cut_add_up_to_the_mean(shape: float, scale: float, q: float) -> None:
    dist = Weibull(shape=shape, scale=scale)
    cut = float(dist.quantile(q))
    below, above = truncate(dist, high=cut), truncate(dist, low=cut)
    total = dist.cdf(cut) * below.mean + (1 - dist.cdf(cut)) * above.mean
    assert total == pytest.approx(dist.mean, rel=1e-6)
    assert above.var > 0


def test_moments_beyond_the_float_range_are_infinite() -> None:
    cut = truncate(Weibull(shape=0.01, scale=1), low=1)
    assert cut.var == np.inf
