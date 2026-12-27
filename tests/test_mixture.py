#!/usr/bin/env python3
"""Tests for `Mixture`: exact pdf, cdf, moments and quantiles, sampling and validation."""

from collections.abc import Iterator
from math import inf, isclose, isinf, isnan, ulp
from typing import Any

import numpy as np
import pytest
import scipy
from hypothesis import assume, example, given
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Categorical,
    Cauchy,
    Gamma,
    Mixture,
    Normal,
    P,
    Poisson,
    VectorizedDistribution,
    truncate,
)
from distribution_algebra.config import config_context
from tests.conftest import EVERY_NAMED, inner_probabilities, named_distributions, rounding

SEED = 20261217
SAMPLE = 20_000

# Each property runs on every example below as well as on drawn mixtures: one with
# continuous components and one with discrete components.
Mixed = tuple[Mixture[Any], list[tuple[Any, Any]], list[float]]


def _mixed(named: list[tuple[Any, Any]], weights: list[float]) -> Mixed:
    """Return the mixture of the `named` distributions, with the scipy versions it is checked against."""
    return Mixture([dist for dist, _ in named], weights), named, weights


CONTINUOUS = _mixed(
    [
        (Normal(mean=-2.0, var=1.0), scipy.stats.norm(-2.0, 1.0)),
        (Normal(mean=3.0, var=4.0), scipy.stats.norm(3.0, 2.0)),
        (Gamma(shape=2.0, scale=1.5), scipy.stats.gamma(2.0, scale=1.5)),
    ],
    [0.3, 0.5, 0.2],
)
DISCRETE = _mixed(
    [
        (Binomial(n=20, p=0.3), scipy.stats.binom(20, 0.3)),
        (Poisson(lam=4.5), scipy.stats.poisson(4.5)),
        (
            Categorical({-2: 0.1, 0: 0.4, 3: 0.2, 7: 0.3}),
            scipy.stats.rv_discrete(values=([-2, 0, 3, 7], [0.1, 0.4, 0.2, 0.3])).freeze(),
        ),
    ],
    [0.25, 0.25, 0.5],
)
EXAMPLES = [CONTINUOUS, DISCRETE]


@st.composite
def mixtures(draw: st.DrawFn) -> Mixed:
    """Draw a mixture of one to four named distributions that are all continuous or all discrete."""
    named = draw(st.lists(named_distributions(), min_size=1, max_size=4))
    named = [n for n in named if n[0].is_continuous == named[0][0].is_continuous]
    raw = draw(st.lists(st.floats(0.05, 1.0), min_size=len(named), max_size=len(named)))
    return _mixed(named, [w / sum(raw) for w in raw])



@pytest.fixture(autouse=True)
def seeded_rng() -> Iterator[None]:
    with config_context(rng=SEED):
        yield


def mass(reference: Any, x: Any) -> Any:
    """Return scipy's density or mass function at `x`, whichever the reference has."""
    return reference.pmf(x) if hasattr(reference, "pmf") else reference.pdf(x)


@given(mixtures(), inner_probabilities)
@example(CONTINUOUS, 0.4)
@example(DISCRETE, 0.4)
def test_cdf_is_the_weighted_sum(mixed: Mixed, q: float) -> None:
    mix, named, weights = mixed
    x = float(mix.quantile(q))
    if not mix.is_continuous:
        x = round(x)
    with np.errstate(over="ignore"):  # A tail value far out can overflow scipy's division.
        expected = sum(w * float(ref.cdf(x)) for w, (_, ref) in zip(weights, named, strict=True))
        # scipy rounds `(x - loc) / scale` on its own, so allow what the cdf changes
        # within a few floats of x. A Pareto's cdf is steep at its smallest value.
        step = 4 * ulp(x)
        slack = sum(
            w * float(ref.cdf(x + step) - ref.cdf(x - step))
            for w, (_, ref) in zip(weights, named, strict=True)
            if mix.is_continuous
        )
    assert isclose(float(mix.cdf(x)), expected, rel_tol=1e-9, abs_tol=1e-12 + slack)


# Away from the extreme tails, where scipy's own densities overflow.
@given(mixtures(), st.floats(min_value=0.01, max_value=0.99))
@example(CONTINUOUS, 0.4)
@example(DISCRETE, 0.4)
def test_pdf_is_the_weighted_sum(mixed: Mixed, q: float) -> None:
    mix, named, weights = mixed
    x = float(mix.quantile(q))
    if not mix.is_continuous:
        x = round(x)
    expected = sum(w * float(mass(ref, x)) for w, (_, ref) in zip(weights, named, strict=True))
    # The components' own densities differ from scipy's by up to 1e-7 where they are steep.
    assert isclose(float(mix.pdf(np.array([x]))[0]), expected, rel_tol=1e-6, abs_tol=1e-12)


@given(mixtures())
@example(CONTINUOUS)
@example(DISCRETE)
def test_mean_and_variance_follow_the_total_variance_law(mixed: Mixed) -> None:
    mix, named, weights = mixed
    means = [float(ref.mean()) for _, ref in named]
    mean = sum(w * m for w, m in zip(weights, means, strict=True))
    var = sum(
        w * (float(ref.var()) + (m - mean) ** 2)
        for w, (_, ref), m in zip(weights, named, means, strict=True)
    )
    if isnan(mean):  # A Cauchy among the components has no mean.
        assert isnan(mix.mean)
        assert isnan(mix.var)
    elif isinf(mean):  # A heavy Pareto among the components.
        assert mix.mean == mean
        assert mix.var == inf
    else:
        assert isclose(mix.mean, mean, rel_tol=1e-9, abs_tol=1e-12)
        assert isclose(mix.var, var, rel_tol=1e-9, abs_tol=1e-12)


def test_variance_is_infinite_when_a_component_mean_is() -> None:
    half = truncate(Cauchy(loc=0, scale=1), low=0)
    mix = Mixture([half], [1.0])
    assert isinf(mix.mean)
    assert mix.var == inf


@given(mixtures(), inner_probabilities)
@example(CONTINUOUS, 0.4)
@example(DISCRETE, 0.4)
def test_quantiles_invert_the_cdf(mixed: Mixed, q: float) -> None:
    mix, _, _ = mixed
    x = float(mix.quantile(q))
    if mix.is_continuous:
        step = rounding(mix, x)
        assert float(mix.cdf(x - step)) <= q + 1e-9
        assert float(mix.cdf(x + step)) >= q - 1e-9
    else:
        assert float(mix.cdf(x)) >= q - 1e-12
        assert float(mix.cdf(x - 1)) < q + 1e-12


@given(mixtures())
@example(CONTINUOUS)
@example(DISCRETE)
def test_quantile_ends_are_the_support_ends(mixed: Mixed) -> None:
    mix, named, _ = mixed
    low, high = mix.support
    assert low == min(dist.support[0] for dist, _ in named)
    assert high == max(dist.support[1] for dist, _ in named)
    assert mix.quantile(0.0) == low or not mix.is_continuous or float(mix.cdf(mix.quantile(0.0))) == 0.0
    assert low <= mix.median <= high
    assert float(mix.cdf(mix.median)) >= 0.5 - 1e-9


@given(mixtures())
@example(CONTINUOUS)
@example(DISCRETE)
def test_sample_follows_the_quantiles(mixed: Mixed) -> None:
    mix, _, _ = mixed
    sample = mix.draw(SAMPLE)
    assert sample.shape == (SAMPLE,)
    assert np.issubdtype(sample.dtype, np.floating) == mix.is_continuous
    for q in (0.2, 0.5, 0.8):
        x = float(mix.quantile(q))
        assert (sample < x).mean() <= q + 0.03
        assert (sample <= x).mean() >= q - 0.03


@given(mixtures())
@example(CONTINUOUS)
@example(DISCRETE)
def test_mode_is_at_least_as_dense_as_every_component_mode(mixed: Mixed) -> None:
    mix, named, _ = mixed
    modes = [dist.mode for dist, _ in named]
    assume(not any(isnan(m) for m in modes))
    # scipy's Beta density overflows within a hair of 0, which the grid can reach.
    assume(all(m == 0 or abs(m) > 1e-100 for m in modes))
    grid = np.array(modes, dtype=np.float64 if mix.is_continuous else np.int_)
    peak = float(mix.pdf(np.array([mix.mode], dtype=grid.dtype))[0])
    assert peak >= float(np.max(mix.pdf(grid))) * (1 - 1e-12)


@pytest.mark.parametrize("mixed", EXAMPLES)
def test_the_quantiles_at_zero_and_one_are_the_support_ends(mixed: Mixed) -> None:
    mix, _, _ = mixed
    low, high = mix.support
    assert float(mix.quantile(0.0)) == pytest.approx(float(low)) or not mix.is_continuous
    assert float(mix.quantile(1.0)) == pytest.approx(float(high)) or not mix.is_continuous
    if not mix.is_continuous:
        assert mix.quantile(1.0) == high
        assert float(mix.cdf(mix.quantile(0.0))) > 0


def test_truncating_a_mixture_in_its_upper_tail_stays_exact() -> None:
    mix, _, _ = CONTINUOUS
    cut = float(mix.quantile(0.9))
    # Given X >= cut, the median is where the mixture's cdf reaches 0.9 + 0.05.
    truncated = truncate(mix, low=cut)
    assert isclose(float(truncated.quantile(0.5)), float(mix.quantile(0.95)), rel_tol=1e-9)
    assert float(truncated.quantile(0.0)) == pytest.approx(cut)
    assert float(truncated.quantile(1.0)) == float(mix.support[1])


def test_a_zero_weight_component_never_matters() -> None:
    mix = Mixture([Normal(mean=1.0, var=4.0), Cauchy(loc=50.0, scale=1.0)], [1.0, 0.0])
    normal = Normal(mean=1.0, var=4.0)
    assert mix.mean == normal.mean
    assert mix.var == normal.var
    assert mix.mode == normal.mode
    assert float(mix.cdf(2.0)) == float(normal.cdf(2.0))
    assert float(mix.quantile(0.9)) == pytest.approx(float(normal.quantile(0.9)))
    assert mix.draw(1000).max() < 20


def test_a_mixture_of_one_component_is_that_component() -> None:
    normal = Normal(mean=1.0, var=4.0)
    mix = Mixture([normal], [1.0])
    assert float(mix.quantile(0.3)) == pytest.approx(float(normal.quantile(0.3)))
    assert mix.mean == normal.mean
    assert mix.var == pytest.approx(normal.var)


def test_scenario_modeling_example() -> None:
    duration = Mixture([Normal(mean=10, var=4), Normal(mean=25, var=9)], [0.8, 0.2])
    assert duration.mean == pytest.approx(13.0)
    assert duration.var == pytest.approx(0.8 * 4 + 0.2 * 9 + 0.8 * 9 + 0.2 * 144)
    late = 0.8 * scipy.stats.norm.sf(17.5, 10, 2) + 0.2 * scipy.stats.norm.sf(17.5, 25, 3)
    assert float(P(duration > 17.5)) == pytest.approx(late)


def test_the_weights_are_what_you_gave() -> None:
    mix = Mixture((Normal(mean=0, var=1), Normal(mean=1, var=1)), (0.25, 0.75))
    assert mix.weights == (0.25, 0.75)
    assert len(mix.components) == 2


def test_arithmetic_with_a_mixture_is_sampled() -> None:
    mix, _, _ = CONTINUOUS
    assert isinstance(mix + 1, VectorizedDistribution)


@pytest.mark.parametrize(
    ("components", "weights"),
    [
        ([], []),
        ([Normal(mean=0, var=1)], [0.5, 0.5]),
        ([Normal(mean=0, var=1), Normal(mean=1, var=1)], [1.5, -0.5]),
        ([Normal(mean=0, var=1), Normal(mean=1, var=1)], [0.5, 0.4]),
        ([Normal(mean=0, var=1), Poisson(lam=2)], [0.5, 0.5]),
    ],
)
def test_invalid_mixtures_raise(components: list[Any], weights: list[float]) -> None:
    with pytest.raises(ValueError):
        Mixture(components, weights)


def test_mixing_a_distribution_with_itself_changes_nothing() -> None:
    for dist, _ in EVERY_NAMED:
        mix = Mixture([dist, dist], [0.5, 0.5])
        expected = float(dist.quantile(0.3))
        assert abs(float(mix.quantile(0.3)) - expected) <= 1e-9 * max(1.0, abs(expected))
