#!/usr/bin/env python3
"""Tests for seeding, explicit generators and sample summary helpers."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from distribution_algebra import (Beta, Binomial, Lognormal, Normal, Poisson,
                                  VectorizedDistribution, seed)
from distribution_algebra.beta4 import Beta4
from distribution_algebra.config import Config, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution

DISTS: list[UnivariateDistribution[Any]] = [
    Normal(mean=1.0, var=2.0),  # pyright: ignore[reportCallIssue]
    Lognormal(mean=1.0, var=0.5),  # pyright: ignore[reportCallIssue]
    Beta(alpha=2.0, beta=3.0),  # pyright: ignore[reportCallIssue]
    Beta4(alpha=2.0, beta=3.0, minimum=-1.0, maximum=4.0),  # pyright: ignore[reportCallIssue]
    Poisson(lam=3.0),  # pyright: ignore[reportCallIssue]
    Binomial(n=10, p=0.3),  # pyright: ignore[reportCallIssue]
]


def dist_id(dist: UnivariateDistribution[Any]) -> str:
    return type(dist).__name__


@pytest.fixture(autouse=True)
def restore_global_rng() -> Iterator[None]:
    """Keep these tests from changing the generator or sample size others see."""
    rng, size = Config.rng, Config.sample_size
    yield
    Config.rng, Config.sample_size = rng, size


@pytest.mark.parametrize("dist", DISTS, ids=dist_id)
def test_seed_makes_draws_reproducible(dist: UnivariateDistribution[Any]) -> None:
    seed(123)
    first = dist.draw(size=50)
    seed(123)
    second = dist.draw(size=50)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("dist", DISTS, ids=dist_id)
def test_int_rng_is_reproducible_and_leaves_global_alone(
    dist: UnivariateDistribution[Any],
) -> None:
    before = Config.rng.bit_generator.state
    first = dist.to_vectorized(size=50, rng=7)
    second = dist.to_vectorized(size=50, rng=7)
    assert first == second
    assert Config.rng.bit_generator.state == before


def test_generator_rng_is_used() -> None:
    normal = Normal(mean=0.0, var=1.0)  # pyright: ignore[reportCallIssue]
    a = normal.draw(size=20, rng=np.random.default_rng(5))
    b = normal.draw(size=20, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_seeded_algebra_is_reproducible() -> None:
    x = Normal(mean=0.0, var=1.0)  # pyright: ignore[reportCallIssue]
    y = Poisson(lam=2.0)  # pyright: ignore[reportCallIssue]
    seed(99)
    first = x * y + 3
    seed(99)
    second = x * y + 3
    assert first == second


def test_seed_none_reseeds_from_entropy() -> None:
    seed(1)
    seeded = Config.rng
    seed()
    assert Config.rng is not seeded


def test_to_vectorized_size() -> None:
    normal = Normal(mean=0.0, var=1.0)  # pyright: ignore[reportCallIssue]
    assert normal.to_vectorized(size=17).sample.shape == (17,)
    assert normal.to_vectorized().sample.shape == (Config.sample_size,)


def test_resolve_rng_rejects_other_types() -> None:
    with pytest.raises(TypeError):
        resolve_rng("not a generator")  # type: ignore[arg-type]


def test_summary_helpers_on_known_sample() -> None:
    vd = VectorizedDistribution(  # pyright: ignore[reportCallIssue]
        sample=np.arange(101, dtype=np.float64), is_continuous=True
    )
    assert vd.median == 50.0
    assert vd.quantile(0.0) == 0.0
    assert vd.quantile(0.25) == 25.0
    assert vd.quantile(1.0) == 100.0
    low, high = vd.ci(0.9)
    assert low == pytest.approx(5.0)
    assert high == pytest.approx(95.0)
    assert vd.std == pytest.approx(np.sqrt(vd.var))


def test_ci_matches_normal_theory() -> None:
    vd = Normal(mean=2.0, var=4.0).to_vectorized(size=100_000, rng=0)  # pyright: ignore[reportCallIssue]
    low, high = vd.ci(0.95)
    # Exact 95% interval for N(2, 2^2) is 2 -/+ 1.959964 * 2.
    assert low == pytest.approx(2.0 - 3.919928, abs=0.05)
    assert high == pytest.approx(2.0 + 3.919928, abs=0.05)
    assert vd.std == pytest.approx(2.0, abs=0.02)


@pytest.mark.parametrize("q", [-0.1, 1.1])
def test_quantile_rejects_out_of_range(q: float) -> None:
    vd = Normal(mean=0.0, var=1.0).to_vectorized(size=10, rng=0)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError):
        vd.quantile(q)


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_ci_rejects_out_of_range(level: float) -> None:
    vd = Normal(mean=0.0, var=1.0).to_vectorized(size=10, rng=0)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError):
        vd.ci(level)
