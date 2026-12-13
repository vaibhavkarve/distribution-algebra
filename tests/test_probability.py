#!/usr/bin/env python3

from math import erf, sqrt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import (
    Binomial,
    Event,
    Exponential,
    Gamma,
    Normal,
    P,
    Poisson,
    Uniform,
    VectorizedDistribution,
    truncate,
)
from distribution_algebra.config import Config


@pytest.fixture(autouse=True)
def large_sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Config, "sample_size", 100_000)


def phi(z: float) -> float:
    return 0.5 * (1 + erf(z / sqrt(2)))


thresholds = st.floats(min_value=-10, max_value=10)


def test_tail_of_a_named_distribution_is_exact() -> None:
    X = Normal(mean=0, var=1)
    assert P(X > 1.96) == pytest.approx(1 - phi(1.96), rel=1e-9)
    assert P(X <= 1.96) == pytest.approx(phi(1.96), rel=1e-9)
    assert P(Exponential(rate=2) > 1) == pytest.approx(np.exp(-2), rel=1e-9)


def test_far_tail_keeps_precision() -> None:
    # 1 - cdf(20) would round to 0.
    assert 0 < P(Normal(mean=0, var=1) > 20) < 1e-80


@given(thresholds)
def test_number_on_the_left_is_the_mirrored_event(c: float) -> None:
    X = Gamma(shape=2, scale=1.5)
    assert P(c < X) == P(X > c)
    assert P(c >= X) == P(X <= c)


@given(thresholds)
def test_complements_add_to_one(c: float) -> None:
    for X in (Normal(mean=1, var=4), Poisson(lam=3), Binomial(n=10, p=0.3)):
        assert P(X > c) + P(X <= c) == pytest.approx(1)
        assert P(X >= c) + P(X < c) == pytest.approx(1)


@given(thresholds)
def test_strict_and_non_strict_agree_for_continuous(c: float) -> None:
    X = Uniform(low=-5, high=5)
    assert P(X >= c) == P(X > c)
    assert P(X < c) == P(X <= c)


def test_strict_and_non_strict_differ_for_discrete() -> None:
    X = Poisson(lam=2)
    pmf_at_3 = float(X.pdf(np.array([3]))[0])
    assert P(X >= 3) == pytest.approx(P(X > 3) + pmf_at_3)
    assert P(X <= 3) == pytest.approx(P(X < 3) + pmf_at_3)
    assert P(X >= 2.5) == pytest.approx(P(X >= 3))
    assert P(X < 2.5) == pytest.approx(P(X <= 2))


def test_difference_of_independent_normals_is_exact() -> None:
    X = Normal(mean=0, var=1)
    Y = Normal(mean=1, var=3)
    assert P(X > Y) == pytest.approx(phi((0 - 1) / sqrt(1 + 3)), rel=1e-9)
    assert P(X < Y) == pytest.approx(1 - phi((0 - 1) / sqrt(1 + 3)), rel=1e-9)


def test_comparison_of_sampled_pair_is_estimated() -> None:
    # Y ~ Exponential(1) is independent of X ~ Gamma(2, 1), so P(Y > X) = E[exp(-X)] = 1/4.
    assert P(Gamma(shape=2, scale=1) > Exponential(rate=1)) == pytest.approx(0.75, abs=0.01)


def test_shared_variables_are_one_random_variable() -> None:
    X = Normal(mean=0, var=1)
    assert P(X > X) == 0
    assert P(X >= X) == 1
    assert P(X + 1 > X) == 1
    assert P(X * X < 0) == 0


def test_sampled_distribution_uses_the_share_of_its_sample() -> None:
    V = VectorizedDistribution(sample=np.array([1, 2, 3, 4]), is_continuous=False)
    assert P(V > 2) == 0.5
    assert P(V >= 2) == 0.75
    assert P(V < 1) == 0
    assert P(V <= 4) == 1
    assert P(V > V) == 0


def test_sampled_distribution_against_named_one() -> None:
    V = Normal(mean=0, var=1).to_vectorized(rng=1)
    assert P(V < Normal(mean=0, var=1)) == pytest.approx(0.5, abs=0.01)


def test_truncated_distribution() -> None:
    X = truncate(Normal(mean=0, var=1), low=0)
    assert P(X < 0) == 0
    assert P(X > 1.96) == pytest.approx(2 * (1 - phi(1.96)), rel=1e-6)


def test_event_records_its_comparison() -> None:
    X = Normal(mean=0, var=1)
    event = X > 2
    assert isinstance(event, Event)
    assert (event.left, event.op, event.right) == (X, ">", 2)


def test_event_has_no_truth_value() -> None:
    X = Normal(mean=0, var=1)
    with pytest.raises(TypeError, match="P\\(event\\)"):
        bool(X > 0)
    with pytest.raises(TypeError):
        0 < X < 1  # noqa: B015
    with pytest.raises(TypeError):
        sorted([X, Normal(mean=1, var=1)])


def test_equality_still_compares_parameters() -> None:
    assert Normal(mean=0, var=1) == Normal(mean=0, var=1)
    assert Normal(mean=0, var=1) != Normal(mean=1, var=1)
