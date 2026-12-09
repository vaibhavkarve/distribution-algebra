#!/usr/bin/env python3
"""Tests for reflected (right-hand) operators such as `5 - X`, `2 / X` and `2 ** X`."""

from math import exp, log

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra.beta import Beta
from distribution_algebra.binomial import Binomial
from distribution_algebra.config import Config
from distribution_algebra.distribution import VectorizedDistribution
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson

finite = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False)
positive = st.floats(min_value=1e-2, max_value=1e2)


def vec(values: list[float]) -> VectorizedDistribution[np.float64]:
    return VectorizedDistribution(sample=np.array(values, dtype=np.float64), is_continuous=True)  # type: ignore


# Vectorized: exact, element-wise checks.


def test_vectorized_rsub() -> None:
    x = vec([1.0, 2.0, 4.0])
    assert 10 - x == vec([9.0, 8.0, 6.0])
    assert 0.5 - x == vec([-0.5, -1.5, -3.5])


def test_vectorized_rtruediv() -> None:
    x = vec([1.0, 2.0, 4.0])
    assert 8 / x == vec([8.0, 4.0, 2.0])


def test_vectorized_rpow() -> None:
    x = vec([0.0, 1.0, 3.0])
    assert 2 ** x == vec([1.0, 2.0, 8.0])


def test_vectorized_radd_rmul() -> None:
    x = vec([1.0, 2.0])
    assert 3 + x == vec([4.0, 5.0])
    assert 3 * x == vec([3.0, 6.0])


def test_discrete_vectorized_rpow_with_negative_exponents() -> None:
    x: VectorizedDistribution[np.int_] = VectorizedDistribution(  # type: ignore
        sample=np.array([-1, 0, 2]), is_continuous=False
    )
    result = 2 ** x
    assert result.is_continuous
    assert np.allclose(result.sample, [0.5, 1.0, 4.0])


def test_discrete_vectorized_rsub_stays_discrete() -> None:
    x: VectorizedDistribution[np.int_] = VectorizedDistribution(  # type: ignore
        sample=np.array([1, 2, 3]), is_continuous=False
    )
    result = 10 - x
    assert not result.is_continuous
    assert np.array_equal(result.sample, [9, 8, 7])


def test_vectorized_reflected_ops_reject_unknown_types() -> None:
    x = vec([1.0])
    with pytest.raises(TypeError):
        "a" / x  # type: ignore[operator]
    with pytest.raises(TypeError):
        "a" ** x  # type: ignore[operator]
    with pytest.raises(TypeError):
        "a" - x  # type: ignore[operator]


def test_vectorized_rtruediv_warns_on_zero() -> None:
    with pytest.warns(UserWarning), np.errstate(divide="ignore"):
        1 / vec([0.0, 1.0])


def test_vectorized_rpow_warns_on_negative_base() -> None:
    with pytest.warns(UserWarning), np.errstate(invalid="ignore"):
        (-2.0) ** vec([0.5])


# Closed forms.


@given(mu=finite, var=positive, c=finite)
def test_normal_rsub(mu: float, var: float, c: float) -> None:
    assert c - Normal(mean=mu, var=var) == Normal(mean=c - mu, var=var)  # type: ignore


@given(mu=st.floats(-5, 5), var=st.floats(1e-2, 5), c=st.floats(0.1, 10).filter(lambda c: c != 1))
def test_normal_rpow_is_lognormal(mu: float, var: float, c: float) -> None:
    result = c ** Normal(mean=mu, var=var)  # type: ignore
    assert result == Lognormal.from_normal_mean_var(mu * log(c), var * log(c) ** 2)


def test_normal_rpow_with_base_one_or_negative_is_vectorized() -> None:
    x = Normal(mean=0, var=1)  # type: ignore
    assert isinstance(1 ** x, VectorizedDistribution)
    assert np.all((1 ** x).sample == 1.0)


@given(mean=st.floats(0.1, 10), var=st.floats(0.1, 10), c=st.floats(0.1, 10))
def test_lognormal_rtruediv(mean: float, var: float, c: float) -> None:
    x = Lognormal(mean=mean, var=var)  # type: ignore
    assert c / x == Lognormal.from_normal_mean_var(log(c) - x.normal_mean, x.normal_var)


def test_lognormal_rtruediv_nonpositive_is_vectorized() -> None:
    assert isinstance(-1 / Lognormal(mean=1, var=1), VectorizedDistribution)  # type: ignore


def test_beta_one_minus_still_closed_form() -> None:
    assert 1 - Beta(alpha=2, beta=5) == Beta(alpha=5, beta=2)  # type: ignore
    assert isinstance(2 - Beta(alpha=2, beta=5), VectorizedDistribution)  # type: ignore


# Sampling-based checks against known moments (these were wrong before the fix).


def test_reflected_ops_match_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Config, "sample_size", 200_000)
    x = Normal(mean=1, var=1)  # type: ignore
    assert (5 - x).mean == 4  # was -4

    p = 10 - Poisson(lam=3)  # type: ignore
    assert abs(p.mean - 7) < 0.1  # was -7

    b = 10 - Binomial(n=10, p=0.5)  # type: ignore
    assert abs(b.mean - 5) < 0.1

    # E[2 ** N(1, 1)] = exp(log 2 + log(2)**2 / 2)
    assert abs((2 ** x).mean - exp(log(2) + log(2) ** 2 / 2)) < 1e-9

    # 2 / Lognormal has mean 2 * E[1/X] = 2 * exp(-μ + σ² / 2)
    ln = Lognormal(mean=2, var=1)  # type: ignore
    expected = 2 * exp(-ln.normal_mean + ln.normal_var / 2)
    assert abs((2 / ln).mean - expected) < 1e-9

    # E[1/X] for X ~ Beta(α, β) is (α+β-1)/(α-1)
    beta_ratio = 2 / Beta(alpha=5, beta=5)  # type: ignore
    assert abs(beta_ratio.mean - 2 * 9 / 4) < 0.1

    # 2 ** Poisson(λ) has mean exp(λ (2 - 1)) = e^λ
    pp = 2 ** Poisson(lam=1)  # type: ignore
    assert abs(pp.mean - exp(1)) < 0.1
