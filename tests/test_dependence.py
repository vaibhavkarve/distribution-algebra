#!/usr/bin/env python3
"""Expressions that use one random variable more than once share its draws."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given

from distribution_algebra.beta import Beta
from distribution_algebra.beta4 import Beta4
from distribution_algebra.binomial import Binomial
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import Config
from distribution_algebra.distribution import (
    _MAX_FOLD_DEPTH,
    UnivariateDistribution,
    VectorizedDistribution,
    _affine,
    _Node,
)
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.poisson import Poisson
from distribution_algebra.uniform import Uniform

SAME_VARIABLE_CASES: list[UnivariateDistribution[Any]] = [
    Normal(mean=1.0, var=4.0),
    Lognormal(mean=2.0, var=0.5),
    Beta(alpha=2.0, beta=3.0),
    Beta4(alpha=2.0, beta=3.0, minimum=1.0, maximum=4.0),
    Gamma(shape=2.0, scale=1.5),
    Exponential(rate=0.5),
    ChiSquared(df=3.0),
    Uniform(low=-1.0, high=3.0),
    Poisson(lam=4.0),
    Binomial(n=10, p=0.3),
]


@pytest.fixture(autouse=True)
def large_sample_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sampled moments below need a large sample, whatever earlier tests set."""
    monkeypatch.setattr(Config, "sample_size", 100_000)


@given(x=..., y=...)
def test_normal_plus_itself_is_scaled_not_independent(x: Normal, y: Normal) -> None:
    assert x + x == Normal(mean=2 * x.mean, var=4 * x.var)
    # Distinct operands are still independent, even when they compare equal.
    twin: Normal = Normal(mean=x.mean, var=x.var)
    assert x + twin == Normal(mean=2 * x.mean, var=2 * x.var)
    assert x + y == Normal(mean=x.mean + y.mean, var=x.var + y.var)


def test_lognormal_times_itself_is_square() -> None:
    x: Lognormal = Lognormal(mean=2.0, var=0.5)
    assert x * x == x**2
    assert x * Lognormal(mean=2.0, var=0.5) != x**2


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_sum_with_itself(x: UnivariateDistribution[Any]) -> None:
    # Var(X + X) = 4 Var(X), against 2 Var(X) for two independent copies.
    assert (x + x).var == pytest.approx(4 * x.to_vectorized().var, rel=0.05)


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_difference_with_itself_is_zero(x: UnivariateDistribution[Any]) -> None:
    difference = x - x
    assert isinstance(difference, VectorizedDistribution)
    assert not difference.sample.any()
    assert difference.is_continuous == x.is_continuous


@pytest.mark.parametrize("x", SAME_VARIABLE_CASES, ids=lambda x: type(x).__name__)
def test_product_with_itself_is_square(x: UnivariateDistribution[Any]) -> None:
    square = x * x
    one_sample = x.to_vectorized()
    # E[X * X] = E[X^2] = Var(X) + E[X]^2, against E[X]^2 for independent copies.
    assert square.mean == pytest.approx(one_sample.var + one_sample.mean**2, rel=0.05)


@pytest.mark.parametrize(
    "x",
    [x for x in SAME_VARIABLE_CASES if x.is_continuous],
    ids=lambda x: type(x).__name__,
)
def test_ratio_with_itself_is_one(x: UnivariateDistribution[Any]) -> None:
    ratio: VectorizedDistribution[np.float64] = x / x
    assert isinstance(ratio, VectorizedDistribution)
    np.testing.assert_allclose(ratio.sample, 1.0)


def test_power_with_itself_uses_one_sample() -> None:
    x: Beta = Beta(alpha=2.0, beta=3.0)
    power = x**x
    assert isinstance(power, VectorizedDistribution)
    # X^X on (0, 1) is bounded below by e^(-1/e).
    assert power.sample.min() >= np.exp(-1 / np.e) - 1e-12


def test_vectorized_operations_on_one_object_share_the_sample() -> None:
    v: VectorizedDistribution[np.float64] = Normal(mean=0.0, var=1.0).to_vectorized()
    np.testing.assert_array_equal((v - v).sample, 0.0)
    np.testing.assert_array_equal((v + v).sample, 2 * v.sample)


def test_variable_reused_after_a_closed_form_step() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    # `2 * x` is an exact Normal, but it still remembers that it is built from `x`.
    assert 2 * x == Normal(mean=2.0, var=16.0)
    difference = (2 * x) - x
    assert difference.mean == pytest.approx(1.0, abs=0.05)
    assert difference.var == pytest.approx(4.0, rel=0.05)


def test_variable_reused_inside_a_sum() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    # (X + 1) + X = 2X + 1, so the variance is 4 Var(X), not 2 Var(X).
    assert ((x + 1) + x).var == pytest.approx(16.0, rel=0.05)
    assert ((x + 1) + x).mean == pytest.approx(3.0, abs=0.05)


def test_volatility_drag_written_naturally() -> None:
    wins: Binomial = Binomial(n=20, p=0.5)
    # Each round multiplies the fortune by 1.5 on a win and by 0.6 on a loss.
    fortune = 1.5**wins * 0.6 ** (20 - wins)
    assert fortune.mean == pytest.approx(1.05**20, rel=0.05)


def test_expression_equal_to_itself_cancels() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    y: Lognormal = Lognormal(mean=2.0, var=0.5)
    # Two separately built copies of the same expression are the same variable.
    np.testing.assert_allclose((x * y - x * y).sample, 0.0)


def test_shared_subexpression_is_drawn_once() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    double = x * 2
    # (2X + X) - 2X = X, using `double` on both sides of the subtraction.
    remainder = (double + x) - double
    assert remainder.var == pytest.approx(4.0, rel=0.05)


def test_closed_form_reflected_operator_is_tracked() -> None:
    b: Beta = Beta(alpha=2.0, beta=3.0)
    # `1 - b` is the exact Beta(3, 2), and adding `b` back gives exactly 1.
    assert 1 - b == Beta(alpha=3.0, beta=2.0)
    np.testing.assert_allclose(((1 - b) + b).sample, 1.0)


def test_operator_returning_its_operand_is_still_the_same_variable() -> None:
    c: ChiSquared = ChiSquared(df=3.0)
    assert not ((c * 1) - c).sample.any()
    assert not ((c / 1) - c).sample.any()


def test_negation_is_tracked() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    np.testing.assert_allclose((-x + x).sample, 0.0)


def test_independent_variables_keep_their_closed_forms() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    y: Normal = Normal(mean=1.0, var=4.0)
    assert (2 * x) - y == Normal(mean=1.0, var=20.0)


def test_vectorized_variable_reused_keeps_its_sample() -> None:
    v: VectorizedDistribution[np.float64] = Normal(mean=0.0, var=1.0).to_vectorized(size=1_000)
    np.testing.assert_allclose(((2 * v) - v).sample, v.sample)


def test_named_and_vectorized_variables_mixed() -> None:
    x: Normal = Normal(mean=1.0, var=4.0)
    v: VectorizedDistribution[np.float64] = Normal(mean=0.0, var=1.0).to_vectorized()
    # The named variable is drawn once, alongside the vectorized sample, then cancels.
    result = (v + x) - x
    np.testing.assert_allclose(result.sample, v.sample, atol=1e-12)


def test_long_sum_with_a_reused_term(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Config, "sample_size", 5_000)
    terms = [Normal(mean=1.0, var=1.0) for _ in range(1_500)]
    total = sum(terms[1:], terms[0])
    assert total == Normal(mean=1_500.0, var=1_500.0)
    # Taking one term back out leaves the other 1,499 terms.
    rest = total - terms[0]
    assert rest.mean == pytest.approx(1_499.0, rel=0.01)
    assert rest.var == pytest.approx(1_499.0, rel=0.1)


X_FOLD = Normal(mean=1.0, var=1.0)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (lambda x: x + x + x, Normal(mean=3.0, var=9.0)),
        (lambda x: 2 * x + x, Normal(mean=3.0, var=9.0)),
        (lambda x: sum([x, x]), Normal(mean=2.0, var=4.0)),
        (lambda x: sum([x] * 10), Normal(mean=10.0, var=100.0)),
        (lambda x: 2 * x - x, Normal(mean=1.0, var=1.0)),
        (lambda x: -x + x / 2, Normal(mean=-0.5, var=0.25)),
        (lambda x: (x + 1) + x, Normal(mean=3.0, var=4.0)),
        (lambda x: (1 + x) + x, Normal(mean=3.0, var=4.0)),
        (lambda x: (x - 1) / 2 + x, Normal(mean=1.0, var=2.25)),
        (lambda x: (5 - x) + x + x, Normal(mean=6.0, var=1.0)),
    ],
)
def test_reused_variable_in_a_chain_stays_exact(expression: Any, expected: Any) -> None:
    """A sum or difference of affine expressions in one variable folds into `a * X + b`."""
    assert expression(X_FOLD) == expected


def test_reused_exponential_chain_stays_exact() -> None:
    e = Exponential(rate=2.0)
    assert e + e + e == Exponential(rate=2.0 / 3)


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: (x + 1) - x,  # The variable cancels: a constant, left to sampling.
        lambda x: (x + 1) * x,  # Not a sum or difference.
        lambda x: x**2 + x,  # Not affine in x.
        lambda x: (x + Normal(mean=0.0, var=1.0)) + x,  # Affine in two variables.
    ],
)
def test_non_affine_chains_are_sampled(expression: Any) -> None:
    assert isinstance(expression(X_FOLD), VectorizedDistribution)


def test_affine_edge_cases() -> None:
    assert _affine(_Node(op_name="__truediv__", operands=(X_FOLD, 0), leaves=frozenset())) is None
    assert _affine(_Node(op_name="__neg__", operands=(3.0,), leaves=frozenset())) is None
    deep: Any = X_FOLD
    for _ in range(_MAX_FOLD_DEPTH + 2):
        deep = _Node(op_name="__neg__", operands=(deep,), leaves=frozenset())
    assert _affine(deep) is None


def test_affine_fold_with_infinite_shift() -> None:
    # `int(inf)` would raise; `float.is_integer` is False for inf, so it stays a float.
    shifted = (X_FOLD + float("inf")) + X_FOLD
    assert isinstance(shifted, Normal)
    assert shifted.mean == float("inf")
