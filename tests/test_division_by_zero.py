"""Dividing a distribution by a scalar zero raises a clear error."""

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from distribution_algebra import Normal, UnivariateDistribution

from .conftest import named_distributions, with_every_named_distribution


@with_every_named_distribution(zero=0)
@given(
    named=named_distributions(),
    zero=st.sampled_from([0, 0.0, -0.0]),
)
def test_dividing_by_zero_names_the_distribution(
    named: tuple[UnivariateDistribution[Any], Any], zero: float
) -> None:
    dist, _ = named
    with pytest.raises(ZeroDivisionError, match="(?s)cannot divide .* by zero") as error:
        _ = dist / zero
    assert repr(dist) in str(error.value)


@with_every_named_distribution(zero=0)
@given(named=named_distributions(), zero=st.sampled_from([0, 0.0]))
def test_dividing_a_vectorized_distribution_by_zero(
    named: tuple[UnivariateDistribution[Any], Any], zero: float
) -> None:
    vectorized = named[0].to_vectorized()
    with pytest.raises(ZeroDivisionError, match="(?s)cannot divide .* by zero"):
        _ = vectorized / zero


def test_dividing_by_a_random_denominator_is_still_allowed() -> None:
    ratio = Normal(mean=1.0, var=1.0) / Normal(mean=5.0, var=1.0)
    assert ratio.sample.shape
