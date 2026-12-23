"""Closed-form rules, summary statistics and fallbacks of the Uniform distribution."""

from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from distribution_algebra import Beta, IrwinHall, Normal, Uniform
from distribution_algebra.distribution import VectorizedDistribution

finite = st.floats(min_value=-1e3, max_value=1e3)
nonzero = finite.filter(lambda c: abs(c) > 1e-3)


@given(low=finite, width=st.floats(min_value=1e-2, max_value=1e3), a=nonzero, b=finite)
def test_affine_transform_is_uniform(low: float, width: float, a: float, b: float) -> None:
    high = low + width
    assume(high > low)
    x = Uniform(low=low, high=high)
    ends = sorted((a * low + b, a * high + b))
    expected = Uniform(low=ends[0], high=ends[1])
    assert a * x + b == expected
    assert x * a + b == expected
    assert b + a * x == expected


def test_shift_and_scale() -> None:
    x = Uniform(low=0.0, high=12.0)
    assert x + 25 == Uniform(low=25.0, high=37.0)
    assert x - 2 == Uniform(low=-2.0, high=10.0)
    assert 3 * x == Uniform(low=0.0, high=36.0)
    assert x / 60 == Uniform(low=0.0, high=0.2)


def test_negative_constant_swaps_endpoints() -> None:
    x = Uniform(low=1.0, high=3.0)
    assert -x == Uniform(low=-3.0, high=-1.0)
    assert -2 * x == Uniform(low=-6.0, high=-2.0)
    assert x / -2 == Uniform(low=-1.5, high=-0.5)
    assert 10 - x == Uniform(low=7.0, high=9.0)


def test_sum_with_itself_is_doubling() -> None:
    # X + X is 2X, one variable, so still Uniform (not triangular).
    x = Uniform(low=1.0, high=3.0)
    assert x + x == Uniform(low=2.0, high=6.0)


def test_times_zero_is_point_mass() -> None:
    zero = Uniform(low=1.0, high=3.0) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


def test_sum_of_equal_widths_is_irwin_hall() -> None:
    first = Uniform(low=0.0, high=1.0)
    second = Uniform(low=2.0, high=3.0)
    assert first + second == IrwinHall(n=2, low=2.0, width=1.0)
    assert first - second == IrwinHall(n=2, low=-3.0, width=1.0)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(
            lambda: Uniform(low=0.0, high=1.0) + Uniform(low=0.0, high=2.0), id="sum"
        ),
        pytest.param(
            lambda: Uniform(low=0.0, high=1.0) - Uniform(low=0.0, high=2.0), id="difference"
        ),
        pytest.param(
            lambda: Uniform(low=0.0, high=1.0) * Uniform(low=0.0, high=1.0), id="product"
        ),
        pytest.param(lambda: 1 / Uniform(low=1.0, high=2.0), id="reciprocal"),
        pytest.param(lambda: Uniform(low=1.0, high=2.0) ** 2, id="power"),
        pytest.param(
            lambda: Uniform(low=0.0, high=1.0) + Normal(mean=0.0, var=1.0), id="plus-normal"
        ),
    ],
)
def test_other_operations_fall_back_to_sampling(result: Any) -> None:
    assert isinstance(result(), VectorizedDistribution)


def test_summary_statistics() -> None:
    x = Uniform(low=2.0, high=8.0)
    assert x.width == 6.0
    assert x.mean == 5.0
    assert x.var == 3.0
    assert x.median == 5.0
    assert x.mode == 5.0
    assert x.is_continuous
    assert x.support == (2.0, 8.0)
    assert float(x.quantile(0.25)) == 3.5
    assert x.ci(0.5) == (3.5, 6.5)


def test_pdf_is_flat_on_the_interval() -> None:
    x = Uniform(low=2.0, high=8.0)
    density = x.pdf(np.array([1.0, 2.5, 5.0, 7.5, 9.0]))
    assert density.tolist() == pytest.approx([0.0, 1 / 6, 1 / 6, 1 / 6, 0.0])


def test_draws_stay_in_the_interval() -> None:
    sample = Uniform(low=-1.0, high=3.0).draw(10_000, rng=0)
    assert sample.min() >= -1.0
    assert sample.max() <= 3.0


def test_standard_uniform_matches_beta_1_1() -> None:
    x, b = Uniform(low=0.0, high=1.0), Beta(alpha=1.0, beta=1.0)
    for q in (0.1, 0.5, 0.9):
        assert float(x.quantile(q)) == pytest.approx(float(b.quantile(q)))
    assert (x.mean, x.var) == pytest.approx((b.mean, b.var))
