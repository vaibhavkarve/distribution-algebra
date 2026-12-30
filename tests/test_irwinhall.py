"""Exact sums of independent equally wide Uniforms and the Irwin-Hall distribution."""

from math import comb, factorial, floor
from typing import Any

import numpy as np
import pytest
import scipy.stats
from hypothesis import example, given
from hypothesis import strategies as st

from distribution_algebra import IrwinHall, Uniform, truncate
from distribution_algebra.config import config_context
from distribution_algebra.distribution import VectorizedDistribution
from tests.conftest import locations, widths

counts = st.integers(min_value=2, max_value=8)


def _uniforms(lows: list[float], width: float) -> list[Uniform]:
    """Return one Uniform of the given width per lower end."""
    return [Uniform(low=low, high=low + width) for low in lows]


def _alternating_sum_cdf(n: int, t: float) -> float:
    """Return the Irwin-Hall cdf of the sum of `n` standard Uniforms, from its textbook formula."""
    return sum((-1) ** k * comb(n, k) * (t - k) ** n for k in range(floor(t) + 1)) / factorial(n)


@given(lows=st.lists(locations, min_size=2, max_size=8), width=widths, u=st.floats(0.0, 1.0))
def test_sum_of_uniforms_has_the_irwin_hall_cdf(lows: list[float], width: float, u: float) -> None:
    total: Any = sum(_uniforms(lows, width)[1:], start=_uniforms(lows, width)[0])
    n = len(lows)
    assert isinstance(total, IrwinHall)
    assert total.n == n
    assert total.width == pytest.approx(width)
    assert total.low == pytest.approx(sum(lows))
    t = u * n
    x = total.low + width * t
    assert float(total.cdf(x)) == pytest.approx(_alternating_sum_cdf(n, t), abs=1e-9)


def test_three_standard_uniforms() -> None:
    total = sum(_uniforms([0.0, 0.0, 0.0], 1.0)[1:], start=Uniform(low=0.0, high=1.0))
    assert float(total.cdf(1.5)) == pytest.approx(0.5)
    assert float(total.cdf(1.0)) == pytest.approx(1 / 6)
    assert total.mean == 1.5
    assert total.var == pytest.approx(0.25)


@given(n=counts, low=locations, width=widths)
def test_summary_statistics(n: int, low: float, width: float) -> None:
    x = IrwinHall(n=n, low=low, width=width)
    ref = scipy.stats.irwinhall(n, loc=low, scale=width)
    assert x.mean == pytest.approx(float(ref.mean()))
    assert x.var == pytest.approx(float(ref.var()))
    assert x.median == x.mean == x.mode
    assert x.support == (low, low + n * width)
    assert x.is_continuous
    grid = np.linspace(low - width, low + (n + 1) * width, 25)
    assert x.pdf(grid) == pytest.approx(ref.pdf(grid), rel=1e-9, abs=1e-12)


@given(
    n=counts,
    low=locations,
    width=widths,
    a=st.floats(min_value=0.01, max_value=100.0),
    sign=st.sampled_from([-1.0, 1.0]),
    b=locations,
)
def test_affine_transforms_stay_irwin_hall(
    n: int, low: float, width: float, a: float, sign: float, b: float
) -> None:
    x = IrwinHall(n=n, low=low, width=width)
    c = sign * a
    y = c * x + b
    assert isinstance(y, IrwinHall)
    assert y.n == n
    assert y.width == pytest.approx(a * width)
    ends = sorted((c * float(x.support[0]) + b, c * float(x.support[1]) + b))
    assert y.support[0] == pytest.approx(ends[0], abs=1e-6)
    assert y.support[1] == pytest.approx(ends[1], abs=1e-6)
    assert x + b == IrwinHall(n=n, low=low + b, width=width)
    assert b + x == IrwinHall(n=n, low=low + b, width=width)
    assert x - b == IrwinHall(n=n, low=low - b, width=width)
    assert isinstance(x / c, IrwinHall)
    assert isinstance(b - x, IrwinHall)
    assert (-(x.__neg__())).low == pytest.approx(low)


def test_scaling_by_numbers() -> None:
    x = IrwinHall(n=3, low=1.0, width=2.0)
    assert x / 2 == IrwinHall(n=3, low=0.5, width=1.0)
    assert x / -2 == IrwinHall(n=3, low=-3.5, width=1.0)
    assert 2 * x == IrwinHall(n=3, low=2.0, width=4.0)
    assert -x == IrwinHall(n=3, low=-7.0, width=2.0)


def test_adding_equal_widths_adds_counts() -> None:
    x = IrwinHall(n=2, low=1.0, width=2.0)
    y = IrwinHall(n=3, low=-4.0, width=2.0)
    u = Uniform(low=0.0, high=2.0)
    assert x + y == IrwinHall(n=5, low=-3.0, width=2.0)
    assert x + u == IrwinHall(n=3, low=1.0, width=2.0)
    assert u + x == IrwinHall(n=3, low=1.0, width=2.0)
    assert x - y == IrwinHall(n=5, low=1.0 - (-4.0 + 6.0), width=2.0)
    assert x - u == IrwinHall(n=3, low=1.0 - 2.0, width=2.0)


def test_times_zero_is_point_mass() -> None:
    zero = IrwinHall(n=2, low=0.0, width=1.0) * 0
    assert isinstance(zero, VectorizedDistribution)
    assert not zero.sample.any()


def test_dividing_by_zero_and_other_operations_fall_back_to_sampling() -> None:
    x = IrwinHall(n=2, low=0.0, width=1.0)
    assert isinstance(x + IrwinHall(n=2, low=0.0, width=2.0), VectorizedDistribution)
    assert isinstance(x - IrwinHall(n=2, low=0.0, width=2.0), VectorizedDistribution)
    assert isinstance(x + Uniform(low=0.0, high=2.0), VectorizedDistribution)
    assert isinstance(x * IrwinHall(n=2, low=1.0, width=1.0), VectorizedDistribution)
    assert isinstance(x / IrwinHall(n=2, low=1.0, width=1.0), VectorizedDistribution)
    assert isinstance(x**2, VectorizedDistribution)


def test_the_same_variable_is_not_added_as_if_independent() -> None:
    # X + X is 2X, so it stays Uniform and not a triangle.
    u = Uniform(low=0.0, high=1.0)
    assert u + u == Uniform(low=0.0, high=2.0)


@config_context(rng=0)
def test_draws_stay_in_the_support_with_the_right_mean() -> None:
    x = IrwinHall(n=4, low=-1.0, width=0.5)
    sample = x.draw(20_000)
    assert sample.min() >= x.support[0]
    assert sample.max() <= x.support[1]
    assert float(np.mean(sample)) == pytest.approx(x.mean, abs=0.02)
    assert float(np.var(sample)) == pytest.approx(x.var, rel=0.05)


tails = st.floats(min_value=-300.0, max_value=np.log10(0.5)).map(lambda e: 10.0**e)


@given(n=st.integers(min_value=2, max_value=60), q=tails)
@example(n=22, q=1e-297)
@example(n=20, q=0.5)
@example(n=3, q=0.0)
def test_quantile_inverts_the_cdf_far_in_the_tail(n: int, q: float) -> None:
    x = IrwinHall(n=n, low=0.0, width=1.0)
    t = float(x.quantile(q))
    assert float(x.cdf(t)) == pytest.approx(q, rel=1e-8, abs=0.0)


@given(n=counts, low=locations, width=widths, share=st.floats(0.01, 0.4), p=st.floats(0.01, 0.99))
@example(n=22, low=-1.0, width=2.0, share=1e-30, p=0.3)
def test_truncated_upper_tail_mirrors_the_lower_one(
    n: int, low: float, width: float, share: float, p: float
) -> None:
    x = IrwinHall(n=n, low=low, width=width)
    total = low + (low + n * width)
    end = float(x.quantile(share))
    lower = truncate(x, high=end)
    upper = truncate(x, low=total - end)
    slack = 1e-6 * n * width + 1e-9 * max(abs(low), abs(total))
    assert float(upper.quantile(1 - p)) == pytest.approx(
        total - float(lower.quantile(p)), abs=slack
    )
